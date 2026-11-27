"""Opt-in, serial Qwen client with a durable per-execution allowance (POSIX)."""
from __future__ import annotations

import csv
import fcntl
import hashlib
import json
import os
import sqlite3
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

Messages = list[dict[str, str]]


class ProviderError(RuntimeError):
    """Sanitized failure codes; provider result bodies never appear in exceptions."""


class AllowanceUnavailable(ProviderError):
    """A new request could not be reserved."""


@dataclass(frozen=True)
class Limits:
    max_calls: int = 20
    min_interval_s: float = 5.0
    max_input: int = 4096
    max_output: int = 384
    max_generated: int = 8192
    timeout_s: float = 45.0

    def __post_init__(self) -> None:
        if not (1 <= self.max_calls <= 20 and 5 <= self.min_interval_s
                and 1 <= self.max_input <= 4096 and 1 <= self.max_output <= 384
                and self.max_output <= self.max_generated <= 8192 and 0 < self.timeout_s <= 45):
            raise ValueError("limits exceed the protocol or are invalid")


@dataclass(frozen=True)
class Reply:
    status: int
    payload: dict | None = None
    retry_after: str | None = None


LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _http_transport(url: str, key: str, payload: dict, timeout: float) -> Reply:
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        handlers = [_NoRedirect()]
        if urlsplit(url).hostname in LOOPBACK:
            handlers.append(urllib.request.ProxyHandler({}))
        with urllib.request.build_opener(*handlers).open(request, timeout=timeout) as response:
            raw = response.read(1_048_577)
            if len(raw) > 1_048_576:
                raise ProviderError("response_too_large")
            try:
                result = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                raise ProviderError("invalid_response_json") from None
            return Reply(response.status, result)
    except urllib.error.HTTPError as exc:
        # Do not read or log error bodies; some gateways echo prompts or credentials.
        return Reply(exc.code, retry_after=exc.headers.get("Retry-After"))
    except (TimeoutError, OSError):
        return Reply(0)


def _retry_time(value: str | None, now: float) -> float:
    if not value:
        return now
    try:
        return now + max(0, int(value))
    except ValueError:
        try:
            return max(now, parsedate_to_datetime(value).timestamp())
        except (ValueError, TypeError, OverflowError):
            return now


def _connect(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    return db


def _usage_value(usage: dict, key: str) -> int | None:
    value = usage.get(key)
    return value if type(value) is int and value >= 0 else None


class QwenProvider:
    """Single-flight across processes sharing this execution directory.

    A durable reservation charges the full requested output allowance until usage is
    reported. This includes network failures and a worker killed during a call.
    """

    def __init__(self, run_dir: Path, *, model: str, base_url: str, api_key: str,
                 count_input: Callable[[Messages], int], tokenizer_id: str,
                 transport: Callable = _http_transport, limits: Limits = Limits(),
                 clock: Callable = time.time, sleep: Callable = time.sleep) -> None:
        if not api_key or not model or not tokenizer_id:
            raise ValueError("missing provider identity, credential, or tokenizer")
        parsed = urlsplit(base_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
                or parsed.password is not None or parsed.query or parsed.fragment):
            raise ValueError("provider base URL must be a credential-free HTTPS URL")
        self.model = model
        self.url = base_url.rstrip("/") + "/chat/completions"
        self._key = api_key
        self.count_input = count_input
        self.transport = transport
        self.limits = limits
        self.clock = clock
        self.sleep = sleep
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.dbfile = self.run_dir / "provider.sqlite3"
        self.lockfile = self.run_dir / "provider.lock"
        identity = json.dumps([model, self.url, tokenizer_id, asdict(limits)], sort_keys=True)
        with self.lockfile.open("a") as lock, _connect(self.dbfile) as db:
            fcntl.flock(lock, fcntl.LOCK_EX)
            os.chmod(self.dbfile, 0o600)
            db.execute("""CREATE TABLE IF NOT EXISTS state
                (id INTEGER PRIMARY KEY, identity TEXT, halted TEXT, next_start REAL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS attempts
                (id INTEGER PRIMARY KEY, case_id TEXT, started REAL, retry INTEGER,
                 reserved INTEGER, count_input INTEGER, status TEXT, input_tokens INTEGER,
                 output_tokens INTEGER, latency_ms REAL)""")
            db.execute("INSERT OR IGNORE INTO state VALUES (1, ?, NULL, 0)", (identity,))
            if db.execute("SELECT identity FROM state").fetchone()[0] != identity:
                raise ProviderError("execution_configuration_changed")
            db.commit()

    @classmethod
    def from_env(cls, run_dir: Path, tokenizer_dir: Path, *, live: bool,
                 limits: Limits = Limits(), input_policy: str = "local-only") -> QwenProvider:
        if not live:
            raise ProviderError("live_execution_disabled")
        names = ("LLMS__CLASSIFIER__MODEL", "LLMS__CLASSIFIER__BASE_URL", "LLMS__CLASSIFIER__API_KEY")
        model, url, key = (os.environ.get(name, "") for name in names)
        if not model or not url or not key:
            raise ProviderError("provider_configuration_missing")
        if input_policy not in {"local-only", "external-processing-authorized"}:
            raise ProviderError("unknown_input_policy")
        if input_policy == "local-only" and urlsplit(url).hostname not in LOOPBACK:
            raise ProviderError("local_only_endpoint_required")
        if not tokenizer_dir.is_dir():
            raise ProviderError("provision_matching_local_tokenizer")
        # Pin the actual local tokenizer artifacts including the Qwen chat template.
        files = sorted(p for p in tokenizer_dir.rglob("*") if p.is_file() and
                       (p.suffix in {".json", ".jinja", ".model", ".tiktoken", ".txt"}))
        if not files:
            raise ProviderError("provision_matching_local_tokenizer")
        digest = hashlib.sha256()
        for path in files:
            digest.update(str(path.relative_to(tokenizer_dir)).encode() + b"\x00")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        try:
            from transformers import AutoTokenizer
        except ImportError:
            raise ProviderError("install_transformers_for_live_token_count") from None
        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True,
                                                  trust_remote_code=False)

        def count(messages: Messages) -> int:
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
            if isinstance(ids, dict) or hasattr(ids, "keys"):
                ids = ids["input_ids"]
            return len(ids)

        return cls(run_dir, model=model, base_url=url, api_key=key, count_input=count,
                   tokenizer_id=digest.hexdigest(), limits=limits)

    def _reserve(self, db, case_id, count, retry):
        limits = self.limits
        state = db.execute("SELECT * FROM state").fetchone()
        if state["halted"]:
            raise AllowanceUnavailable("execution_halted_" + state["halted"])
        n, charge = db.execute("""SELECT COUNT(*), COALESCE(SUM(COALESCE(output_tokens,
                                                    reserved)), 0) FROM attempts""").fetchone()
        if n >= limits.max_calls or charge + limits.max_output > limits.max_generated:
            raise AllowanceUnavailable("approved_allowance_exhausted")
        delay = state["next_start"] - self.clock()
        if delay > limits.timeout_s:
            raise AllowanceUnavailable("provider_cooldown")
        if delay > 0:
            self.sleep(delay)
        start = self.clock()
        cursor = db.execute("""INSERT INTO attempts
            (case_id, started, retry, reserved, count_input, status)
            VALUES (?,?,?,?,?,'reserved_unknown')""", (case_id, start, retry, limits.max_output, count))
        db.execute("UPDATE state SET next_start=?", (start + limits.min_interval_s,))
        db.commit()
        return cursor.lastrowid, start

    def complete(self, messages: Messages, *, case_id: str) -> str:
        count = self.count_input(messages)
        if type(count) is not int or not 0 < count <= self.limits.max_input:
            raise ProviderError("input_token_limit")
        payload = {"model": self.model, "messages": messages,
                   "max_tokens": self.limits.max_output, "temperature": 0, "stream": False}
        with self.lockfile.open("a") as lock, _connect(self.dbfile) as db:
            fcntl.flock(lock, fcntl.LOCK_EX)
            for retry in (0, 1):
                request_id, start = self._reserve(db, case_id, count, retry)
                try:
                    reply = self.transport(self.url, self._key, payload, self.limits.timeout_s)
                except ProviderError:
                    reply = Reply(-1)
                except (ConnectionError, TimeoutError, OSError):
                    reply = Reply(0)
                end = self.clock()
                result = reply.payload if isinstance(reply.payload, dict) else {}
                usage = result.get("usage")
                usage = usage if isinstance(usage, dict) else {}
                prompt = _usage_value(usage, "prompt_tokens")
                completion = _usage_value(usage, "completion_tokens")
                content = None
                status = "provider_io" if reply.status == 0 else f"http_{reply.status}"
                if reply.status == 200:
                    try:
                        choice = result["choices"][0]
                        content = choice["message"]["content"]
                        if choice.get("finish_reason") == "length":
                            status = "truncated_completion"
                        elif isinstance(content, str) and content.strip():
                            status = "ok"
                        else:
                            status = "invalid_completion"
                    except (TypeError, KeyError, IndexError):
                        status = "invalid_completion"
                halted = None
                transient = reply.status in (0, 408, 500, 502, 503, 504)
                if (prompt is not None and prompt > self.limits.max_input or
                        completion is not None and completion > self.limits.max_output):
                    status = halted = "server_token_limit_mismatch"
                elif reply.status in (401, 403, 429) or retry and transient:
                    halted = status
                if status != "ok" and not halted:
                    previous = db.execute("SELECT status FROM attempts WHERE id < ? ORDER BY id DESC LIMIT 1",
                                          (request_id,)).fetchone()
                    if previous and previous[0] != "ok":
                        halted = "consecutive_failures"
                db.execute("UPDATE attempts SET status=?, input_tokens=?, output_tokens=?, latency_ms=? WHERE id=?",
                           (status, prompt, completion, max(0, end-start)*1000, request_id))
                db.execute("UPDATE state SET halted=?, next_start=MAX(next_start, ?)",
                           (halted, _retry_time(reply.retry_after, end)))
                db.commit()
                if status == "ok":
                    return content.strip()
                if halted or not transient or retry:
                    raise ProviderError(status)
        raise ProviderError("request_incomplete")

    def usage(self) -> list[dict]:
        with _connect(self.dbfile) as db:
            return [dict(row) for row in db.execute("SELECT * FROM attempts ORDER BY id")]

    def export_usage(self, dest: Path, run_id: str) -> None:
        fields = ["run_id", "case_id", "provider", "request_id", "start_utc", "latency_ms",
                  "input_tokens", "output_tokens", "status", "retry", "cache_hit"]
        with dest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fields)
            writer.writeheader()
            for row in self.usage():
                writer.writerow(dict(run_id=run_id, case_id=row["case_id"], provider=self.model,
                    request_id=row["id"], start_utc=datetime.fromtimestamp(row["started"], timezone.utc).isoformat(),
                    latency_ms=row["latency_ms"], input_tokens=row["input_tokens"],
                    output_tokens=row["output_tokens"], status=row["status"], retry=row["retry"], cache_hit="NA"))
