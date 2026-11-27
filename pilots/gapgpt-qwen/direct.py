"""TLS requests to the GapGPT API bound to a physical macOS network interface."""
import http.client
import ipaddress
import json
import platform
import re
import socket
import ssl
import subprocess
import time
from pathlib import Path

from trustcourt.provider import ProviderError, Reply

HOST = "api.gapgpt.app"
BASE = f"https://{HOST}/v1"
INTERFACE = "en0"
WORK = Path(__file__).resolve().parents[2] / ".private/gapgpt-20261127"
MAX_BODY = 4 * 1024 * 1024


def direct_socket(timeout):
    if platform.system() != "Darwin":
        raise RuntimeError("This bound-socket runner requires Darwin")
    idx = socket.if_nametoindex(INTERFACE)
    source = subprocess.check_output(["ipconfig", "getifaddr", INTERFACE], text=True).strip()
    until = time.monotonic() + timeout
    addresses = socket.getaddrinfo(HOST, 443, socket.AF_INET, socket.SOCK_STREAM)
    ctx = ssl.create_default_context()
    last_error = None
    for _, _, _, _, peer in addresses:
        if not ipaddress.ip_address(peer[0]).is_global:
            continue
        raw = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            # Darwin IP_BOUND_IF. Both outgoing interface and source address are checked.
            raw.setsockopt(socket.IPPROTO_IP, 25, idx)
            raw.bind((source, 0))
            raw.settimeout(max(0.1, until - time.monotonic()))
            raw.connect(peer)
            if raw.getsockopt(socket.IPPROTO_IP, 25) != idx or raw.getsockname()[0] != source:
                raise RuntimeError("unexpected network route")
            return ctx.wrap_socket(raw, server_hostname=HOST)
        except OSError as exc:
            last_error = exc
            raw.close()
        if time.monotonic() >= until:
            break
    raise ConnectionError("GapGPT unreachable on selected interface") from last_error


def request(resource, key, payload=None, timeout=20):
    if resource not in {"/v1/models", "/v1/chat/completions"}:
        raise ValueError("unexpected endpoint")
    headers = {"Authorization": "Bearer " + key, "Accept": "application/json", "Cache-Control": "no-cache"}
    body = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload, ensure_ascii=False).encode()
    conn = http.client.HTTPSConnection(HOST, timeout=timeout)
    try:
        conn.sock = direct_socket(timeout)
        conn.request("GET" if body is None else "POST", resource, body, headers)
        reply = conn.getresponse()
        raw = reply.read(MAX_BODY + 1)
        if len(raw) > MAX_BODY:
            raise ProviderError("response_too_large")
        try:
            obj = json.loads(raw)
        except (ValueError, UnicodeError):
            obj = {}
        return reply.status, obj if isinstance(obj, dict) else {}, reply.getheader("Retry-After")
    finally:
        conn.close()


def complete(url, key, payload, timeout, *, log_dir=WORK):
    if url != BASE + "/chat/completions":
        raise ValueError("unexpected chat endpoint")
    status, data, after = request("/v1/chat/completions", key, payload, timeout)
    model = data.get("model")
    record = {"http_status": status, "requested_model": payload["model"],
              "returned_model": model if isinstance(model,str) and re.fullmatch(r"[\w.\-:/]{1,160}",model) else None}
    if status != 200:
        error = data.get("error")
        code = error.get("code") if isinstance(error,dict) else None
        if isinstance(code,(str,int)) and re.fullmatch(r"[\w.-]{1,64}",str(code)) and not str(code).startswith("sk-"):
            record["error_code"] = code
    if status == 200:
        choices = data.get("choices", [])
        first = choices[0] if isinstance(choices,list) and choices and isinstance(choices[0],dict) else {}
        reason = first.get("finish_reason")
        if reason in {"length", "stop", "content_filter", "tool_calls"}:
            record["finish_reason"] = reason
        usage = data.get("usage")
        details = usage.get("completion_tokens_details") if isinstance(usage, dict) else None
        if isinstance(details, dict) and type(details.get("reasoning_tokens")) is int:
            record["reported_reasoning_tokens"] = details["reasoning_tokens"]
    with (log_dir/"chat_responses.jsonl").open("a") as out:
        out.write(json.dumps(record)+"\n")
    return Reply(status, data if status==200 else None, after)
