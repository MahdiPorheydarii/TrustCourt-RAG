import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from trustcourt.provider import AllowanceUnavailable, Limits, ProviderError, QwenProvider, Reply, _retry_time


class Clock:
    def __init__(self):
        self.t = 100.0
    def now(self):
        return self.t
    def sleep(self, seconds):
        self.t += seconds


def ok(output=3):
    return Reply(200, {"choices":[{"message":{"content":"generated"}}],
                       "usage":{"prompt_tokens":6,"completion_tokens":output}})


def client(path, responses, *, clock=None, counter=lambda m: 6, limits=Limits()):
    clock = clock or Clock()
    def transport(url,key,payload,timeout):
        response = responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response
    return QwenProvider(path, model="fixture", base_url="https://fixture.invalid/v1", api_key="fixture-secret",
                        count_input=counter, tokenizer_id="fixture", transport=transport,
                        clock=clock.now, sleep=clock.sleep, limits=limits)


MSG = [dict(role="user", content="must not appear in usage logs")]


def test_off_by_default_and_https_only(tmp_path):
    with pytest.raises(ProviderError, match="disabled"):
        QwenProvider.from_env(tmp_path, tmp_path, live=False)
    for url in ["http://bad.invalid", "https://user:pwd@bad.invalid", "https://bad.invalid/?key=x"]:
        with pytest.raises(ValueError, match="HTTPS"):
            QwenProvider(tmp_path, model="fixture", base_url=url, api_key="key",
                         count_input=lambda m: 1, tokenizer_id="fixture")


def test_retry_spacing_shared_across_restarts(tmp_path):
    clock = Clock()
    limits = Limits(max_calls=3)
    p = client(tmp_path,[Reply(503, retry_after="8"),ok()],clock=clock,limits=limits)
    assert p.complete(MSG,case_id="1") == "generated"
    p = client(tmp_path,[ok()],clock=clock,limits=limits)
    assert p.complete(MSG,case_id="2") == "generated"
    assert [r["started"] for r in p.usage()] == [100,108,113]
    assert [r["retry"] for r in p.usage()] == [0,1,0]
    with pytest.raises(AllowanceUnavailable,match="exhausted"):
        p.complete(MSG,case_id="3")
    p.export_usage(tmp_path/"usage.csv","fixture")
    content = (tmp_path/"usage.csv").read_text()
    assert "must not appear" not in content and "fixture-secret" not in content
    assert len(content.splitlines()) == 4


def test_429_latches_across_instances(tmp_path):
    p = client(tmp_path,[Reply(429,retry_after="15")])
    with pytest.raises(ProviderError,match="429"):
        p.complete(MSG,case_id="1")
    with pytest.raises(AllowanceUnavailable,match="halted"):
        client(tmp_path,[]).complete(MSG,case_id="2")
    assert len(p.usage()) == 1


def test_failures_stop_after_one_retry(tmp_path):
    p = client(tmp_path,[Reply(503),Reply(503)])
    with pytest.raises(ProviderError, match="503"):
        p.complete(MSG,case_id="1")
    with pytest.raises(AllowanceUnavailable):
        p.complete(MSG,case_id="2")
    assert len(p.usage()) == 2


def test_missing_or_interrupted_usage_is_charged_conservatively(tmp_path):
    limits = Limits(max_output=10,max_generated=20)
    p = client(tmp_path,[Reply(200,{"choices":[{"message":{"content":"text"}}]}),KeyboardInterrupt()],
               limits=limits)
    assert p.complete(MSG,case_id="1") == "text"
    with pytest.raises(KeyboardInterrupt):
        p.complete(MSG,case_id="2")
    with pytest.raises(AllowanceUnavailable,match="exhausted"):
        client(tmp_path,[],limits=limits).complete(MSG,case_id="3")
    assert p.usage()[-1]["status"] == "reserved_unknown"


def test_bad_token_counts_and_truncation(tmp_path):
    p = client(tmp_path,[],counter=lambda m: 4097)
    with pytest.raises(ProviderError,match="input_token_limit"):
        p.complete(MSG,case_id="1")
    assert not p.usage()
    p = client(tmp_path,[Reply(200,{"choices":[{"message":{"content":"partial"},"finish_reason":"length"}]})])
    with pytest.raises(ProviderError,match="truncated"):
        p.complete(MSG,case_id="2")
    p = client(tmp_path,[ok(400)])
    with pytest.raises(ProviderError,match="server_token_limit"):
        p.complete(MSG,case_id="3")


def test_shared_quota_under_concurrency(tmp_path):
    limits = Limits(max_calls=1)
    providers = [client(tmp_path,[ok()],limits=limits) for _ in range(2)]
    barrier = threading.Barrier(2)
    def call(p):
        barrier.wait()
        try:
            return p.complete(MSG,case_id="case")
        except AllowanceUnavailable:
            return "blocked"
    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(call,providers)) == ["blocked","generated"]
    assert len(providers[0].usage()) == 1


def test_execution_identity_cannot_change(tmp_path):
    client(tmp_path,[])
    with pytest.raises(ProviderError,match="configuration_changed"):
        client(tmp_path,[],limits=Limits(max_calls=2))
    assert _retry_time("Mon, 01 Jan 2024 00:00:00 GMT",0) == 1704067200


def test_provider_factory_cannot_transfer_local_material_by_environment_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("LLMS__CLASSIFIER__MODEL","fixture")
    monkeypatch.setenv("LLMS__CLASSIFIER__API_KEY","fixture")
    monkeypatch.setenv("LLMS__CLASSIFIER__BASE_URL","https://remote.invalid/v1")
    with pytest.raises(ProviderError,match="local_only_endpoint_required"):
        QwenProvider.from_env(tmp_path,tmp_path,live=True)
