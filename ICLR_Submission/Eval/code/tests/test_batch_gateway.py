"""batch_gateway -- the lockstep Batch-API transport, against a fake OpenAI client.

    cd code && python -m pytest tests/test_batch_gateway.py -q
"""

import io
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import batch_gateway as bg  # noqa: E402


def _completion_body(text, prompt_tokens=10, cached=0, completion_tokens=3):
    return {"id": "chatcmpl-x", "object": "chat.completion", "created": 0, "model": "gpt-4o",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": text}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens,
                      "prompt_tokens_details": {"cached_tokens": cached}}}


class FakeClient:
    """Records uploads and jobs; answers every request with its own custom_id
    (or an error for ids listed in `fail_ids`; a whole job fails when
    `fail_job` is set)."""

    def __init__(self, name, fail_ids=(), fail_job=False):
        self.name, self.fail_ids, self.fail_job = name, set(fail_ids), fail_job
        self.uploads = []
        self.jobs = {}
        self._n = 0
        self.files = SimpleNamespace(create=self._files_create, content=self._files_content)
        self.batches = SimpleNamespace(create=self._batches_create, retrieve=self._batches_retrieve)

    def _files_create(self, file, purpose):
        assert purpose == "batch"
        data = file.read()
        self._n += 1
        fid = f"file-{self.name}-{self._n}"
        self.uploads.append((fid, data))
        return SimpleNamespace(id=fid)

    def _batches_create(self, input_file_id, endpoint, completion_window):
        assert endpoint == "/v1/chat/completions" and completion_window == "24h"
        self._n += 1
        jid = f"batch-{self.name}-{self._n}"
        self.jobs[jid] = {"input": input_file_id, "polls": 0}
        return SimpleNamespace(id=jid, status="validating", output_file_id=None, error_file_id=None)

    def _batches_retrieve(self, jid):
        j = self.jobs[jid]
        j["polls"] += 1
        if j["polls"] < 2:                       # one "in_progress" poll before the terminal state
            return SimpleNamespace(id=jid, status="in_progress", output_file_id=None, error_file_id=None)
        if self.fail_job:
            return SimpleNamespace(id=jid, status="failed", output_file_id=None, error_file_id=None)
        return SimpleNamespace(id=jid, status="completed", output_file_id=f"out-{jid}", error_file_id=None)

    def _files_content(self, fid):
        jid = fid.removeprefix("out-")
        data = next(d for f, d in self.uploads if f == self.jobs[jid]["input"])
        lines = []
        for raw in data.decode("utf-8").splitlines():
            req = json.loads(raw)
            cid = req["custom_id"]
            if cid in self.fail_ids:
                lines.append(json.dumps({"custom_id": cid, "response": {"status_code": 400, "body": {"error": {"message": "bad"}}}}))
            else:
                echo = f"{self.name}:{cid}:{req['body']['messages'][-1]['content']}"
                lines.append(json.dumps({"custom_id": cid, "response": {"status_code": 200, "body": _completion_body(echo, cached=7)}}))
        return SimpleNamespace(text="\n".join(lines) + "\n")


def _kwargs(text, extra=None):
    kw = {"model": "gpt-4o", "messages": [{"role": "user", "content": text}], "max_completion_tokens": 50,
          "temperature": 0.7, "seed": 1}
    if extra is not None:
        kw["extra_body"] = extra
    return kw


def test_rest_body_flattens_extra_body_and_keeps_the_rest():
    body = bg.rest_body(_kwargs("hi", {"prompt_cache_key": "PMC1", "service_tier": "flex"}))
    assert body["prompt_cache_key"] == "PMC1" and body["service_tier"] == "flex"
    assert "extra_body" not in body and body["seed"] == 1 and body["temperature"] == 0.7


def test_chunk_by_bytes_respects_the_cap_and_order():
    items = [(f"r{i}", b"x" * 10) for i in range(10)]
    chunks = bg.chunk_by_bytes(items, 34)          # 3 lines of 11 bytes fit
    assert [len(c) for c in chunks] == [3, 3, 3, 1]
    assert [cid for c in chunks for cid, _ in c] == [f"r{i}" for i in range(10)]
    assert bg.chunk_by_bytes([("big", b"y" * 100)], 10) == [[("big", b"y" * 100)]]


def test_one_wave_groups_by_account_and_returns_chat_completions():
    clients = {0: FakeClient("A"), 1: FakeClient("B")}
    gw = bg.BatchGateway(lambda i: clients[i], idle_s=0.3, poll_s=0.02, log=lambda m: None)
    results = {}

    def worker(i):
        results[i] = gw.submit(i % 2, _kwargs(f"turn-{i}"))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert all(not t.is_alive() for t in threads), "every thread got its result"
    assert gw.waves == 1, "all six requests travelled in ONE wave"
    for i, r in results.items():
        assert r.choices[0].message.content.endswith(f":turn-{i}")
        assert r.choices[0].message.content.startswith("A:" if i % 2 == 0 else "B:")
        assert r.usage.prompt_tokens == 10 and r.usage.prompt_tokens_details.cached_tokens == 7
    assert len(clients[0].jobs) == 1 and len(clients[1].jobs) == 1
    assert len(gw.jobs) == 2 and {j["key_idx"] for j in gw.jobs} == {0, 1}
    gw.stop()


def test_error_lines_raise_only_in_their_thread():
    client = FakeClient("A", fail_ids={"r2"})
    gw = bg.BatchGateway(lambda i: client, idle_s=0.3, poll_s=0.02, log=lambda m: None)
    out = {}

    def worker(i):
        try:
            out[i] = gw.submit(0, _kwargs(f"t{i}")).choices[0].message.content
        except RuntimeError as e:
            out[i] = f"ERR {e}"

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    errs = [v for v in out.values() if str(v).startswith("ERR")]
    oks = [v for v in out.values() if not str(v).startswith("ERR")]
    assert len(errs) == 1 and "bad" in errs[0] and len(oks) == 2
    gw.stop()


def test_failed_job_fails_every_request_of_that_job():
    client = FakeClient("A", fail_job=True)
    gw = bg.BatchGateway(lambda i: client, idle_s=0.3, poll_s=0.02, log=lambda m: None)
    with pytest.raises(RuntimeError, match="ended failed"):
        gw.submit(0, _kwargs("x"))
    gw.stop()


def test_min_wave_waits_for_the_round_but_max_idle_releases_the_tail():
    import time
    client = FakeClient("A")
    gw = bg.BatchGateway(lambda i: client, idle_s=0.2, poll_s=0.02, min_wave=3, max_idle_s=1.5,
                         log=lambda m: None)
    t0 = time.monotonic()
    done = {}

    def worker(i):
        gw.submit(0, _kwargs(f"t{i}"))
        done[i] = time.monotonic() - t0

    a = threading.Thread(target=worker, args=(0,)); a.start()
    time.sleep(0.6)                      # idle rule alone would have closed a wave of 1 by now
    assert gw.waves == 0 and gw.pending() == 1, "below min_wave: the wave stays open"
    b = threading.Thread(target=worker, args=(1,)); c = threading.Thread(target=worker, args=(2,))
    b.start(); c.start()
    for t in (a, b, c):
        t.join(timeout=10)
    assert gw.waves == 1, "the third request completed the round -> one wave for all three"
    # the tail: a lone request is released by max_idle_s even though min_wave is not met
    d = threading.Thread(target=worker, args=(3,)); d.start(); d.join(timeout=10)
    assert not d.is_alive() and gw.waves == 2
    gw.stop()


def test_min_wave_adapts_to_a_shrinking_population():
    client = FakeClient("A")
    gw = bg.BatchGateway(lambda i: client, idle_s=0.2, poll_s=0.02, min_wave=100, max_idle_s=1.2,
                         log=lambda m: None)

    def burst(n):
        ts = [threading.Thread(target=lambda i=i: gw.submit(0, _kwargs(f"t{i}"))) for i in range(n)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(timeout=10)
        return ts

    import time
    t0 = time.monotonic()
    burst(6)                                  # below min_wave: released by max_idle (1.2 s)
    first = time.monotonic() - t0
    assert gw.waves == 1 and first >= 1.0
    t1 = time.monotonic()
    burst(5)                                  # >= 90% of the previous wave: released after idle_s only
    second = time.monotonic() - t1
    assert gw.waves == 2 and second < 1.0, f"tail wave should not wait for max_idle (took {second:.2f}s)"
    gw.stop()


def test_transient_submit_errors_are_retried_and_a_dead_account_fails_only_its_chunk(monkeypatch):
    monkeypatch.setattr(bg.BatchGateway, "SUBMIT_BACKOFF_S", (0.01, 0.01, 0.01))
    flaky, dead = FakeClient("F"), FakeClient("D")
    orig = flaky._files_create
    calls = {"n": 0}

    def flaky_create(file, purpose):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("Error code: 520")
        return orig(file, purpose)

    flaky.files = SimpleNamespace(create=flaky_create, content=flaky._files_content)

    def dead_create(file, purpose):
        raise RuntimeError("Error code: 520")

    dead.files = SimpleNamespace(create=dead_create, content=dead._files_content)
    clients = {0: flaky, 1: dead}
    gw = bg.BatchGateway(lambda i: clients[i], idle_s=0.3, poll_s=0.02, log=lambda m: None)
    out = {}

    def worker(i):
        try:
            out[i] = gw.submit(i % 2, _kwargs(f"t{i}")).choices[0].message.content
        except RuntimeError as e:
            out[i] = f"ERR {e}"

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert out[0].startswith("F:") and out[2].startswith("F:"), "the flaky account succeeded on its third try"
    assert out[1].startswith("ERR") and "after 4 attempts" in out[1] and out[3].startswith("ERR")
    assert gw.waves == 1 and calls["n"] == 3
    gw.stop()


def test_stalled_job_is_cancelled_and_its_finished_replies_are_released(monkeypatch):
    """One of 10 requests never completes: after STALL_S the job is cancelled, the
    9 finished replies come back, the straggler errors (and would retry)."""
    monkeypatch.setattr(bg.BatchGateway, "STALL_S", 0.3)
    client = FakeClient("A")
    state = {"polls": 0, "cancelled": False}

    def retrieve(jid):
        state["polls"] += 1
        counts = SimpleNamespace(total=10, completed=9, failed=0)
        if state["cancelled"]:
            return SimpleNamespace(id=jid, status="cancelled", output_file_id=f"out-{jid}", error_file_id=None,
                                   request_counts=counts)
        return SimpleNamespace(id=jid, status="in_progress", output_file_id=None, error_file_id=None,
                               request_counts=counts)

    def cancel(jid):
        state["cancelled"] = True
        return SimpleNamespace(id=jid, status="cancelling")

    client.batches = SimpleNamespace(create=client._batches_create, retrieve=retrieve, cancel=cancel)
    orig_content = client._files_content

    def content(fid):                        # the straggler (r10) has no output line
        text = orig_content(fid).text
        return SimpleNamespace(text="\n".join(l for l in text.splitlines() if '"custom_id": "r10"' not in l) + "\n")

    client.files = SimpleNamespace(create=client._files_create, content=content)
    gw = bg.BatchGateway(lambda i: client, idle_s=0.3, poll_s=0.05, log=lambda m: None)
    out = {}

    def worker(i):
        try:
            out[i] = gw.submit(0, _kwargs(f"t{i}")).choices[0].message.content
        except RuntimeError as e:
            out[i] = f"ERR {e}"

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
    assert state["cancelled"], "the stalled job was cancelled"
    errs = [v for v in out.values() if str(v).startswith("ERR")]
    assert len(errs) == 1 and "without a response" in errs[0]
    assert sum(1 for v in out.values() if str(v).startswith("A:")) == 9
    gw.stop()


def test_chunking_splits_a_big_wave_into_several_jobs():
    client = FakeClient("A")
    gw = bg.BatchGateway(lambda i: client, idle_s=0.3, poll_s=0.02, max_bytes=600, log=lambda m: None)
    threads = [threading.Thread(target=lambda i=i: gw.submit(0, _kwargs("p" * 200 + str(i)))) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    assert len(client.jobs) >= 2 and gw.waves == 1
    gw.stop()
