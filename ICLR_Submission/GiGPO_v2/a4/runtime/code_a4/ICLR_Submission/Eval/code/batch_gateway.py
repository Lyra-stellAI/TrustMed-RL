"""Lockstep OpenAI Batch-API transport for the doctor (2026-09-12).

WHY. The environment is interactive: every doctor turn's prompt carries the
patient's / the environment's reply to the previous turn, so one episode cannot
be handed to the Batch API as a whole. What CAN be batched is a turn-ROUND: with
every episode of a pass in flight at once (`--workers` >= the episodes left),
each episode thread posts its next doctor request here and blocks; when no new
request has arrived for `idle_s` the gateway closes the wave, ships it as Batch
jobs (one per account, chunked under the 200 MB file limit), polls them, and
wakes every thread with its ChatCompletion. The episode threads then make their
live patient call and post the next turn, which becomes the next wave. A pass is
~26 waves (the longest episode's turn count). Amber 2026-09-12 07:47: "不交互，
用 batch api 加 caching 跑 gpt4o" -- Batch = half the live price; prompt caching
does not apply inside the Batch API, so the wave shape is the whole saving.

Fits sp_consult through the request seam only: `sp_consult_baseline` routes a
doctor `_create` to `BatchGateway.submit`, which returns the same
`ChatCompletion` object `client.chat.completions.create` would, so the retry
loop, the usage/cost ledger and the parser above it are untouched. A request the
Batch API rejects (an error line, a failed/expired job) raises in its thread;
the env's own retry loop re-posts it into a later wave.

Rate/size facts this code leans on (OpenAI Batch, 2025-2026): input file <= 200
MB and <= 50,000 lines; `completion_window` 24h; a job ends in one of
completed / failed / expired / cancelled; output lines carry
{custom_id, response: {status_code, body}} or {custom_id, error}.
"""

from __future__ import annotations

import io
import json
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable

WAVE_IDLE_S = 30.0            # a wave closes this long after the last request arrived
POLL_S = 30.0                 # batch status poll interval
MAX_BYTES = 150_000_000       # per batch input file (OpenAI limit 200 MB)
RESULT_TIMEOUT_S = 26 * 3600  # a thread gives up waiting after the 24h window + slack
TERMINAL = ("completed", "failed", "expired", "cancelled")


def rest_body(kwargs: dict) -> dict:
    """SDK `chat.completions.create(**kwargs)` kwargs -> the JSON body of a batch
    line: `extra_body` is flattened into the top level, exactly as the SDK does
    when it builds the request."""
    body = {k: v for k, v in kwargs.items() if k != "extra_body"}
    body.update(kwargs.get("extra_body") or {})
    return body


def chunk_by_bytes(items: list[tuple[str, bytes]], max_bytes: int) -> list[list[tuple[str, bytes]]]:
    """Split (custom_id, line) pairs into chunks whose line bytes stay under
    max_bytes (a single oversize line still gets its own chunk). Order kept."""
    chunks: list[list[tuple[str, bytes]]] = []
    cur: list[tuple[str, bytes]] = []
    size = 0
    for cid, line in items:
        n = len(line) + 1
        if cur and size + n > max_bytes:
            chunks.append(cur)
            cur, size = [], 0
        cur.append((cid, line))
        size += n
    if cur:
        chunks.append(cur)
    return chunks


@dataclass
class _Entry:
    key_idx: int
    body: dict
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: str | None = None


def _log(msg: str) -> None:
    print(f"[batch-gateway] {msg}", file=sys.stderr, flush=True)


class BatchGateway:
    def __init__(self, client_for: Callable[[int], Any], *, idle_s: float = WAVE_IDLE_S,
                 poll_s: float = POLL_S, max_bytes: int = MAX_BYTES,
                 completion_window: str = "24h", log: Callable[[str], None] = _log,
                 result_timeout_s: float = RESULT_TIMEOUT_S, min_wave: int = 1,
                 max_idle_s: float | None = None) -> None:
        """A wave closes when no request has arrived for `idle_s` AND at least
        `min_wave` requests are waiting -- or, whatever the count, after
        `max_idle_s` of silence (the tail of a pass, when fewer episodes are
        alive than `min_wave`). min_wave=1 is the plain idle rule."""
        self.client_for = client_for
        self.idle_s, self.poll_s, self.max_bytes = float(idle_s), float(poll_s), int(max_bytes)
        self.completion_window, self.log, self.result_timeout_s = completion_window, log, result_timeout_s
        self.min_wave = max(1, int(min_wave))
        self.max_idle_s = float(max_idle_s) if max_idle_s is not None else self.idle_s
        self._pending: dict[str, _Entry] = {}
        self._lock = threading.Lock()
        self._last_post = 0.0
        self._seq = 0
        self._last_wave_size = 0
        self.waves = 0
        self.jobs: list[dict] = []          # provenance: every batch job this gateway submitted
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="batch-gateway", daemon=True)
        self._thread.start()

    # --- the episode-thread side ------------------------------------------
    def submit(self, key_idx: int, kwargs: dict) -> Any:
        """Park one doctor request in the current wave; block until its
        ChatCompletion (or the wave's error) comes back."""
        entry = _Entry(key_idx, rest_body(kwargs))
        with self._lock:
            self._seq += 1
            cid = f"r{self._seq}"
            self._pending[cid] = entry
            self._last_post = time.monotonic()
        if not entry.done.wait(self.result_timeout_s):
            raise TimeoutError(f"batch gateway: no result for {cid} within {self.result_timeout_s:.0f}s")
        if entry.error:
            raise RuntimeError(f"batch gateway: {entry.error}")
        return entry.result

    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    def stop(self) -> None:
        self._stop = True

    # --- the gateway thread -------------------------------------------------
    def _loop(self) -> None:
        while not self._stop:
            time.sleep(min(1.0, self.idle_s / 4 or 0.05))
            with self._lock:
                if not self._pending:
                    continue
                idle = time.monotonic() - self._last_post
                # the population only shrinks at the tail of a pass: once a wave was smaller
                # than min_wave, the next round is complete at ~90% of that size, not at min_wave
                need = self.min_wave
                if self._last_wave_size:
                    need = min(need, max(1, int(0.9 * self._last_wave_size)))
                if not ((idle >= self.idle_s and len(self._pending) >= need)
                        or idle >= self.max_idle_s):
                    continue
                wave, self._pending = self._pending, {}
                self._last_wave_size = len(wave)
                self.waves += 1
                n = self.waves
            try:
                self._run_wave(n, wave)
            except Exception as e:                                   # noqa: BLE001
                self.log(f"wave {n}: FAILED {type(e).__name__}: {str(e)[:300]}")
                for entry in wave.values():
                    if entry.result is None and entry.error is None:
                        entry.error = f"wave {n} failed: {type(e).__name__}: {str(e)[:200]}"
            finally:
                for entry in wave.values():
                    if entry.result is None and entry.error is None:
                        entry.error = f"wave {n}: no response line for this request"
                    entry.done.set()

    SUBMIT_BACKOFF_S = (5.0, 15.0, 45.0)     # a chunk's upload/create is retried this many times before it fails alone

    def _submit_chunk(self, client: Any, payload: bytes, name: str) -> Any:
        """Upload + create one Batch job, retrying transient API errors (a
        Cloudflare 520 killed a whole 600-request wave on 2026-09-12). Raises
        after the last attempt; the caller fails only that chunk's entries."""
        last: Exception | None = None
        for i, wait in enumerate((0.0,) + self.SUBMIT_BACKOFF_S):
            if wait:
                self.log(f"{name}: submit attempt {i} failed ({type(last).__name__}: {str(last)[:120]}); retry in {wait:.0f}s")
                time.sleep(wait)
            try:
                buf = io.BytesIO(payload)
                buf.name = f"{name}.jsonl"
                fh = client.files.create(file=buf, purpose="batch")
                return client.batches.create(input_file_id=fh.id, endpoint="/v1/chat/completions",
                                             completion_window=self.completion_window)
            except Exception as e:                                   # noqa: BLE001
                last = e
        raise RuntimeError(f"{name}: submit failed after {1 + len(self.SUBMIT_BACKOFF_S)} attempts: "
                           f"{type(last).__name__}: {str(last)[:200]}")

    def _run_wave(self, n: int, wave: dict[str, _Entry]) -> None:
        t0 = time.monotonic()
        by_key: dict[int, list[tuple[str, bytes]]] = {}
        for cid, entry in wave.items():
            line = json.dumps({"custom_id": cid, "method": "POST", "url": "/v1/chat/completions",
                               "body": entry.body}, ensure_ascii=False).encode("utf-8")
            by_key.setdefault(entry.key_idx, []).append((cid, line))
        jobs: list[tuple[Any, Any, list[str]]] = []
        total_bytes = 0
        n_failed_chunks = 0
        for key_idx, items in by_key.items():
            client = self.client_for(key_idx)
            for ci, chunk in enumerate(chunk_by_bytes(items, self.max_bytes)):
                payload = b"\n".join(line for _, line in chunk) + b"\n"
                total_bytes += len(payload)
                name = f"wave{n}_k{key_idx}_c{ci}"
                try:
                    job = self._submit_chunk(client, payload, name)
                except Exception as e:                               # noqa: BLE001
                    n_failed_chunks += 1
                    self.log(f"wave {n}: {name} NOT submitted -- {str(e)[:200]}")
                    for cid, _ in chunk:
                        wave[cid].error = f"wave {n}: {str(e)[:200]}"
                    continue
                jobs.append((client, job, [cid for cid, _ in chunk]))
                self.jobs.append({"wave": n, "key_idx": key_idx, "batch_id": job.id,
                                  "requests": len(chunk), "bytes": len(payload),
                                  "submitted": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        self.log(f"wave {n}: {len(wave)} request(s) in {len(jobs)} job(s) over {len(by_key)} account(s)"
                 f"{f', {n_failed_chunks} chunk(s) failed to submit' if n_failed_chunks else ''}, "
                 f"{total_bytes / 1e6:.1f} MB uploaded in {time.monotonic() - t0:.0f}s; polling every {self.poll_s:.0f}s")
        remaining = jobs
        progress: dict[str, tuple[int, float]] = {}   # job id -> (completed count, when it last changed)
        while remaining:
            time.sleep(self.poll_s)
            still = []
            for client, job, cids in remaining:
                try:
                    job = client.batches.retrieve(job.id)
                except Exception as e:                               # noqa: BLE001
                    self.log(f"wave {n}: poll of {job.id} failed ({type(e).__name__}); retrying next poll")
                    still.append((client, job, cids))
                    continue
                self._cancel_if_stalled(client, job, progress, n)
                if job.status in TERMINAL:
                    try:
                        self._collect(client, job, cids, wave)
                    except Exception as e:                           # noqa: BLE001
                        self.log(f"wave {n}: collect of {job.id} failed ({type(e).__name__}: {str(e)[:120]}); retrying next poll")
                        still.append((client, job, cids))
                else:
                    still.append((client, job, cids))
            remaining = still
        ok = sum(1 for e in wave.values() if e.result is not None)
        self.log(f"wave {n}: done in {(time.monotonic() - t0) / 60:.1f} min -- {ok} ok, {len(wave) - ok} error(s)")

    STALL_S = 480.0            # a job whose completed count has not moved for this long ...
    STALL_MIN_DONE = 0.9       # ... while >= this share of its requests are done is cancelled:

    def _cancel_if_stalled(self, client: Any, job: Any, progress: dict, n: int) -> None:
        """Straggler guard (2026-09-12: three waves sat 15-30 min on one request
        out of 30-160 while the other 99% were done). Cancelling releases the
        finished replies through the output file; the stragglers error and the
        env re-posts them into the next wave."""
        if job.status != "in_progress":
            return
        counts = getattr(job, "request_counts", None)
        total = int(getattr(counts, "total", 0) or 0)
        done = int(getattr(counts, "completed", 0) or 0) + int(getattr(counts, "failed", 0) or 0)
        now = time.monotonic()
        last_done, since = progress.get(job.id, (-1, now))
        if done != last_done:
            progress[job.id] = (done, now)
            return
        if total and done < total and done >= self.STALL_MIN_DONE * total and now - since >= self.STALL_S:
            self.log(f"wave {n}: {job.id} stalled at {done}/{total} for {(now - since) / 60:.0f} min -- cancelling, "
                     f"the {total - done} straggler(s) retry in the next wave")
            try:
                client.batches.cancel(job.id)
            except Exception as e:                                   # noqa: BLE001
                self.log(f"wave {n}: cancel of {job.id} failed ({type(e).__name__}: {str(e)[:120]})")
            progress[job.id] = (done, now)                           # do not re-cancel every poll

    def _collect(self, client: Any, job: Any, cids: list[str], wave: dict[str, _Entry]) -> None:
        from openai.types.chat import ChatCompletion
        if getattr(job, "output_file_id", None):
            for line in client.files.content(job.output_file_id).text.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                entry = wave.get(row.get("custom_id"))
                if entry is None:
                    continue
                resp = row.get("response") or {}
                if row.get("error") or int(resp.get("status_code") or 200) != 200:
                    entry.error = (f"batch {job.id}: {json.dumps(row.get('error') or resp.get('body'))[:300]}")
                    continue
                entry.result = ChatCompletion.model_validate(resp["body"])
        if getattr(job, "error_file_id", None):
            for line in client.files.content(job.error_file_id).text.splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                entry = wave.get(row.get("custom_id"))
                if entry is not None and entry.result is None:
                    entry.error = f"batch {job.id}: {json.dumps(row.get('error'))[:300]}"
        for cid in cids:
            entry = wave[cid]
            if entry.result is None and entry.error is None:
                entry.error = f"batch {job.id} ended {job.status} without a response for {cid}"
