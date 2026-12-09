"""Collect the SFT teacher episodes named by a `sample_manifest.json`.

    # dry run / stragglers: ordinary live calls
    python -u collect_sft.py --manifest results/sft_v1/sample_manifest.json \
        --profiles <profiles.parquet> --out results/sft_v1 \
        --transport live --workers 4 --search-url http://127.0.0.1:8130

    # full run: the same episodes, one Batch API job per wave (-50%)
    python -u collect_sft.py --manifest ... --transport batch --workers 32 \
        --wave-size 24 --wave-max-wait 45

A DRIVER, NOT A SECOND ENVIRONMENT. `sp_consult.run_episode` is called
unchanged: this file only builds each case's Config from its manifest flags,
runs N episodes on threads, appends the records where `score_records`,
`export_sft` and the viewers already look for them, and resumes on the existing
done-key. Every rule about what an episode IS lives in sp_consult.py.

WHY WAVES. An episode is sequential — turn k+1's prompt contains turn k's
observation — so a single episode cannot be batched. A FLEET of episodes can:
at any moment every in-flight episode is parked waiting for one completion, and
those completions are independent. The gateway collects them, ships one OpenAI
Batch job PER MODEL per wave (`custom_id` maps each reply home), and wakes each
thread with its own answer. The proven batch-rollout pattern from the 08-13
judging migration, one turn per round instead of one record per row.

ONE MODEL PER JOB. The Batch API rejects any job whose lines do not all name the
same model — `mismatched_model`, and the whole job fails validation with no
output file AND no error file keyed by `custom_id`, so every request in it looks
simply unanswered. A wave is doctor (gpt-5-mini) + patient (gpt-4.1-mini) turns
mixed together, so `_chunks` groups by `body["model"]` and a mixed wave submits
two jobs. They are created back to back and polled afterwards, so the wave costs
the SLOWER job's latency, not the sum.

A wave flushes on whichever comes first:
  * `--wave-size` requests are pending (a full load);
  * `--wave-max-wait` seconds pass (stragglers never wedge a wave); or
  * every live worker is parked — the BARRIER. A worker blocks inside
    `complete()` for its whole call, so "pending == live workers" is exactly
    "nobody can add anything to this wave", and waiting longer only adds
    latency. It is what makes the round-per-turn rhythm hold.

Timeouts and retries: a batch line that comes back errored (or vanishes from
the results) is re-enqueued into the NEXT wave, twice. After that the waiting
call raises, the episode's exception reaches the worker, and the case is logged
as an error and skipped — one bad case never takes the run down. Config
`max_attempts` is forced to 1 under the batch transport because retry is the
gateway's job there; re-entering the agent's own backoff loop would enqueue the
same request a third time with a sleep in front of it.

PROMPT CACHING is automatic and free here: every prompt this env renders puts
the static rules + menus first and the volatile state last, so the shared prefix
is byte-identical across a wave and OpenAI caches it from turn 2 on. Nothing to
configure — but reorder a prompt module and the discount disappears silently.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sp_consult import (  # noqa: E402
    Config, LLMAgent, build_swap_pool, done_key, load_profiles, run_episode,
    summarize,
)

LOG = logging.getLogger("collect_sft")

# OpenAI's own per-batch ceilings are 50,000 requests / 200MB. A wave is far
# smaller than either, but a wave of vision turns is not small in BYTES (a
# base64 chest CT runs ~1MB and a turn may carry six), so the chunker splits on
# size as well as count rather than discovering the limit as a 400 mid-run.
BATCH_MAX_REQUESTS = 40_000
BATCH_MAX_BYTES = 150 * 1024 * 1024


# --------------------------------------------------------------------------- #
# the wave-batching gateway
# --------------------------------------------------------------------------- #

@dataclass
class _Pending:
    kwargs: dict
    done: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None
    attempts: int = 0


class BatchGateway:
    """Threads enqueue chat completions; waves of them ride the Batch API.

    One gateway serves the whole run — it neither knows nor cares which batch a
    request belongs to, so cases with different flags still share a wave, which
    is what keeps waves full at the tail of a batch.
    """

    def __init__(self, client, *, wave_size: int = 24,
                 wave_max_wait: float = 45.0, poll_seconds: float = 20.0,
                 max_retries: int = 2, request_timeout: float = 90_000.0,
                 completion_window: str = "24h"):
        self.client = client
        self.wave_size = wave_size
        self.wave_max_wait = wave_max_wait
        self.poll_seconds = poll_seconds
        self.max_retries = max_retries
        self.request_timeout = request_timeout
        self.completion_window = completion_window
        self._cond = threading.Condition()
        self._pending: list[_Pending] = []
        self._live = 0                 # workers currently running an episode
        self._closed = False
        self._wave = 0
        self.stats = {"waves": 0, "requests": 0, "retries": 0, "failed": 0,
                      "jobs": 0}
        self._thread = threading.Thread(target=self._loop, name="wave-flusher",
                                        daemon=True)
        self._thread.start()

    # ---- worker bookkeeping (the barrier's denominator) -------------------
    def worker_started(self) -> None:
        with self._cond:
            self._live += 1

    def worker_finished(self) -> None:
        with self._cond:
            self._live -= 1
            self._cond.notify_all()    # one fewer worker may complete a barrier

    def transport(self) -> Callable[[dict], Any]:
        return self.submit

    # ---- the call an LLMAgent makes --------------------------------------
    def submit(self, kwargs: dict) -> Any:
        item = _Pending(kwargs=kwargs)
        with self._cond:
            if self._closed:
                raise RuntimeError("BatchGateway is closed")
            self._pending.append(item)
            self._cond.notify_all()
        if not item.done.wait(self.request_timeout):
            raise TimeoutError(
                f"batch request unanswered after {self.request_timeout}s")
        if item.error is not None:
            raise item.error
        return item.result

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()
        self._thread.join(timeout=self.request_timeout)

    # ---- the flusher ------------------------------------------------------
    def _ready(self, oldest: float | None) -> bool:
        n = len(self._pending)
        if not n:
            return False
        if n >= self.wave_size:
            return True
        if self._live and n >= self._live:      # barrier: everyone is parked
            return True
        return (oldest is not None
                and (time.monotonic() - oldest) >= self.wave_max_wait)

    def _loop(self) -> None:
        oldest: float | None = None
        while True:
            with self._cond:
                while not self._ready(oldest):
                    if self._closed and not self._pending:
                        return
                    if self._pending and oldest is None:
                        oldest = time.monotonic()
                    self._cond.wait(0.5)
                wave, self._pending = self._pending, []
                oldest = None
                self._wave += 1
                wave_no = self._wave
            try:
                self._run_wave(wave_no, wave)
            except Exception as e:                               # noqa: BLE001
                # a submit/poll failure is the WAVE's failure, not one call's:
                # every request in it is retried (or failed) together, so a
                # transient provider error never silently drops an episode
                LOG.exception("wave %d failed", wave_no)
                self._settle(wave, {}, str(e)[:300])

    def _chunks(self, wave_no: int, wave: list[_Pending]
                ) -> list[list[tuple[str, _Pending]]]:
        """One chunk = one Batch job: grouped by MODEL, then split on the
        provider's ceilings.

        The model grouping is a correctness requirement, not an optimisation —
        a job mixing gpt-5-mini and gpt-4.1-mini lines is rejected wholesale
        (`mismatched_model`). The count/byte split inside a group is the
        pre-existing ceiling guard and applies per group, which is the safe
        direction: groups only ever make jobs smaller.

        `custom_id` stays keyed on the request's index in the WHOLE wave, so ids
        remain unique across the wave's jobs and `_settle` maps every reply home
        no matter which job carried it.
        """
        groups: dict[str, list[list[tuple[str, _Pending]]]] = {}
        sizes: dict[str, int] = {}
        for i, item in enumerate(wave):
            model = str(item.kwargs.get("model"))
            line = len(json.dumps(item.kwargs, ensure_ascii=False))
            chunks = groups.setdefault(model, [[]])
            size = sizes.setdefault(model, 0)
            if chunks[-1] and (len(chunks[-1]) >= BATCH_MAX_REQUESTS
                               or size + line > BATCH_MAX_BYTES):
                chunks.append([])
                size = 0
            chunks[-1].append((f"w{wave_no}-{i}", item))
            sizes[model] = size + line
        return [c for chunks in groups.values() for c in chunks if c]

    def _run_wave(self, wave_no: int, wave: list[_Pending]) -> None:
        import io
        LOG.info("wave %d: %d request(s)", wave_no, len(wave))
        self.stats["waves"] += 1
        self.stats["requests"] += len(wave)
        replies: dict[str, dict] = {}
        index: dict[str, _Pending] = {}
        jobs: list[str] = []
        # CREATE EVERY JOB FIRST, POLL AFTERWARDS. A mixed wave is two jobs
        # (one per model) that the provider runs concurrently; awaiting the
        # first before creating the second would make the wave cost the SUM of
        # its jobs' latencies instead of the max, and wave latency times turns
        # per episode IS the run's wall clock.
        for chunk in self._chunks(wave_no, wave):
            lines = []
            for cid, item in chunk:
                index[cid] = item
                lines.append(json.dumps(
                    {"custom_id": cid, "method": "POST",
                     "url": "/v1/chat/completions", "body": item.kwargs},
                    ensure_ascii=False))
            buf = io.BytesIO(("\n".join(lines) + "\n").encode())
            # files.create needs a name; jobs of one wave must not share one
            buf.name = f"sft_wave_{wave_no}_{len(jobs)}.jsonl"
            fh = self.client.files.create(file=buf, purpose="batch")
            job = self.client.batches.create(
                input_file_id=fh.id, endpoint="/v1/chat/completions",
                completion_window=self.completion_window)
            self.stats["jobs"] += 1
            jobs.append(job.id)
            LOG.info("wave %d: job %s model=%s (%d)", wave_no, job.id,
                     chunk[0][1].kwargs.get("model"), len(chunk))
        for job_id in jobs:
            replies.update(self._await(job_id))
        self._settle(wave, replies, None, index)

    def _await(self, job_id: str) -> dict[str, dict]:
        while True:
            job = self.client.batches.retrieve(job_id)
            if job.status in ("completed", "failed", "expired", "cancelled"):
                break
            time.sleep(self.poll_seconds)
        out: dict[str, dict] = {}
        for fid in (job.output_file_id, job.error_file_id):
            if not fid:
                continue
            for line in self.client.files.content(fid).text.splitlines():
                if line.strip():
                    row = json.loads(line)
                    out[row["custom_id"]] = row
        return out

    def _settle(self, wave: list[_Pending], replies: dict[str, dict],
                wave_error: str | None,
                index: dict[str, _Pending] | None = None) -> None:
        """Hand every request in the wave its reply, a retry, or its failure."""
        from openai.types.chat import ChatCompletion
        by_item = {id(v): k for k, v in (index or {}).items()}
        requeue: list[_Pending] = []
        for item in wave:
            cid = by_item.get(id(item))
            row = replies.get(cid) if cid else None
            body = ((row or {}).get("response") or {}).get("body")
            err: str
            if row is not None and not row.get("error") and body:
                try:
                    item.result = ChatCompletion.model_validate(body)
                    item.done.set()
                    continue
                except Exception as e:                           # noqa: BLE001
                    err = f"unparseable batch body: {str(e)[:200]}"
            elif wave_error is not None:
                err = f"wave failed: {wave_error}"
            elif row is None:
                err = "no reply for this custom_id"
            else:
                err = json.dumps(row.get("error"))[:200]
            if item.attempts < self.max_retries:
                item.attempts += 1
                self.stats["retries"] += 1
                requeue.append(item)
            else:
                self.stats["failed"] += 1
                item.error = RuntimeError(
                    f"batch request failed after {item.attempts + 1} "
                    f"attempt(s): {err}")
                item.done.set()
        if requeue:
            with self._cond:
                self._pending = requeue + self._pending
                self._cond.notify_all()


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

def build_config(flags: dict, args, out: Path) -> Config:
    """One case's Config, from its manifest flags alone.

    Kept a pure function of (flags, CLI) so the manifest is the single record of
    what a batch ran under: nothing here reads a default that the manifest did
    not already state.
    """
    return Config(
        profiles=args.profiles, out=out,
        doctor_model=args.doctor_model, patient_model=args.patient_model,
        doctor_base_url=args.doctor_base_url or None,
        patient_base_url=args.patient_base_url or None,
        service_tier=args.service_tier or None,
        doctor_temperature=args.doctor_temperature,
        images_dir=args.images_dir,
        min_asks=int(flags["min_asks"]),
        max_asks=int(flags["max_asks"]),
        max_workup_turns=int(flags["max_workup_turns"]),
        min_workup_actions=int(flags["min_workup_actions"]),
        search_url=(args.search_url or None) if flags.get("search") else None,
        prompt_version=int(flags["prompt_version"]),
        prompt_contract=int(flags["prompt_contract"]),
        menu_version=int(flags["menu_version"]),
        allow_defer=bool(flags["allow_defer"]),
        # absent => True (the early stop is on): only B5/B6 withdraw it, and a
        # manifest written before the flag existed planned no such thing
        allow_history_final=bool(flags.get("allow_history_final", True)),
        rl_mode=bool(flags["rl_mode"]),
        validation_retries=int(flags["validation_retries"]),
        rollouts=int(flags.get("rollouts", 1)),
        corrupt_rate=float(flags.get("corrupt_rate", 0.0)),
        corrupt_seed=str(flags.get("corrupt_seed", "0")),
        corrupt_channel_weights=str(flags.get("corrupt_channel_weights",
                                              "image=1.0")),
        gate_bank_dir=(Path(flags["gate_bank_dir"])
                       if flags.get("gate_bank_dir") else None),
        # B6's kind plan, per case (absent => the unconstrained draw)
        corrupt_axis=flags.get("corrupt_axis") or None,
        # post_baseline grid (2026-08-17): absent => baseline-only, which is
        # what every manifest written before the knob planned
        post_baseline=bool(flags.get("post_baseline", False)),
        # identity-anchor contract line (2026-08-18): absent => off
        identity_anchor=bool(flags.get("identity_anchor", False)),
        # panel-clean overlay: records on BOUND composites serve their own
        # panel crop (frozen offline artifact; absent => whole figures, the
        # shape every earlier manifest planned)
        **({"panel_assets": Path(flags["panel_assets"]),
            "panel_assets_dir": Path(flags["panel_assets_dir"])}
           if flags.get("panel_assets") else {}),
        workers=args.workers,
        # the gateway owns retry under --transport batch; the agent's own
        # backoff loop would re-enqueue the same request behind a sleep
        max_attempts=1 if args.transport == "batch" else 6,
    )


def search_health(url: str | None) -> dict:
    """Ping /health and RECORD what answered. Which corpora served a run is not
    reconstructible afterwards — a fallback server over the same corpora looks
    identical in the trajectories — so it is written into the run manifest."""
    if not url:
        return {"url": None, "reachable": False, "sources": []}
    import urllib.request
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=30) as r:
            body = json.loads(r.read().decode())
        sources = body.get("sources") or body.get("source_set") or []
        if isinstance(sources, dict):
            sources = sorted(sources)
        return {"url": url, "reachable": True, "sources": sources,
                "health": body}
    except Exception as e:                                       # noqa: BLE001
        return {"url": url, "reachable": False, "sources": [],
                "error": str(e)[:300]}


def run(args) -> dict:
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    if args.batches:
        wanted = set(args.batches.split(","))
        cases = [c for c in cases if c["batch"] in wanted]
    profile_rows = load_profiles(args.profiles)
    rows = {r["pmcid"]: r for r in profile_rows}
    missing = [c["pmcid"] for c in cases if c["pmcid"] not in rows]
    if missing:
        raise SystemExit(f"{len(missing)} manifest case(s) absent from "
                         f"--profiles, e.g. {missing[:5]}")

    health = search_health(args.search_url)
    if args.search_url and not health["reachable"] and not args.allow_no_search:
        raise SystemExit(f"search server {args.search_url} did not answer "
                         f"/health ({health.get('error')}); pass "
                         f"--allow-no-search to collect without it")

    # resume: what is already on disk, per batch
    done: dict[str, set[str]] = {}
    for batch in sorted({c["batch"] for c in cases}):
        traj = args.out / batch / "trajectories.jsonl"
        done[batch] = ({done_key(json.loads(l))
                        for l in traj.open(encoding="utf-8") if l.strip()}
                       if traj.exists() else set())
    work = [c for c in cases
            if f'{c["pmcid"]}#0' not in done[c["batch"]]]
    if args.limit:
        by_batch: dict[str, int] = {}
        capped = []
        for c in work:
            n = by_batch.get(c["batch"], 0)
            if n < args.limit:
                by_batch[c["batch"]] = n + 1
                capped.append(c)
        work = capped
    LOG.info("%d episode(s) to run (%d already on disk)", len(work),
             sum(len(v) for v in done.values()))

    client = None
    gateway = None
    if args.transport == "batch":
        from openai import OpenAI
        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"),
                        timeout=600.0, max_retries=3)
        gateway = BatchGateway(client, wave_size=args.wave_size,
                               wave_max_wait=args.wave_max_wait,
                               poll_seconds=args.poll_seconds,
                               max_retries=args.max_wave_retries)

    io_lock = threading.Lock()
    results = {"done": 0, "errors": 0, "by_batch": {}}
    started = datetime.now(timezone.utc)

    def append(path: Path, obj: dict) -> None:
        with io_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    # One (Config, doctor, patient) per distinct flag set, not per episode: an
    # LLMAgent owns an HTTP client, and building two per case would leave a few
    # thousand connection pools open over a full run. Keyed on the flags
    # themselves rather than on the batch, so B6's corruption flags never
    # share an agent whose cfg says something else — sp_consult.main
    # shares one pair across all its threads for the same reason.
    agents: dict[str, tuple[Config, LLMAgent, LLMAgent]] = {}
    agents_lock = threading.Lock()
    swap_pools: dict[str, list] = {}

    def agents_for(case: dict) -> tuple[Config, LLMAgent, LLMAgent]:
        batch = case["batch"]
        key = f'{batch}::{json.dumps(case["flags"], sort_keys=True)}'
        with agents_lock:
            got = agents.get(key)
            if got is None:
                cfg = build_config(case["flags"], args, args.out / batch)
                cfg.state.mkdir(parents=True, exist_ok=True)
                usage_path = cfg.state / "usage.jsonl"

                def log_usage(u: dict, _p=usage_path, _b=batch) -> None:
                    u["batch"] = _b
                    append(_p, u)

                transport = gateway.transport() if gateway else None
                got = agents[key] = (
                    cfg,
                    LLMAgent(cfg, "doctor", cfg.doctor_model,
                             cfg.doctor_base_url, cfg.doctor_temperature,
                             log_usage, transport=transport),
                    LLMAgent(cfg, "patient", cfg.patient_model,
                             cfg.patient_base_url, 0.4, log_usage,
                             json_mode=True, transport=transport))
            return got

    def swap_pool_for(cfg: Config) -> list:
        if cfg.corrupt_rate <= 0:
            return []
        key = str(cfg.images_dir)
        with agents_lock:
            pool = swap_pools.get(key)
            if pool is None:
                pool = swap_pools[key] = build_swap_pool(profile_rows, cfg)
            return pool

    def one(case: dict) -> None:
        batch = case["batch"]
        out = args.out / batch
        if gateway:
            gateway.worker_started()
        try:
            cfg, doctor, patient = agents_for(case)
            rec = run_episode(cfg, rows[case["pmcid"]], doctor, patient,
                              swap_pool_for(cfg))
        except Exception as e:                                   # noqa: BLE001
            LOG.exception("%s (%s) failed", case["pmcid"], batch)
            append(out / "errors.jsonl",
                   {"pmcid": case["pmcid"], "batch": batch,
                    "error": str(e)[:1000],
                    "ts": datetime.now(timezone.utc).isoformat()})
            with io_lock:
                results["errors"] += 1
            return
        finally:
            if gateway:
                gateway.worker_finished()
        rec["meta"]["rollout_idx"] = 0
        rec["meta"]["sft_batch"] = batch
        rec["meta"]["sft_bucket"] = case["bucket"]
        rec["meta"]["sft_tier"] = case["tier"]
        append(out / "trajectories.jsonl", rec)
        with io_lock:
            results["done"] += 1
            results["by_batch"][batch] = results["by_batch"].get(batch, 0) + 1
        LOG.info("%s/%s -> %s: %s", batch, case["pmcid"],
                 rec["metrics"]["outcome"],
                 rec["metrics"]["final_answer"][:60])

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(one, work))
    finally:
        if gateway:
            gateway.close()

    run_manifest = {
        "schema": "sft_collect_run/v1",
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "transport": args.transport, "workers": args.workers,
        "wave": ({"size": args.wave_size, "max_wait_s": args.wave_max_wait,
                  **(gateway.stats if gateway else {})}
                 if args.transport == "batch" else None),
        "search": health,
        "sample_manifest": str(args.manifest),
        "sample_manifest_commit": manifest.get("commit"),
        "models": {"doctor": args.doctor_model, "patient": args.patient_model},
        "episodes": results,
        "batches": {},
    }
    for batch in sorted({c["batch"] for c in cases}):
        traj = args.out / batch / "trajectories.jsonl"
        # every DISTINCT flag set the batch ran under, not the first one: B6
        # runs two (image and text corruption) and recording one of them would
        # misreport half the batch
        seen_flags: list[dict] = []
        for c in cases:
            if c["batch"] == batch and c["flags"] not in seen_flags:
                seen_flags.append(c["flags"])
        run_manifest["batches"][batch] = {
            "flags": seen_flags[0] if len(seen_flags) == 1 else seen_flags,
            "planned": sum(1 for c in cases if c["batch"] == batch),
            "summary": summarize(traj),
            "cost_usd": _cost(args.out / batch / "state" / "usage.jsonl"),
        }
    run_manifest["cost_usd"] = round(
        sum(b["cost_usd"] for b in run_manifest["batches"].values()), 4)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run_manifest.json").write_text(
        json.dumps(run_manifest, indent=2), encoding="utf-8")
    return run_manifest


def _cost(usage_path: Path) -> float:
    if not usage_path.exists():
        return 0.0
    total = 0.0
    for line in usage_path.open(encoding="utf-8"):
        if line.strip():
            total += float(json.loads(line).get("cost_usd") or 0.0)
    return round(total, 4)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifest", type=Path, required=True,
                    help="sample_manifest.json from sft_sampler.py")
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--transport", choices=("live", "batch"), default="live",
                    help="live: ordinary API calls (dry run, stragglers). "
                         "batch: one OpenAI Batch job per wave (-50%%)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--batches", default=None,
                    help="comma list, e.g. B1,B6 (default: every batch)")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap episodes PER BATCH (smoke runs)")
    ap.add_argument("--doctor-model", default="gpt-5-mini")
    ap.add_argument("--patient-model", default="gpt-4.1-mini")
    ap.add_argument("--doctor-base-url", default=None)
    ap.add_argument("--patient-base-url", default=None)
    ap.add_argument("--service-tier", default=None)
    ap.add_argument("--doctor-temperature", type=float, default=0.7)
    ap.add_argument("--images-dir", type=Path,
                    default=Path(r"D:\TrustMed-RL\Dataset\RareArena_images"))
    ap.add_argument("--search-url", default=None)
    ap.add_argument("--allow-no-search", action="store_true",
                    help="collect even though /health did not answer")
    ap.add_argument("--wave-size", type=int, default=24)
    ap.add_argument("--wave-max-wait", type=float, default=45.0)
    ap.add_argument("--poll-seconds", type=float, default=20.0)
    ap.add_argument("--max-wave-retries", type=int, default=2)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    m = run(a)
    print(json.dumps({"episodes": m["episodes"], "cost_usd": m["cost_usd"],
                      "wave": m["wave"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
