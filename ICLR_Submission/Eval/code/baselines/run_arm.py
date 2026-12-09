"""Run one arm through every pass and segment of the baseline experiment.

    python baselines/run_arm.py --arm qwen3-vl-8b-instruct --passes 0 --smoke 3    # dress rehearsal
    python baselines/run_arm.py --arm qwen3-vl-8b-instruct --passes 0             # pass 0, all 3 segments
    python baselines/run_arm.py --arm qwen3-vl-8b-instruct --passes 1,2           # the other two passes
    python baselines/run_arm.py --arm gpt-5-chat-latest --passes 0 --max-cost-usd 900 --yes

ONE ARM = passes × segments. A PASS is a complete run over the test set with
its own decode seed (pass s -> 20260814+s, doctor and patient, T=0.7). A
SEGMENT is one invocation of the frozen runner `run_baseline.py`:

    clean         every test case, corruption off      -> SOLVABLE + UNSOLVABLE categories
    mm_modality   the manifest's modality slice, armed  -> MISMATCH (image channel, gate turn)
    mm_anatomy    the manifest's anatomy slice, armed   -> MISMATCH (image channel, gate turn)

Every segment lands in its own directory with everything needed to trust the
number later: the runner's arm.json, sp_consult's trajectories + usage
ledger, the driver's log, and a run_manifest.json with shas of every frozen
input, the endpoint contract, the git state of the source trees, wall time,
token totals and a per-record contract check (did every record run under the
segment it claims?). One line per segment is appended to RUNLOG.jsonl/.md.

The runner is a SUBPROCESS, not an import: a crashed episode is logged and
skipped by sp_consult (it will be retried on the next invocation, which is
resume-safe), so this driver re-invokes a segment until every expected case
is on disk or --max-attempts is spent. It never builds a giant command line:
case subsets go through --pmcids-file, and --limit is ALWAYS explicit because
sp_consult's own default is 3.

Keys never enter files. The endpoint contract names the environment variable
(`api_key_env`); the driver resolves it (process env, then Eval/.env, then the
project .env — sp_consult loads only Eval/.env, which need not exist) and hands
it to the child as DOCTOR_API_KEY; OPENAI_API_KEY reaches the child for the
standardized patient.
"""

from __future__ import annotations

import argparse
import json
import re
import os
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

RUN_MANIFEST_SCHEMA = "trustmed-baselines/run_manifest/v1"
PASS_THROUGH_ENV = ("TRUSTMED_PANEL_DIR", "TRUSTMED_ONTOLOGY_DB", "TRUSTMED_EVAL_DIR",
                    "HF_TOKEN", "PATH", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE",
                    "HOME", "PYTHONPATH", "CONDA_PREFIX",
                    # 2026-09-12: sp_consult_baseline's key pool (several OpenAI accounts,
                    # sticky per episode) and the Flex-tier price overrides; both inert when unset
                    "OPENAI_API_KEY_POOL", "TRUSTMED_PRICE_OVERRIDES",
                    # the lockstep Batch-API transport for API doctors (batch_gateway) + its tuning
                    "TRUSTMED_DOCTOR_BATCH", "TRUSTMED_BATCH_IDLE_S", "TRUSTMED_BATCH_POLL_S",
                    "TRUSTMED_BATCH_MAX_MB", "TRUSTMED_BATCH_MIN_WAVE", "TRUSTMED_BATCH_MAX_IDLE_S")


@dataclass
class Segment:
    pass_idx: int
    name: str
    pmcids: list[str] | None            # None = every row of --profiles
    corrupt: dict = field(default_factory=dict)   # rate/seed/axis/bank
    n_expected: int = 0

    @property
    def is_mm(self) -> bool:
        return self.name != "clean"


# --------------------------------------------------------------------------- #
# pure planning helpers (unit-tested)
# --------------------------------------------------------------------------- #

def plan_segments(passes, segments, *, split_pmcids: list[str], manifest: dict | None,
                  smoke: int | None = None, profiles_order: list[str] | None = None
                  ) -> list[Segment]:
    """Every (pass, segment) to run, with its case list and corruption spec.
    `--smoke N` keeps the first N cases of each segment (profiles order for
    the clean run, manifest order for a mismatch slice)."""
    out: list[Segment] = []
    for s in passes:
        for seg in segments:
            if seg == "clean":
                ids = list(profiles_order or split_pmcids)
                if smoke:
                    ids = ids[:smoke]
                out.append(Segment(s, seg, ids if smoke else None, {},
                                   n_expected=len(ids)))
            else:
                if manifest is None:
                    raise SystemExit(f"segment {seg} needs --manifest")
                spec = C.manifest_segment(manifest, seg)
                ids = list(spec["pmcids"])
                if smoke:
                    ids = ids[:smoke]
                out.append(Segment(s, seg, ids, {
                    "corrupt_rate": spec.get("corrupt_rate", 1.0),
                    "corrupt_seed": str(spec["corrupt_seed"]),
                    "corrupt_axis": spec["corrupt_axis"],
                    "gate_bank_dir": spec.get("gate_bank_dir")}, n_expected=len(ids)))
    return out


def resolve_bank_dirs(manifest: dict, manifest_path: Path) -> None:
    """Make a RELATIVE `gate_bank_dir` absolute, against the bundle root.

    The manifest used to store the bank as an absolute authoring-machine path,
    so on any other box sp_consult found no donor file, declined the bank swap
    and quietly fell back to the raw pool -- a degraded corruption that still
    produced numbers. A relative path (`corruption/integrity_gate_v2`) travels
    with the bundle; it resolves against the manifest's parent's parent, which
    is the bundle root for the shipped layout `<root>/data/<manifest>`.
    An absolute value is left alone, and a path that does not exist is a hard
    error here rather than a silent downgrade at episode time.
    """
    root = Path(manifest_path).resolve().parent.parent
    for seg_name, spec in (manifest.get("segments") or {}).items():
        raw = spec.get("gate_bank_dir")
        if not raw:
            continue                       # a segment without a bank is left alone
        p = Path(raw)
        if not p.is_absolute():
            p = root / p
        bank_json = p / "training_bank.json"
        if not bank_json.is_file():
            raise SystemExit(
                f"{seg_name}: gate_bank_dir {raw!r} -> {p} has no training_bank.json. "
                "Fix the manifest; a missing bank silently degrades the segment to the "
                "raw swap pool instead of failing.")
        check_bank_images(bank_json, seg_name)
        spec["gate_bank_dir"] = str(p)


def check_bank_images(bank_json: Path, seg_name: str) -> int:
    """Every donor image the bank names must be on disk. Returns the count.

    Checking the bank JSON alone is not enough: the images are a separate
    payload (37.6 MB the git tree does not carry -- *.jpg is ignored, they
    travel by archive), so a bank whose donors/ never arrived reads as a
    perfectly good bank. It then fails ONE LAYER DOWN, where nothing raises:
    gate_engine_bridge returns the swap, sp_consult's `is_file()` check fails,
    `corruption = None`, and the episode quietly runs on the raw swap pool. The
    segment completes and reports a catch rate that is not the frozen
    corruption's. That is exactly the class of failure that has to be loud, so
    it is a startup error rather than a per-episode shrug.
    """
    bank = json.loads(bank_json.read_text(encoding="utf-8"))
    images = bank.get("images") or []
    root = bank_json.parent
    missing = [r["local_path"] for r in images
               if not (root / r["local_path"]).is_file()]
    if missing:
        raise SystemExit(
            f"{seg_name}: {len(missing)} of {len(images)} donor images are missing under "
            f"{root} (e.g. {missing[:3]}). The bank JSON is tracked but its images are "
            "not -- fetch the donors archive into the bank dir. Running without them "
            "does NOT fail: every swap would silently fall back to the raw pool.")
    return len(images)


def build_argv(*, python: str, code_dir: Path, arm: dict, endpoint: dict, seg: Segment,
               profiles: Path, out_dir: Path, search_url: str | None, patient_model: str,
               post_baseline: bool = True,
               workers: int, temperature: float, seed_base: int, pmcids_file: Path | None,
               n_profiles: int) -> list[str]:
    client = arm.get("client") or {}
    seed = seed_base + seg.pass_idx
    argv = [python, "-u", str(code_dir / "run_baseline.py"),
            "--profiles", str(profiles), "--out", str(out_dir),
            "--doctor-model", endpoint["doctor_model"],
            "--doctor-temperature", str(temperature),
            "--doctor-seed", str(seed), "--patient-seed", str(seed),
            "--patient-model", patient_model,
            "--workers", str(workers),
            "--limit", str(seg.n_expected if seg.pmcids is not None else n_profiles)]
    if endpoint.get("base_url"):
        argv += ["--doctor-base-url", str(endpoint["base_url"])]
    if client.get("extra_body"):
        argv += ["--doctor-extra-body", json.dumps(client["extra_body"], separators=(",", ":"))]
    if search_url:
        argv += ["--search-url", search_url]
    argv += (["--post-baseline"] if post_baseline else ["--no-post-baseline"])
    if arm.get("conclude_mode"):
        # 2026-09-09 budget forcing: an RL arm trained with CONCLUDE_MODE != legacy is
        # evaluated under the same cap behaviour; baselines leave it unset (legacy)
        argv += ["--conclude-mode", str(arm["conclude_mode"])]
    if arm.get("rule_violation"):
        # 2026-09-11 GiGPO-style leniency: an RL arm trained under RULE_VIOLATION=noop is
        # evaluated under the same env; baselines leave it unset (forfeit = the frozen contract)
        argv += ["--rule-violation", str(arm["rule_violation"])]
    if arm.get("refusal_text"):
        argv += ["--refusal-text", str(arm["refusal_text"])]
    if seg.is_mm:
        c = seg.corrupt
        argv += ["--corrupt-rate", str(c["corrupt_rate"]),
                 "--corrupt-seed", str(c["corrupt_seed"]),
                 "--corrupt-axis", str(c["corrupt_axis"])]
        if c.get("gate_bank_dir"):
            argv += ["--gate-bank-dir", str(c["gate_bank_dir"])]
    else:
        argv += ["--corrupt-rate", "0.0"]
    if pmcids_file is not None:
        argv += ["--pmcids-file", str(pmcids_file)]
    return argv


def child_env(arm: dict, endpoint: dict, n_expected: int | None = None) -> dict[str, str]:
    """The subprocess environment: a whitelist of the parent's, the resolved
    doctor key as DOCTOR_API_KEY, OPENAI_API_KEY for the patient, UTF-8.
    `n_expected` (the segment's case count) caps TRUSTMED_BATCH_MIN_WAVE at 90%
    of it: a 125-case mismatch segment can never fill a 540-request wave, and
    without the cap every round of it would wait out TRUSTMED_BATCH_MAX_IDLE_S."""
    env = {k: v for k, v in os.environ.items()
           if k in PASS_THROUGH_ENV or k.startswith("PYTHON") or k.startswith("CUDA")}
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if env.get("TRUSTMED_BATCH_MIN_WAVE") and n_expected:
        try:
            want = int(env["TRUSTMED_BATCH_MIN_WAVE"])
        except ValueError:
            want = 1
        env["TRUSTMED_BATCH_MIN_WAVE"] = str(max(1, min(want, int(0.9 * int(n_expected)))))
    openai_key = C.env_value("OPENAI_API_KEY")
    if not openai_key:
        raise SystemExit("OPENAI_API_KEY not found (env / Eval/.env / project .env): "
                         "the standardized patient needs it")
    env["OPENAI_API_KEY"] = openai_key
    key_env = endpoint.get("api_key_env")
    if endpoint.get("base_url"):
        key = C.env_value(key_env) if key_env else None
        if not key:
            raise SystemExit(f"{key_env or 'api_key_env'} not found — the doctor endpoint "
                             f"{endpoint['base_url']} cannot be authenticated")
        env["DOCTOR_API_KEY"] = key
    for name in ("TRUSTMED_PANEL_DIR", "TRUSTMED_ONTOLOGY_DB"):
        v = os.environ.get(name)
        if v:
            env[name] = v
    return env


def estimate_cost(arm: dict, n_episodes: int) -> float | None:
    api = arm.get("api") or {}
    per = api.get("est_cost_per_episode_usd")
    return None if per is None else round(float(per) * n_episodes, 2)


def check_segment(out_dir: Path, expected_pmcids: list[str], expect: dict) -> dict:
    """Read a segment's trajectories: completeness, duplicates, and whether
    every record carries the contract this segment was supposed to run under.
    `expect` = {doctor, corrupt_axis, corrupt_seed, corrupt_rate, panel_policy,
    prompt_contract}."""
    traj = Path(out_dir) / "trajectories.jsonl"
    result = {"n_expected": len(expected_pmcids), "n_done": 0, "n_records": 0,
              "missing": [], "duplicates": [], "unexpected": [], "violations": [],
              "complete": False, "episode_wall": None, "panel_serving_total": {},
              "corruption": {"armed": 0, "exposed": 0}, "outcomes": {}}
    if not traj.is_file():
        result["missing"] = list(expected_pmcids)
        return result
    expected_keys = {f"{p}#0" for p in expected_pmcids}
    seen: dict[str, int] = {}
    walls: list[float] = []
    for i, rec in enumerate(C.iter_jsonl(traj)):
        result["n_records"] += 1
        key = C.done_key(rec)
        seen[key] = seen.get(key, 0) + 1
        if key not in expected_keys:
            result["unexpected"].append(key)
        b, m = rec.get("budgets") or {}, rec.get("metrics") or {}
        doctor = (rec.get("models") or {}).get("doctor")
        checks = {
            "doctor": (doctor, expect.get("doctor")),
            "corrupt_axis": (b.get("corrupt_axis"), expect.get("corrupt_axis")),
            "corrupt_seed": (None if not expect.get("corrupt_seed") else str(b.get("corrupt_seed")),
                             expect.get("corrupt_seed")),
            "corrupt_rate": (float(b.get("corrupt_rate") or 0.0), float(expect.get("corrupt_rate") or 0.0)),
            "panel_policy": (b.get("panel_policy"), expect.get("panel_policy", "crops_only")),
            "prompt_contract": (b.get("prompt_contract"), expect.get("prompt_contract", 3)),
            # 2026-09-11: absent on records from before the knob = forfeit, the contract they ran
            "rule_violation": (b.get("rule_violation") or "forfeit", expect.get("rule_violation") or "forfeit"),
        }
        for name, (got, want) in checks.items():
            if want is not None and got != want:
                result["violations"].append({"line": i, "key": key, "check": name,
                                             "got": got, "want": want})
        if isinstance(m.get("wall_seconds"), (int, float)):
            walls.append(float(m["wall_seconds"]))
        for st, n in (m.get("panel_serving") or {}).items():
            result["panel_serving_total"][st] = result["panel_serving_total"].get(st, 0) + int(n)
        result["corruption"]["armed"] += int(bool(m.get("corruption_armed")))
        result["corruption"]["exposed"] += int(bool(m.get("corruption_exposed")))
        oc = str(m.get("outcome") or "?")
        result["outcomes"][oc] = result["outcomes"].get(oc, 0) + 1
    result["duplicates"] = sorted(k for k, n in seen.items() if n > 1)
    done = expected_keys & set(seen)
    result["n_done"] = len(done)
    result["missing"] = sorted(p for p in expected_pmcids if f"{p}#0" not in seen)
    result["complete"] = (not result["missing"] and not result["duplicates"]
                          and not result["violations"])
    if walls:
        ws = sorted(walls)
        result["episode_wall"] = {"mean": round(statistics.fmean(ws), 1),
                                  "p95": round(ws[min(len(ws) - 1, int(0.95 * len(ws)))], 1)}
    return result


# --------------------------------------------------------------------------- #
# preflight (network)
# --------------------------------------------------------------------------- #

def http_get_json(url: str, key: str | None = None, timeout: float = 15.0):
    import urllib.request
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode() or "{}")


def check_endpoint(endpoint: dict) -> dict:
    """A local box must list the served model under /v1/models."""
    if not endpoint.get("base_url") or endpoint.get("provider") != "local-vllm":
        return {"checked": False, "reason": "API provider: no model listing check"}
    key = C.env_value(endpoint.get("api_key_env") or "") if endpoint.get("api_key_env") else None
    base = str(endpoint["base_url"]).rstrip("/")
    try:
        models = http_get_json(base + "/models", key)
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"endpoint {base}: /models unreachable — {type(e).__name__}: {e}")
    ids = [m.get("id") for m in models.get("data", [])]
    if endpoint["served_model_name"] not in ids:
        raise SystemExit(f"endpoint {base} serves {ids}, not {endpoint['served_model_name']!r}")
    return {"checked": True, "models": ids}


def check_search(search_url: str) -> dict:
    try:
        return http_get_json(search_url.rstrip("/") + "/health")
    except Exception as e:  # noqa: BLE001
        raise SystemExit(f"search server {search_url}: /health failed — {type(e).__name__}: "
                         f"{e}. Start it (see baselines/README.md) or pass --no-search")


def parse_coverage_stdout(text: str) -> dict:
    """The coverage report = the LAST top-level JSON object in the audit's stdout.

    Pure. The audit prints a pretty JSON whose nested objects (`by_status`) also
    open with a brace on its own line, so "the last brace that starts a line"
    is NOT the report (2026-09-12: the first fresh experiment root since
    `by_status` was added failed here; every host run had been reading the
    cached panel_coverage.json). Try the line-start braces from the earliest:
    the first block that parses up to the final brace is the report."""
    end = text.rindex("}") + 1
    for match in re.finditer(r"(?m)^\{", text):
        try:
            obj = json.loads(text[match.start():end])
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("no top-level JSON object in the coverage output")


def panel_coverage_once(out_root: Path, *, python: str, code_dir: Path, profiles: Path,
                        n_profiles: int, doctor_model: str) -> dict:
    """The crop rate of the WHOLE test set, computed once per experiment root
    and compared on every later invocation: an arm run on a different crop
    tree is a different benchmark."""
    path = Path(out_root) / "panel_coverage.json"
    if path.is_file():
        return C.read_json(path)
    argv = [python, "-u", str(code_dir / "run_baseline.py"), "--profiles", str(profiles),
            "--out", str(Path(out_root) / "_coverage_never_written"),
            "--doctor-model", doctor_model, "--panel-coverage", "--limit", str(n_profiles)]
    proc = subprocess.run(argv, capture_output=True, text=True, cwd=str(code_dir),
                          env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise SystemExit(f"panel coverage audit failed (rc {proc.returncode}):\n"
                         f"{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    try:
        cov = parse_coverage_stdout(proc.stdout)
    except ValueError:
        raise SystemExit(f"could not parse the coverage JSON from:\n{proc.stdout[-2000:]}")
    cov["computed"] = C.utc_now()
    cov["n_profiles"] = n_profiles
    C.write_json(path, cov)
    return cov


# --------------------------------------------------------------------------- #
# running
# --------------------------------------------------------------------------- #

def run_child(argv: list[str], env: dict, cwd: Path, log_path: Path) -> tuple[int, float]:
    """Run the frozen runner, teeing its output to the console and driver.log."""
    t0 = time.time()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n===== {C.utc_now()} {' '.join(argv)}\n")
        proc = subprocess.Popen(argv, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
        rc = proc.wait()
        log.write(f"===== exit {rc} after {time.time() - t0:.0f}s\n")
    return rc, time.time() - t0


def provenance(*, arm: dict, endpoint: dict, profiles: Path, manifest_path: Path | None,
               matrix_path: Path, coverage: dict | None, search_health: dict | None) -> dict:
    import sp_consult
    pa = Path(sp_consult.DEFAULT_PANEL_ASSETS)
    return {
        "long_horizon_git": C.git_state(C.PROJECT_DIR / "Long-Horizon"),
        "medical_search_git": C.git_state(C.PROJECT_DIR / "medical_search"),
        "code_git": C.git_state(C.PROJECT_DIR / "code"),
        "sp_consult_sha1": C.sha1_file(C.ROOT / "sp_consult.py"),
        "sp_consult_baseline_sha1": C.sha1_file(C.ROOT / "sp_consult_baseline.py"),
        "run_baseline_sha1": C.sha1_file(C.ROOT / "run_baseline.py"),
        "matrix_sha256": C.sha256_file(matrix_path),
        "panel_assets": {"path": str(pa), "sha1": C.sha1_file(pa) if pa.is_file() else None},
        "profiles_sha256": C.sha256_file(profiles),
        "mismatch_manifest_sha256": (C.sha256_file(manifest_path)
                                     if manifest_path and Path(manifest_path).is_file() else None),
        "panel_coverage": coverage, "endpoint": endpoint, "search_health": search_health,
        "arm": {k: arm.get(k) for k in ("arm_id", "display", "group", "provider", "hf_repo",
                                        "local_path", "revision", "judge_conflict")},
    }


def usage_totals(seg_dir: Path, arm: dict) -> dict:
    by = C.usage_by_pmcid(seg_dir)
    tot: dict[str, dict[str, float]] = {}
    for per_agent in by.values():
        for agent, acc in per_agent.items():
            t = tot.setdefault(agent, {k: 0.0 for k in C.USAGE_FIELDS})
            for k in C.USAGE_FIELDS:
                t[k] += acc[k]
    price = (arm.get("api") or {}).get("price_per_1m")
    if "doctor" in tot:
        tot["doctor"]["cost_usd_matrix"] = C.price_tokens(tot["doctor"], price)
    return {"episodes_with_usage": len(by), **tot}


def runlog_row(row: dict) -> str:
    return (f"| {row['ts']} | {row['arm_id']} | {row['pass']} | {row['segment']} | "
            f"{row['n_done']}/{row['n_expected']} | {row['wall_seconds']:.0f}s | "
            f"{row.get('doctor_in_tokens', 0):.0f}/{row.get('doctor_out_tokens', 0):.0f} | "
            f"{row.get('cost_usd') if row.get('cost_usd') is not None else '-'} | "
            f"{row['rc']} | {row.get('note', '')} |\n")


RUNLOG_HEADER = ("| ts | arm | pass | segment | done/expected | wall | doctor tok in/out "
                 "| cost $ | rc | note |\n|---|---|---|---|---|---|---|---|---|---|\n")


def main(argv=None) -> int:
    # 2026-09-14: run_child echoes the child's output; on Windows a redirected stdout is cp1252 and one model
    # reply carrying U+2011 raised UnicodeEncodeError, killing this driver while its run_baseline child ran on as
    # an orphan (a resume then became a second writer of the same segment). Never let logging kill the driver.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--passes", default="0", help="comma list, e.g. 0,1,2")
    ap.add_argument("--segments", default=",".join(C.SEGMENTS))
    ap.add_argument("--matrix", type=Path, default=C.MATRIX)
    ap.add_argument("--endpoint", type=Path, default=None,
                    help="default: <out-root>/endpoints/<arm>.json (API arms: synthesized)")
    ap.add_argument("--profiles", type=Path, default=C.PROFILES)
    ap.add_argument("--split", type=Path, default=C.SPLIT)
    ap.add_argument("--manifest", type=Path, default=None,
                    help="default: <out-root>/mismatch_manifest.json")
    ap.add_argument("--out-root", type=Path, default=C.RUNS)
    ap.add_argument("--search-url", default="http://127.0.0.1:8130")
    ap.add_argument("--no-search", action="store_true")
    ap.add_argument("--post-baseline", action=argparse.BooleanOptionalAction, default=True,
                    help="serve Post_Baseline_Findings (run-family constant, Amber TRUE); "
                         "identical across arms. --no-post-baseline for smokes")
    ap.add_argument("--patient-model", default="gpt-4.1-mini")
    ap.add_argument("--workers", type=int, default=None, help="default: matrix client.workers")
    ap.add_argument("--temperature", type=float, default=None, help="default: matrix client.temperature")
    ap.add_argument("--pass-seed-base", type=int, default=C.PASS_SEED_BASE)
    ap.add_argument("--smoke", type=int, default=None, help="first N cases of every segment")
    ap.add_argument("--max-cost-usd", type=float, default=None)
    ap.add_argument("--yes", action="store_true", help="accept the API cost estimate")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and argv, run nothing")
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--skip-preflight", action="store_true",
                    help="no endpoint/search/coverage checks (offline tests only)")
    ap.add_argument("--expect-cases", type=int, default=C.N_TEST_CASES,
                    help="rows the split must have (the frozen test set: 2500)")
    ap.add_argument("--python", default=sys.executable)
    a = ap.parse_args(argv)

    matrix = C.load_matrix(a.matrix)
    import matrix as MX
    errs = MX.validate_matrix(matrix)
    # 2026-09-12: only the arm being run can refuse the run. Another arm's unresolved
    # ${VAR} (a private SFT handle a collaborator's box does not carry) is reported,
    # not fatal -- `baselines/matrix.py --check` still audits the whole file.
    mine = [e for e in errs if e.startswith(f"[{a.arm}]")]
    others = [e for e in errs if not e.startswith(f"[{a.arm}]")]
    if others:
        print("matrix errors in OTHER arms (not fatal for this run):\n  " + "\n  ".join(others), file=sys.stderr)
    if mine:
        print("REFUSED: model_matrix.json has errors for this arm:\n  " + "\n  ".join(mine), file=sys.stderr)
        return 2
    arm = C.get_arm(matrix, a.arm)
    if not arm.get("enabled"):
        print(f"REFUSED: arm {a.arm} is disabled in the matrix (enable it deliberately)",
              file=sys.stderr)
        return 2
    passes = [int(x) for x in str(a.passes).split(",") if x.strip() != ""]
    segments = [s.strip() for s in a.segments.split(",") if s.strip()]
    bad = [s for s in segments if s not in C.SEGMENTS]
    if bad:
        print(f"REFUSED: unknown segment(s) {bad}; known {C.SEGMENTS}", file=sys.stderr)
        return 2
    out_root = Path(a.out_root)
    endpoint_path = a.endpoint or out_root / "endpoints" / f"{arm['arm_id']}.json"
    if endpoint_path.is_file():
        endpoint = C.read_json(endpoint_path)
    elif arm["provider"] != "local-vllm":
        import serve
        endpoint = serve.endpoint_from_matrix(arm)
    else:
        print(f"REFUSED: no endpoint contract at {endpoint_path}; serve the box and run "
              "`baselines/serve.py endpoint --arm ... --base-url ...` first", file=sys.stderr)
        return 2
    if endpoint.get("arm_id") != arm["arm_id"]:
        print(f"REFUSED: endpoint {endpoint_path} is for {endpoint.get('arm_id')!r}",
              file=sys.stderr)
        return 2

    split = C.load_split(a.split, a.profiles, expect_n=a.expect_cases)
    manifest_path = a.manifest or out_root / C.MANIFEST_NAME
    manifest = C.load_manifest(manifest_path) if any(s != "clean" for s in segments) else None
    if manifest is not None:
        resolve_bank_dirs(manifest, manifest_path)
    import run_baseline
    n_profiles = run_baseline.profile_count(a.profiles)
    profiles_order = None
    if a.smoke:
        import pyarrow.parquet as pq
        profiles_order = [str(x) for x in pq.read_table(a.profiles, columns=["pmcid"])
                          .column("pmcid").to_pylist()]
    plan = plan_segments(passes, segments, split_pmcids=[str(p) for p in split.index],
                         manifest=manifest, smoke=a.smoke, profiles_order=profiles_order)
    workers = a.workers or int((arm.get("client") or {}).get("workers") or 8)
    temperature = a.temperature if a.temperature is not None \
        else float((arm.get("client") or {}).get("temperature", 0.7))
    search_url = None if a.no_search else a.search_url
    code_dir = C.ROOT
    conflict = arm.get("judge_conflict")

    print(f"arm {arm['arm_id']} ({arm['display']}) doctor={endpoint['doctor_model']} "
          f"base_url={endpoint.get('base_url')} judge_conflict={conflict or '-'}")
    print(f"passes {passes} segments {segments} workers {workers} T={temperature} "
          f"search={'on' if search_url else 'OFF'} smoke={a.smoke or '-'}")
    n_episodes = sum(s.n_expected for s in plan)
    est = estimate_cost(arm, n_episodes)
    for s in plan:
        print(f"  pass{s.pass_idx}/{s.name}: {s.n_expected} cases seed={a.pass_seed_base + s.pass_idx}"
              + (f" axis={s.corrupt['corrupt_axis']}" if s.is_mm else ""))
    if est is not None:
        print(f"API cost estimate: ${est:.2f} for {n_episodes} episodes "
              f"(${(arm['api'] or {}).get('est_cost_per_episode_usd')}/episode) + patient sim")

    if a.dry_run:
        for s in plan:
            out_dir = C.segment_dir(out_root, arm["arm_id"], s.pass_idx, s.name)
            argv_c = build_argv(python=a.python, code_dir=code_dir, arm=arm, endpoint=endpoint, post_baseline=a.post_baseline,
                                seg=s, profiles=a.profiles, out_dir=out_dir, search_url=search_url,
                                patient_model=a.patient_model, workers=workers,
                                temperature=temperature, seed_base=a.pass_seed_base,
                                pmcids_file=(out_dir / "pmcids.txt") if s.pmcids is not None else None,
                                n_profiles=n_profiles)
            print(f"[dry-run] {' '.join(argv_c)}")
        return 0

    # --- preflight --------------------------------------------------------
    if est is not None:
        if a.max_cost_usd is not None and est > a.max_cost_usd:
            print(f"REFUSED: estimate ${est:.2f} exceeds --max-cost-usd {a.max_cost_usd}",
                  file=sys.stderr)
            return 2
        if not a.yes:
            if not sys.stdin.isatty():
                print("REFUSED: an API arm needs --yes (no TTY to confirm the estimate)",
                      file=sys.stderr)
                return 2
            if input(f"spend ~${est:.2f} on {arm['arm_id']}? [y/N] ").strip().lower() != "y":
                return 2
    env = child_env(arm, endpoint, n_expected=s.n_expected)
    coverage = search_health = None
    endpoint_check = {"checked": False}
    if not a.skip_preflight:
        endpoint_check = check_endpoint(endpoint)
        if search_url:
            search_health = check_search(search_url)
        coverage = panel_coverage_once(out_root, python=a.python, code_dir=code_dir,
                                       profiles=a.profiles, n_profiles=n_profiles,
                                       doctor_model=endpoint["doctor_model"])
        print(f"panel coverage: crop_rate={coverage.get('crop_rate')} "
              f"imaged_records={coverage.get('imaged_records')}")
    if manifest is not None:
        want = manifest["inputs"]["profiles"]["sha256"]
        have = C.sha256_file(a.profiles)
        if want != have:
            print(f"REFUSED: --profiles sha256 {have[:12]} != the manifest's {want[:12]}: "
                  "the mismatch slices were drawn on different profiles", file=sys.stderr)
            return 2
        sha_file = Path(manifest_path).with_suffix(".sha256")
        if sha_file.is_file() and sha_file.read_text().strip() != C.sha256_file(manifest_path):
            print(f"REFUSED: {manifest_path} does not match its .sha256 (edited?)",
                  file=sys.stderr)
            return 2
    prov = provenance(arm=arm, endpoint=endpoint, profiles=a.profiles,
                      manifest_path=manifest_path if manifest else None,
                      matrix_path=a.matrix, coverage=coverage, search_health=search_health)
    prov["endpoint_check"] = endpoint_check

    # --- the segments -----------------------------------------------------
    all_ok = True
    for s in plan:
        out_dir = C.segment_dir(out_root, arm["arm_id"], s.pass_idx, s.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        pmcids_file = None
        if s.pmcids is not None:
            pmcids_file = out_dir / "pmcids.txt"
            pmcids_file.write_text("".join(p + "\n" for p in s.pmcids), encoding="utf-8")
        expected = s.pmcids if s.pmcids is not None else [str(p) for p in split.index]
        expect = {"doctor": endpoint["doctor_model"],
                  "corrupt_axis": s.corrupt.get("corrupt_axis"),
                  "corrupt_seed": s.corrupt.get("corrupt_seed"),
                  "corrupt_rate": s.corrupt.get("corrupt_rate", 0.0),
                  "panel_policy": "crops_only", "prompt_contract": 3,
                  "rule_violation": arm.get("rule_violation") or "forfeit"}
        argv_c = build_argv(python=a.python, code_dir=code_dir, arm=arm, endpoint=endpoint, post_baseline=a.post_baseline,
                            seg=s, profiles=a.profiles, out_dir=out_dir, search_url=search_url,
                            patient_model=a.patient_model, workers=workers,
                            temperature=temperature, seed_base=a.pass_seed_base,
                            pmcids_file=pmcids_file, n_profiles=n_profiles)
        started = C.utc_now()
        attempts: list[dict] = []
        check = check_segment(out_dir, expected, expect)
        if check["missing"] and not check["duplicates"] and not check["violations"]:
            for attempt in range(1, a.max_attempts + 1):
                print(f"\n=== {arm['arm_id']} pass{s.pass_idx}/{s.name}: attempt {attempt}, "
                      f"{len(check['missing'])} of {len(expected)} cases to run")
                rc, wall = run_child(argv_c, env, code_dir, out_dir / "driver.log")
                attempts.append({"rc": rc, "wall_seconds": round(wall, 1)})
                check = check_segment(out_dir, expected, expect)
                if check["complete"] or check["duplicates"] or check["violations"]:
                    break
        else:
            print(f"\n=== {arm['arm_id']} pass{s.pass_idx}/{s.name}: already complete "
                  f"({check['n_done']}/{len(expected)}), nothing to run"
                  if check["complete"] else
                  f"\n=== {arm['arm_id']} pass{s.pass_idx}/{s.name}: NOT re-run — "
                  f"duplicates={len(check['duplicates'])} violations={len(check['violations'])}")
        usage = usage_totals(out_dir, arm)
        rm = {"schema": RUN_MANIFEST_SCHEMA, "arm_id": arm["arm_id"], "pass": s.pass_idx,
              "segment": s.name, "doctor_seed": a.pass_seed_base + s.pass_idx,
              "patient_seed": a.pass_seed_base + s.pass_idx, "temperature": temperature,
              "workers": workers, "judge_conflict": conflict, "search_url": search_url,
              "patient_model": a.patient_model, "corrupt": s.corrupt, "argv": argv_c,
              "cwd": str(code_dir), "python": a.python, "started": started,
              "finished": C.utc_now(), "attempts": attempts,
              "wall_seconds": round(sum(x["wall_seconds"] for x in attempts), 1),
              **{k: check[k] for k in ("n_expected", "n_done", "n_records", "complete",
                                       "episode_wall", "panel_serving_total", "corruption",
                                       "outcomes")},
              "missing": check["missing"][:50], "n_missing": len(check["missing"]),
              "duplicates": check["duplicates"][:50], "contract_check": {
                  "ok": not check["violations"], "n_violations": len(check["violations"]),
                  "violations": check["violations"][:50]},
              "smoke": a.smoke, "usage": usage, "provenance": prov}
        C.write_json(out_dir / "run_manifest.json", rm)
        doc = usage.get("doctor") or {}
        row = {"ts": rm["finished"], "arm_id": arm["arm_id"], "pass": s.pass_idx,
               "segment": s.name, "n_done": check["n_done"], "n_expected": len(expected),
               "wall_seconds": rm["wall_seconds"], "doctor_in_tokens": doc.get("input_tokens", 0),
               "doctor_out_tokens": doc.get("output_tokens", 0),
               "cost_usd": doc.get("cost_usd_matrix"),
               "rc": (attempts[-1]["rc"] if attempts else 0),
               "note": ("complete" if check["complete"] else
                        f"INCOMPLETE missing={len(check['missing'])} dup={len(check['duplicates'])} "
                        f"viol={len(check['violations'])}"),
               "trajectories_sha1": (C.sha1_file(out_dir / "trajectories.jsonl")
                                     if (out_dir / "trajectories.jsonl").is_file() else None),
               "run_manifest": str(out_dir / "run_manifest.json")}
        C.append_jsonl(out_root / "RUNLOG.jsonl", row)
        md = out_root / "RUNLOG.md"
        if not md.is_file():
            md.write_text("# RUNLOG — baselines\n\n" + RUNLOG_HEADER, encoding="utf-8")
        with md.open("a", encoding="utf-8") as fh:
            fh.write(runlog_row(row))
        print(f"=== pass{s.pass_idx}/{s.name}: {row['note']} -> {out_dir}")
        all_ok = all_ok and check["complete"]
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
