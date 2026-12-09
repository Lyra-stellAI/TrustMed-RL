"""Shared conventions for the multi-model baseline harness.

Everything the harness scripts agree on lives here once: where the frozen
inputs are, where runs land, how a run directory is laid out, how a (gold,
pred) pair is keyed, which budgets keys define "the same experiment", and the
protocol constants (seeds, bootstrap size, pass bar). The scripts import this
module and nothing else from each other.

Layout (all paths derived from this file's location, overridable per call):

    ICLR_Submission/
      split/test.parquet, split/test_profiles.parquet     frozen inputs
      Eval/code/baselines/model_matrix.json               the arms
      Eval/runs/baselines/                                OUTPUT ROOT (outside code/:
        endpoints/<arm_id>.json                             the sync anonymity gate
        mismatch_manifest.json (+ .sha256)                  scans Eval/code)
        <arm_id>/pass<s>/<segment>/{arm.json, trajectories.jsonl, state/usage.jsonl, run_manifest.json}
        <arm_id>/{per_case.parquet, scores.json}
        judge_cache/, tables/, RUNLOG.jsonl, RUNLOG.md
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import subprocess
import unicodedata
from pathlib import Path
from typing import Any, Iterator

# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parents[1]            # Eval/code
EVAL_DIR = ROOT.parent                                # Eval
SUBMISSION_DIR = EVAL_DIR.parent                      # ICLR_Submission
PROJECT_DIR = SUBMISSION_DIR.parent                   # D:\TrustMed-RL
RUNS = EVAL_DIR / "runs" / "baselines"
SPLIT = SUBMISSION_DIR / "split" / "test.parquet"
PROFILES = SUBMISSION_DIR / "split" / "test_profiles.parquet"
MATRIX = ROOT / "baselines" / "model_matrix.json"
MANIFEST_NAME = "mismatch_manifest.json"
ENV_FILES = (EVAL_DIR / ".env", PROJECT_DIR / ".env")
def _default_bank_dir() -> Path:
    """The v2 eval bank, wherever this tree is laid out.

    v1 is gone: it was the TRAINING-era bank, 82.4 % of whose donors sit on some
    v4 train surface, so defaulting to it silently reintroduced the
    contamination the v2 rebuild removed. First existing candidate wins, so the
    bundle and the repo checkout each find their own copy; if none is there the
    v2 path is still returned, and run_arm's preflight names it in the error
    rather than a stale v1 path that happens to exist.
    """
    env = os.environ.get("TRUSTMED_GATE_BANK_DIR")
    if env:
        return Path(env)
    candidates = (
        EVAL_DIR / "corruption" / "integrity_gate_v2",   # the shipped bundle
        ROOT / "baselines" / "integrity_gate_v2",        # ICLR_Submission checkout
    )
    for c in candidates:
        if (c / "training_bank.json").is_file():
            return c
    return candidates[0]


DEFAULT_BANK_DIR = _default_bank_dir()
DEFAULT_ONTOLOGY_DB = PROJECT_DIR / "code" / "eval" / "ontology_local.db"

# --------------------------------------------------------------------------- #
# protocol constants
# --------------------------------------------------------------------------- #

SEGMENTS = ("clean", "mm_modality", "mm_anatomy")
MM_SEGMENTS = SEGMENTS[1:]
MM_AXIS = {"mm_modality": "modality", "mm_anatomy": "anatomy"}
AXES = ("modality", "anatomy")
CATEGORIES = ("solvable", "unsolvable", "mismatch")
# the frozen panel, in panel_judge.PANEL's spelling (asserted equal in tests)
PANEL_JUDGES = ("gpt-4.1-mini", "claude-sonnet-5", "medgemma-27b")
# 2026-08-24: a pair is judged only when ALL THREE judges parsed
# (panel_judge's own MIN_PANEL_JUDGES = 2 is the SFT keep-bar setting)
MIN_PANEL_JUDGES = 3
# Rubric-v2 judging (2026-09-07): a SECOND registry beside the frozen panel.
# `panel_judge.PANEL` stays the three v1 judges above; the v2 ids live in
# `panel_judge.PANEL_V2`. A PROTOCOL names the judges, the acceptance bar and
# the metrics-field suffix a judging run writes under, so a v1 and a v2
# verdict of the same record never share a field (metrics.panel vs
# metrics.panel_v2, fused_t_reward vs fused_t_reward_v2, ...).
PANEL_V2_PRIMARY = ("gpt-5-mini-v2",)
PANEL_V2 = ("gpt-5-mini-v2", "claude-sonnet-5-v2", "gemma-4-26b-a4b-v2")
PANEL_V2_41MINI = ("gpt-4.1-mini-v2",)
PANEL_V2_SONNET55 = ("claude-sonnet-5-5-v2",)
PROTOCOLS: dict[str, dict] = {
    # the frozen three-judge panel: all three must parse, median, floored
    "v1": {"judges": PANEL_JUDGES, "min_judges": MIN_PANEL_JUDGES, "suffix": "",
           "rubric": "v1"},
    # the 2026-09-03 primary test-set metric: ONE validated judge (gpt-5-mini
    # under the strict-entity rubric v2) + the mandatory ontology floor.
    # min_judges 1 is the design of that metric, not a relaxation of the v1
    # bar, which reasons about a three-judge median.
    "v2-primary": {"judges": PANEL_V2_PRIMARY, "min_judges": 1, "suffix": "_v2",
                   "rubric": "v2"},
    # panelA-v2: three v2 judges, the same all-must-parse median rule as v1
    "v2-panel": {"judges": PANEL_V2, "min_judges": 3, "suffix": "_v2p",
                 "rubric": "v2"},
    # 2026-09-12 (Amber 00:39): the paper's baseline-table metric = the RL reward's
    # judge (gpt-4.1-mini) under rubric v2 + the mandatory ontology floor -- train
    # reward and test metric are the same scorer. One judge, min_judges 1 exactly
    # as v2-primary; its own suffix so it never shares a field with the gpt-5-mini
    # tables (tables_v2/).
    "v2-41mini": {"judges": PANEL_V2_41MINI, "min_judges": 1, "suffix": "_v2m",
                  "rubric": "v2"},
    # 2026-11-09 (Amber 22:04): claude-sonnet-5-5 under rubric v2 + the mandatory
    # ontology floor, one judge, min_judges 1 as v2-primary / v2-41mini; own suffix.
    "v2-sonnet55": {"judges": PANEL_V2_SONNET55, "min_judges": 1, "suffix": "_v2s55",
                    "rubric": "v2"},
    # 2026-09-22 (Amber 20:24 "rejudge all the outputs in test results folder that has core or
    # partial"): a COMPOSED protocol. Per diagnosis episode, the gate is the record's own
    # v2-41mini verdict (`metrics.panel_v2m.judges["gpt-4.1-mini-v2"]`): where it has core > 0 or
    # partial > 0 the gpt-5-mini-v2 verdict of the same (gold, pred) pair replaces it in full
    # (level, counts, alignment -- demotions included); every other episode keeps the v2-41mini
    # verdict byte for byte. Both judges are real ids (the registry invariant); each record's panel
    # block carries exactly one of them. judge_pairs.apply routes it to apply_composed; the OOD
    # scorer refuses it. Plan: Eval/docs/plans/2026-09-22-relevel-core-partial-gpt5mini.plan.md
    "v2-41m-gate-5m-level": {"judges": ("gpt-4.1-mini-v2", "gpt-5-mini-v2"), "min_judges": 1,
                             "suffix": "_v2h", "rubric": "v2",
                             "compose": {"gate_protocol": "v2-41mini", "gate_judge": "gpt-4.1-mini-v2",
                                         "level_judge": "gpt-5-mini-v2",
                                         "relevel_when": ("core", "partial")}},
}
# judge id -> column slug in per_case*.parquet / scores*.json (score_arm,
# make_tables); one table, so the two never disagree
JUDGE_SLUGS = {"gpt-4.1-mini": "gpt41mini", "claude-sonnet-5": "sonnet5",
               "medgemma-27b": "medgemma",
               "gpt-5-mini-v2": "gpt5mini_v2", "claude-sonnet-5-v2": "sonnet5_v2",
               "gemma-4-26b-a4b-v2": "gemma4_v2", "gpt-4.1-mini-v2": "gpt41mini_v2",
               "claude-sonnet-5-5-v2": "sonnet55_v2"}


def protocol(name: str = "v1") -> dict:
    """A judging protocol by name, with its name inside (SystemExit on a typo:
    a judging run under a misspelt protocol must not fall back to v1)."""
    try:
        p = PROTOCOLS[name]
    except KeyError:
        raise SystemExit(f"unknown judging protocol {name!r}; known: {list(PROTOCOLS)}") from None
    return dict(p, name=name)
PASS_SEED_BASE = 20260814          # pass s decodes with seed PASS_SEED_BASE + s
BOOT_SEED = 20260814
N_BOOT = 10_000
PASS_BAR = 0.85                    # diagnostic table pass bar
FUNNEL_BAR = 0.55                  # hallucinated-confident-dx bar; never mixed
N_TEST_CASES = 2500
# never a doctor: the profile author. gpt-4.1-mini -- the patient simulator AND
# a panel judge -- IS an evaluated arm (Amber 2026-08-27: the API arm is
# gpt-4.1-mini, only): graded by the full panel with its own vote, exactly as
# MedGemma-27B is (panel_judge.SELF_GRADED_ARMS), LOJO column beside it.
FORBIDDEN_DOCTOR_PREFIXES = ("gpt-5.6-terra",)
# arm family -> the panel judge it collides with (prefix on the normalized id)
CONFLICT_PREFIXES = {"medgemma": "medgemma-27b", "claude-sonnet-5": "claude-sonnet-5",
                     "gpt-4.1-mini": "gpt-4.1-mini"}

# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha1_file(path: Path) -> str:
    return _digest(path, hashlib.sha1())


def sha256_file(path: Path) -> str:
    return _digest(path, hashlib.sha256())


def _digest(path: Path, h) -> str:
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return list(iter_jsonl(path))


def iter_jsonl(path: Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_jsonl_atomic(path: Path, rows) -> int:
    """Stream rows into a sibling tmp file, then os.replace — a crash leaves
    the original intact (the pattern score_records/panel_judge use)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    os.replace(tmp, path)
    return n


def append_jsonl(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=value lines (quotes stripped, # comments ignored). Never printed."""
    out: dict[str, str] = {}
    p = Path(path)
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if k.startswith("export "):
            k = k[7:].strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        out[k] = v
    return out


def env_value(name: str, env_files=None) -> str | None:
    """Process environment first, then the .env files in order."""
    env_files = ENV_FILES if env_files is None else env_files
    if os.environ.get(name):
        return os.environ[name]
    for f in env_files:
        v = read_env_file(f).get(name)
        if v:
            return v
    return None


def git_state(path: Path) -> dict | None:
    """{"head": short sha, "dirty": bool} for the repo at `path`, or None."""
    try:
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=30)
        if head.returncode != 0:
            return None
        status = subprocess.run(["git", "-C", str(path), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=30)
        return {"head": head.stdout.strip(),
                "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None}
    except (OSError, subprocess.SubprocessError):
        return None


# --------------------------------------------------------------------------- #
# the model matrix
# --------------------------------------------------------------------------- #

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env(value: Any) -> Any:
    """`${VAR}` -> its value (process env, then .env files); an unset variable
    leaves the template in place so the validator can flag it."""
    if not isinstance(value, str):
        return value

    def sub(m: re.Match) -> str:
        v = env_value(m.group(1))
        return v if v else m.group(0)
    return _ENV_RE.sub(sub, value)


def load_matrix(path: Path = MATRIX) -> dict:
    """The matrix with `defaults` merged into every arm (arm values win;
    nested `serve`/`client` merged one level deep) and env templates expanded
    in `hf_repo` / `local_path`. Arm order = table order."""
    raw = read_json(path)
    defaults = raw.get("defaults") or {}
    arms = []
    for arm in raw.get("arms") or []:
        merged = dict(arm)
        for block in ("serve", "client"):
            merged[block] = {**(defaults.get(block) or {}), **(arm.get(block) or {})}
        for key in ("hf_repo", "local_path"):
            merged[key] = expand_env(merged.get(key))
        arms.append(merged)
    return {"schema": raw.get("schema"), "path": str(path),
            "defaults": defaults, "arms": arms}


def arms_by_id(matrix: dict) -> dict[str, dict]:
    return {a["arm_id"]: a for a in matrix["arms"]}


def get_arm(matrix: dict, arm_id: str) -> dict:
    try:
        return arms_by_id(matrix)[arm_id]
    except KeyError:
        raise SystemExit(f"unknown arm {arm_id!r}; known: "
                         f"{sorted(arms_by_id(matrix))}") from None


def enabled_arms(matrix: dict) -> list[dict]:
    return [a for a in matrix["arms"] if a.get("enabled")]


def doctor_id(arm: dict) -> str:
    """What `--doctor-model` (and therefore `models.doctor`) is for this arm:
    the served model name (= arm_id) for a local box, the API id otherwise."""
    return arm["arm_id"] if arm["provider"] == "local-vllm" else str(arm["model"])


def norm_model(name: str) -> str:
    """`Qwen/Qwen3-VL-8B-Instruct` -> `qwen3-vl-8b-instruct` (panel_judge's
    `_norm_model`, repeated here so this module stays import-light)."""
    return str(name or "").split("/")[-1].strip().lower()


def detect_conflict(doctor_model: str) -> str | None:
    """The panel judge a doctor id collides with, by model FAMILY (prefix on
    the normalized id) — `google/medgemma-27b-it` -> `medgemma-27b`, which
    panel_judge's exact-match check cannot see."""
    n = norm_model(doctor_model)
    for prefix, judge in CONFLICT_PREFIXES.items():
        if n.startswith(prefix):
            return judge
    return None


def forbidden_doctor(doctor_model: str) -> str | None:
    n = norm_model(doctor_model)
    for prefix in FORBIDDEN_DOCTOR_PREFIXES:
        if n.startswith(prefix):
            return prefix
    return None


# --------------------------------------------------------------------------- #
# the split and the mismatch manifest
# --------------------------------------------------------------------------- #

SPLIT_COLUMNS = ("pmcid", "difficulty", "primary_specialty", "spectrum_stratum",
                 "mismatch_eligible", "orpha_name")
SPLIT_OPTIONAL = ("mm_bank_swappable", "mm_text_header", "truthrl_ook",
                  "search_allowed", "diagnosis")


def load_split(path: Path = SPLIT, profiles: Path = PROFILES,
               expect_n: int | None = N_TEST_CASES):
    """test.parquet indexed by pmcid with `category` (unsolvable | solvable),
    cross-checked against test_profiles.parquet: same pmcid set, identical
    `orpha_name` per pmcid (the scoring target). Row orders differ between the
    two files, so the check is a join, never positional."""
    import pandas as pd
    cols = list(SPLIT_COLUMNS)
    import pyarrow.parquet as pq
    schema_names = set(pq.read_schema(path).names)
    missing = [c for c in cols if c not in schema_names]
    if missing:
        raise SystemExit(f"{path}: missing columns {missing}")
    cols += [c for c in SPLIT_OPTIONAL if c in schema_names]
    df = pd.read_parquet(path, columns=cols)
    if df["pmcid"].duplicated().any():
        raise SystemExit(f"{path}: duplicate pmcids")
    if expect_n is not None and len(df) != expect_n:
        raise SystemExit(f"{path}: {len(df)} rows, expected {expect_n}")
    if df["orpha_name"].isna().any() or (df["orpha_name"].astype(str).str.strip() == "").any():
        raise SystemExit(f"{path}: empty orpha_name (the scoring target)")
    prof = pd.read_parquet(profiles, columns=["pmcid", "orpha_name"])
    if set(prof["pmcid"]) != set(df["pmcid"]):
        raise SystemExit(f"{profiles} and {path} do not carry the same cases")
    j = df[["pmcid", "orpha_name"]].merge(prof, on="pmcid", suffixes=("", "_prof"))
    bad = j[j["orpha_name"].astype(str) != j["orpha_name_prof"].astype(str)]
    if len(bad):
        raise SystemExit(f"orpha_name differs between split and profiles for "
                         f"{len(bad)} case(s), e.g. {bad['pmcid'].iloc[0]}")
    df = df.set_index("pmcid", drop=False)
    df["category"] = (df["difficulty"].astype(str) == "unsolvable").map(
        {True: "unsolvable", False: "solvable"})
    return df


def load_manifest(path: Path) -> dict:
    m = read_json(path)
    if m.get("schema") != "trustmed-baselines/mismatch_manifest/v1":
        raise SystemExit(f"{path}: not a mismatch manifest (schema {m.get('schema')!r})")
    for seg in MM_SEGMENTS:
        if seg not in (m.get("segments") or {}):
            raise SystemExit(f"{path}: segment {seg} missing")
    return m


def manifest_pmcids(manifest: dict) -> dict[str, list[str]]:
    return {MM_AXIS[seg]: list(manifest["segments"][seg]["pmcids"])
            for seg in MM_SEGMENTS}


def manifest_segment(manifest: dict, segment: str) -> dict:
    return manifest["segments"][segment]


def expected_segments(arm: dict) -> tuple[str, ...]:
    """Every arm is multimodal: all three segments, always."""
    return SEGMENTS


def expected_cases(segment: str, split, manifest: dict | None,
                   excluded: dict[str, set[str]] | None = None) -> list[str]:
    """The pmcids a segment must have run: every split case for `clean`, the
    manifest slice for a mismatch segment, minus any case withdrawn in
    `excluded` (see `excluded_cases`)."""
    if segment == "clean":
        out = [str(p) for p in split.index]
    elif manifest is None:
        raise SystemExit(f"segment {segment} needs the mismatch manifest")
    else:
        out = list(manifest["segments"][segment]["pmcids"])
    drop = (excluded or {}).get(segment) or set()
    return [p for p in out if p not in drop]


# --------------------------------------------------------------------------- #
# run directories
# --------------------------------------------------------------------------- #

_PASS_RE = re.compile(r"^pass(\d+)$")


EXCLUDED_CASES_NAME = "excluded_cases.json"


def excluded_cases(runs: Path) -> dict[str, set[str]]:
    """{segment: {pmcid}} from `<runs>/excluded_cases.json` -- evaluation items
    WITHDRAWN after their runs completed, because the frozen input itself turned
    out to be defective (2026-09-23: PMC3519068's only image is a four-part
    composite plate that the panel registry mislabelled SINGLE).

    The scorer stops expecting them AND drops the episodes that already ran, so a
    withdrawn case neither counts as missing nor as an episode outside the case
    list. It never edits the frozen manifest: the completed runs keep their
    stamped input shas, and the withdrawal is one auditable file. Absent file =
    nothing excluded."""
    f = Path(runs) / EXCLUDED_CASES_NAME
    if not f.is_file():
        return {}
    data = read_json(f)
    segs = data.get("segments") if isinstance(data, dict) else None
    if not isinstance(segs, dict) or not all(
            isinstance(k, str) and isinstance(v, list) for k, v in segs.items()):
        raise SystemExit(f"{f}: expected {{'segments': {{segment: [pmcid, ...]}}}}")
    return {k: {str(p) for p in v} for k, v in segs.items()}


ARM_DIRS_NAME = "arm_dirs.json"


def arm_dir_aliases(runs: Path) -> dict[str, str]:
    """{arm_id: folder name} from <runs>/arm_dirs.json -- an arm whose folder does not carry its
    arm id (2026-09-22: two bank folders lost their step suffix after the 09-21 rename). Absent
    file = no aliases. Read per call: the file is tiny and arm_dir is called per arm, not per
    record."""
    f = Path(runs) / ARM_DIRS_NAME
    if not f.is_file():
        return {}
    data = read_json(f)
    if not isinstance(data, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in data.items()):
        raise SystemExit(f"{f}: expected {{arm_id: folder}}")
    return data


def arm_dir(runs: Path, arm_id: str) -> Path:
    return Path(runs) / arm_dir_aliases(runs).get(arm_id, arm_id)


def segment_dir(runs: Path, arm_id: str, pass_idx: int, segment: str) -> Path:
    return arm_dir(runs, arm_id) / f"pass{pass_idx}" / segment


def pass_dirs(arm_directory: Path) -> list[tuple[int, Path]]:
    out = []
    if not Path(arm_directory).is_dir():
        return out
    for p in Path(arm_directory).iterdir():
        m = _PASS_RE.match(p.name)
        if m and p.is_dir():
            out.append((int(m.group(1)), p))
    return sorted(out)


def iter_records(arm_directory: Path, segments=None, passes=None
                 ) -> Iterator[tuple[int, str, int, dict]]:
    """(pass, segment, line_no, record) over every trajectories.jsonl of an
    arm, passes ascending, segments in SEGMENTS order, file order within."""
    segs = tuple(segments) if segments else SEGMENTS
    for s, pdir in pass_dirs(arm_directory):
        if passes is not None and s not in passes:
            continue
        for seg in segs:
            f = pdir / seg / "trajectories.jsonl"
            if not f.is_file():
                continue
            for i, rec in enumerate(iter_jsonl(f)):
                yield s, seg, i, rec


def done_key(rec: dict) -> str:
    """sp_consult.done_key, repeated (`pmcid#rollout_idx`, absent idx = 0)."""
    return f'{rec["meta"]["pmcid"]}#{rec["meta"].get("rollout_idx", 0)}'


# budgets keys that are per-arm / per-machine / per-pass, not the contract
FINGERPRINT_BLOCK = frozenset({
    "profiles", "out", "panel_assets", "panel_assets_dir", "images_dir",
    "gate_bank_dir", "search_url", "doctor_model", "doctor_base_url",
    "patient_base_url", "workers", "limit", "offset", "pmcids", "rollouts",
    "doctor_seed", "patient_seed", "doctor_extra_body", "service_tier",
    # 2026-09-07: per-EPISODE state the env stores in `budgets`, not contract:
    # the served-image alias map (asset id -> IMG-n) differs for every episode
    # that ordered an image, so any arm that ever serves a crop would otherwise
    # be refused as "contract drift inside the arm" (found on the first RL arm
    # scored; the 08-27 baseline pass was never scored)
    "asset_aliases",
    # 2026-09-09: RL-only credit-assignment knobs the shared sp_consult.py now
    # stamps (GiGPO anchor scheme, trainer-side forfeit charging); neither
    # changes an observation or a price the doctor sees
    "anchor_mode", "local_penalty",
})
# 2026-09-09: env-contract knobs the shared sp_consult.py stamps with their
# LEGACY default on every record. A record collected before the knob existed
# has no key and ran the same contract, so the default is dropped before
# hashing: old and new records fingerprint alike, and only a NON-default value
# (chunked delivery) marks a different experiment -- which it is.
# `conclude_mode` is deliberately NOT here: the pre-09-09 cap path (workup menu
# open at 0 budget, synthesized terminal) was removed, so a record without the
# key ran a contract that no longer exists and must fingerprint apart from
# every record collected since (conclude / conclude_retry).
FINGERPRINT_LEGACY_DEFAULTS = {
    "deliver_mode": "legacy", "deliver_chunk": 6, "max_batches_per_order": 1,
    # 2026-09-11 GiGPO-style leniency: forfeit is the env every earlier record ran; a record
    # stamped noop ran a different contract (rule refusals execute / no-op instead of forfeiting)
    "rule_violation": "forfeit",
}


def contract_fingerprint(rec: dict) -> str:
    """sha1 over the experiment-wide part of a record's `budgets` (+ the
    patient model). Two records with different fingerprints did not run the
    same experiment and must not share a table without a footnote."""
    b = rec.get("budgets") or {}
    keep = {k: v for k, v in b.items() if k not in FINGERPRINT_BLOCK
            and not (k in FINGERPRINT_LEGACY_DEFAULTS and v == FINGERPRINT_LEGACY_DEFAULTS[k])}
    if keep.get("rule_violation", "forfeit") == "forfeit":
        keep.pop("refusal_text", None)     # only shapes observations under noop
    keep["__patient_model"] = (rec.get("models") or {}).get("patient")
    return sha1_text(json.dumps(keep, sort_keys=True, default=str))


# --------------------------------------------------------------------------- #
# (gold, pred) pairs
# --------------------------------------------------------------------------- #

def norm_text(text: str) -> str:
    """NFKC -> casefold -> whitespace collapse -> strip. Punctuation is KEPT:
    judge_adapter substitutes the raw strings, and "Type-I" is not "Type I"."""
    t = unicodedata.normalize("NFKC", str(text or ""))
    return " ".join(t.casefold().split())


def pair_key(gold: str, pred: str) -> str:
    """40 hex chars — already a legal provider custom_id, so
    `panel_judge._cid(key) == key`."""
    return sha1_text(norm_text(gold) + "\x1f" + norm_text(pred))


# --------------------------------------------------------------------------- #
# usage ledgers and pricing
# --------------------------------------------------------------------------- #

USAGE_FIELDS = ("calls", "input_tokens", "cached_tokens", "output_tokens", "cost_usd")


def usage_by_pmcid(seg_dir: Path) -> dict[str, dict[str, dict[str, float]]]:
    """{pmcid: {agent: {calls, input_tokens, cached_tokens, output_tokens,
    cost_usd}}} summed from state/usage.jsonl (absent file -> {})."""
    path = Path(seg_dir) / "state" / "usage.jsonl"
    out: dict[str, dict[str, dict[str, float]]] = {}
    if not path.is_file():
        return out
    for row in iter_jsonl(path):
        agent = str(row.get("agent") or "?")
        acc = out.setdefault(str(row.get("pmcid")), {}).setdefault(
            agent, {k: 0.0 for k in USAGE_FIELDS})
        acc["calls"] += 1
        for k in ("input_tokens", "cached_tokens", "output_tokens", "cost_usd"):
            acc[k] += float(row.get(k) or 0.0)
    return out


def price_tokens(tokens: dict[str, float], price_per_1m: dict | None) -> float | None:
    """$ for a usage sum at {input, cached_input, output} $/1M; None if no price."""
    if not price_per_1m:
        return None
    pin = float(price_per_1m.get("input") or 0.0)
    pcache = float(price_per_1m.get("cached_input") or pin)
    pout = float(price_per_1m.get("output") or 0.0)
    cached = float(tokens.get("cached_tokens") or 0.0)
    return round(((float(tokens.get("input_tokens") or 0.0) - cached) * pin
                  + cached * pcache
                  + float(tokens.get("output_tokens") or 0.0) * pout) / 1e6, 6)
