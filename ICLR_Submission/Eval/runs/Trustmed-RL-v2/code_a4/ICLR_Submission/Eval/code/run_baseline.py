"""Base runner — one baseline model through the frozen sp_consult harness.

    python run_baseline.py --profiles profiles.parquet --out runs/gpt-5-chat \
        --doctor-model gpt-5-chat --limit 200

    python run_baseline.py --profiles profiles.parquet --out runs/qwen \
        --doctor-model Qwen/Qwen3-VL-8B-Instruct \
        --doctor-base-url http://127.0.0.1:8000/v1 \
        --search-url http://127.0.0.1:8130

WHY THIS WRAPPER EXISTS. Every arm in one experiment must run the IDENTICAL
environment — same code, same prompts, same budgets — or the numbers are not
comparable and the table is meaningless. `sp_consult.py` is a research CLI
with ~34 flags, most of which are collection-time knobs that must NOT vary
across arms. This wrapper pins those to the frozen evaluation contract and
exposes only what legitimately differs between arms: WHICH MODEL, where it
is served, and which cases to run.

THE FROZEN CONTRACT (pinned below, printed into every run's manifest):
  prompt_version 3, prompt_contract 3, menu_version 2
  budgets: max 10 asks / 20 workup turns / 3 searches
  floors:  min_asks 0, min_workup_actions 0   (no action floors anywhere)
  eval mode: retries ON (never --rl-mode, which is zero-retry + forfeits)
  abstention available (--allow-defer)
  evidence: SINGLE-PANEL CROPS ONLY (--panel-policy crops_only)

WHAT IS *NOT* PINNED, and must match across arms in your experiment:
  --post-baseline   serving surface (post-treatment findings orderable)
  --corrupt-rate    0.0 for the clean diagnostic table
  --patient-model   the standardized-patient simulator
Set them once for the whole experiment, not per arm.

SEEDS. The paper protocol is three eval passes per arm, pass s decoding with
seed 20260814+s for the doctor AND the standardized patient, at
--doctor-temperature 0.7. `sp_consult.py` has no seed flag and is not edited;
`sp_consult_baseline.py` installs the seeds (and an optional provider
`extra_body` for the doctor) on the request seam and this runner records them
in `arm.json`. Three passes are three separate runs into three --out dirs.

CASE COUNT. `sp_consult.Config.limit` defaults to 3 — a smoke-run default that
would silently turn a "full" pass into three cases. This runner therefore
ALWAYS forwards --limit: the value you give, or else the number of rows in
--profiles. The effective limit is printed and written to arm.json.

MODALITY WARNING. The environment returns images at order time, as vision
parts. A text-only policy is blind exactly where the imaging evidence and
the integrity gate live, so its number is not a fair reading of that model —
it measures the modality mismatch. Text-only models belong on the
text-only cross-benchmarks, not here. The runner refuses them unless you
pass --allow-text-only and accept that caveat in writing.

CROPPED EVIDENCE. Journal figures are composite plates: one JPEG carrying
Figure 1A, 1B and 1C, which are three different studies ordered by three
different departments. Serving that plate makes the ordered study ambiguous
(the doctor is graded on 1B while looking at all three), makes the integrity
gate ungradable (a swap hits the plate, not the study), and leaks the rest of
the workup in the pixels. So this harness serves each record ITS OWN panel
crop, under its own asset id `<image_id>#<panel_id>` — the parent figure's id,
then the panel — from the frozen registry built offline by code/panel_clean.

  --panel-policy crops_only   (pinned) an uncropped plate is NEVER served. A
      study whose figure the registry did not bind is still returned, as its
      written report; only the picture is withheld, and every run prints how
      many studies that was before it spends a token.
  --panel-policy strict       refuse to run until every referenced panel has a
      crop. Flip to this once a crop delivery is complete; check first with
          python -c "import sp_consult" ... or simply
          python run_baseline.py ... --panel-coverage
      which reports coverage of the selected cases and runs nothing.

The crop rate is not cosmetic — an arm scored on 29%-cropped evidence and an
arm scored on 100% are not the same benchmark. Keep it FIXED across arms, and
report it: it rides in every record's `budgets.panel_*` and
`metrics.panel_serving`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:            # so it also works when invoked by path
    sys.path.insert(0, str(HERE))

# The evaluation contract. Changing a value here changes it for every arm —
# which is the point: it cannot be changed for one arm by accident.
FROZEN = {
    "--prompt-version": "3",
    "--prompt-contract": "3",
    "--menu-version": "2",
    "--max-asks": "10",
    "--max-workup-turns": "20",
    "--max-searches": "3",
    "--min-asks": "0",
    "--min-workup-actions": "0",
    # single-panel crops, never a composite plate. `crops_only` rather than
    # `strict` so an incomplete crop delivery degrades to "that study came back
    # as a written report" — visible in metrics.panel_serving and in the
    # preflight line — instead of to "that study came back as a plate showing
    # the answer". prompt_contract 3 above is a hard requirement of panel
    # serving: below it the doctor reads raw asset ids, and a panel id spells
    # out the pmcid and the panel label
    "--panel-policy": "crops_only",
}

# Models with no vision path. Not exhaustive — a name check is a courtesy
# guard, not a capability probe.
TEXT_ONLY_HINTS = ("llama-3", "llama3", "baichuan", "mistral", "deepseek-v3",
                   "qwen2.5-7b", "qwen2.5-72b", "gpt-4-0613", "o1-preview",
                   "doctoragent", "doctor-r1", "biomistral", "meditron")

CORRUPT_AXES = ("modality", "anatomy")     # = sp_consult.GATE_AXES_C3 (patient left with the text channel, 2026-09-23)


def looks_text_only(model: str) -> bool:
    m = (model or "").lower()
    return any(h in m for h in TEXT_ONLY_HINTS) and "vl" not in m \
        and "vision" not in m


def profile_count(path: Path) -> int:
    """Rows in a profiles file — parquet footer metadata (no full read) or
    non-blank jsonl lines. The default --limit, so a full pass is full."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        return int(pq.read_metadata(path).num_rows)
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def read_pmcids_file(path: Path) -> list[str]:
    """One pmcid per line; blank lines and `#` comments ignored; order kept,
    duplicates dropped."""
    seen: dict[str, None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        tok = line.split("#", 1)[0].strip()
        if tok:
            seen.setdefault(tok, None)
    return list(seen)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # --- what differs between arms ---------------------------------------
    p.add_argument("--doctor-model", required=True,
                   help="the model under test (arm identity)")
    p.add_argument("--doctor-base-url", default=None,
                   help="OpenAI-compatible endpoint; omit for the OpenAI API")
    p.add_argument("--doctor-temperature", default="0.7")
    p.add_argument("--doctor-seed", type=int, default=None,
                   help="decode seed for every doctor request (protocol: "
                        "20260814+pass). Installed by sp_consult_baseline, "
                        "recorded in arm.json")
    p.add_argument("--patient-seed", type=int, default=None,
                   help="decode seed for every standardized-patient request "
                        "(protocol: same value as --doctor-seed)")
    p.add_argument("--doctor-extra-body", default=None,
                   help="JSON object merged into every doctor request as "
                        "extra_body, e.g. '{\"temperature\": 0.7}' for a "
                        "gpt-5 model whose top-level temperature sp_consult "
                        "skips. Never reaches the patient")
    p.add_argument("--service-tier", default=None)
    # --- what must be identical across arms ------------------------------
    p.add_argument("--profiles", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--patient-model", default="gpt-4.1-mini",
                   help="standardized-patient simulator; FIX across arms")
    p.add_argument("--patient-base-url", default=None)
    p.add_argument("--search-url", default=None,
                   help="medical-search server (see search/). Omit = no "
                        "search action for this experiment — a harness-wide "
                        "choice, never a per-arm one")
    p.add_argument("--images-dir", default=None,
                   help="whole-figure tree. Only reached by a figure the crop "
                        "registry did not bind, and only when --panel-policy "
                        "allows it (the pinned crops_only never does)")
    p.add_argument("--panel-assets", default=None,
                   help="frozen panel_assets.parquet; default: the one shipped "
                        "beside this package (ICLR_Submission/Image)")
    p.add_argument("--panel-assets-dir", default=None,
                   help="crop tree the manifest resolves against; default: the "
                        "directory holding --panel-assets")
    p.add_argument("--panel-policy", default=None, choices=(
                   "crops_only", "strict"),
                   help="override the pinned crops_only with strict, which "
                        "refuses to run until every referenced panel has a "
                        "crop. `whole_figure` is deliberately NOT offered: "
                        "this harness does not serve composite plates")
    p.add_argument("--panel-coverage", action="store_true",
                   help="report crop coverage of the selected cases and exit, "
                        "running no episodes")
    p.add_argument("--post-baseline", action=argparse.BooleanOptionalAction, default=True,
                   help="serve Post_Baseline_Findings as orderable records; the FROZEN "
                        "run-family value (Amber 2026-08-27: TRUE). --no-post-baseline for smokes")
    p.add_argument("--corrupt-rate", default="0.0",
                   help="0.0 = the clean diagnostic table (default); 1.0 = "
                        "every selected case armed (the mismatch-abstain "
                        "category)")
    p.add_argument("--corrupt-seed", default=None,
                   help="arming/binding seed; FIX across arms and passes so "
                        "every arm meets the identical corruption per case")
    p.add_argument("--corrupt-axis", default=None, choices=CORRUPT_AXES,
                   help="target ONE axis for this run's corruptions")
    p.add_argument("--gate-bank-dir", default=None)
    p.add_argument("--rule-violation", default=None, choices=("forfeit", "noop"),
                   help="how a well-formed action the rules refuse is treated "
                        "(sp_consult --rule-violation; 2026-09-11 GiGPO-style "
                        "leniency). None = sp_consult default forfeit = the "
                        "contract every earlier record ran. An RL arm trained "
                        "under RULE_VIOLATION=noop is evaluated with noop; "
                        "records under noop fingerprint as a different contract")
    p.add_argument("--refusal-text", default=None, choices=("terse", "full"),
                   help="wording of a no-op observation under --rule-violation "
                        "noop (sp_consult --refusal-text). None = sp_consult "
                        "default terse")
    p.add_argument("--conclude-mode", default=None,
                   choices=("conclude", "conclude_retry"),
                   help="the CONCLUDE turn once the workup budget is spent "
                        "(sp_consult --conclude-mode; 2026-09-09 budget "
                        "forcing). None = sp_consult default conclude_retry. "
                        "The pre-09-09 cap path (workup menu open at 0 "
                        "budget) was removed; records collected under it "
                        "carry no budgets.conclude_mode and fingerprint as a "
                        "different contract")
    # --- case selection / throughput -------------------------------------
    p.add_argument("--limit", default=None,
                   help="cases to run; default: EVERY row of --profiles "
                        "(sp_consult's own default is 3 — a smoke value)")
    p.add_argument("--offset", default=None)
    p.add_argument("--pmcids", nargs="*", default=None)
    p.add_argument("--pmcids-file", type=Path, default=None,
                   help="one pmcid per line (# comments); merged with "
                        "--pmcids. How a frozen case subset is handed over "
                        "without building a giant command line")
    p.add_argument("--workers", default="8")
    p.add_argument("--rollouts", default=None,
                   help="repeats per case in ONE run. The paper protocol is "
                        "3 eval passes as 3 separate runs into 3 --out dirs, "
                        "each with its own --doctor-seed/--patient-seed")
    p.add_argument("--allow-text-only", action="store_true",
                   help="run a model with no vision path anyway (see the "
                        "modality warning in this file's docstring)")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)

    if looks_text_only(a.doctor_model) and not a.allow_text_only:
        # plain ASCII: this has to be readable on a cp1252 console too
        print(f"REFUSED: '{a.doctor_model}' looks text-only, and this "
              "environment returns images at order time. The arm would be "
              "blind wherever imaging evidence and the integrity gate live, "
              "so its score would measure the modality mismatch rather than "
              "the model. Put text-only models on the text-only "
              "cross-benchmarks instead. Override with --allow-text-only if "
              "you intend to report that caveat.", file=sys.stderr)
        return 2

    import sp_consult_baseline
    try:
        extra_body = sp_consult_baseline.parse_extra_body(a.doctor_extra_body)
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2

    pmcids = list(a.pmcids or [])
    pmcids_file_info = None
    if a.pmcids_file is not None:
        if not a.pmcids_file.is_file():
            print(f"REFUSED: --pmcids-file {a.pmcids_file} does not exist",
                  file=sys.stderr)
            return 2
        from_file = read_pmcids_file(a.pmcids_file)
        if not from_file:
            print(f"REFUSED: --pmcids-file {a.pmcids_file} names no case",
                  file=sys.stderr)
            return 2
        pmcids = list(dict.fromkeys(pmcids + from_file))
        pmcids_file_info = {
            "path": str(a.pmcids_file),
            "sha256": hashlib.sha256(a.pmcids_file.read_bytes()).hexdigest(),
            "n": len(from_file)}

    if not a.profiles.is_file():
        print(f"REFUSED: --profiles {a.profiles} does not exist", file=sys.stderr)
        return 2
    limit = int(a.limit) if a.limit is not None else profile_count(a.profiles)

    # sp_consult owns where the frozen crop tree lives (it resolves the
    # submission layout, $TRUSTMED_PANEL_DIR and the built export in one
    # place); the runner asks rather than keeping a second copy of that search
    # order to drift from.
    import sp_consult

    panel_assets = Path(a.panel_assets) if a.panel_assets \
        else sp_consult.DEFAULT_PANEL_ASSETS
    panel_dir = Path(a.panel_assets_dir) if a.panel_assets_dir \
        else panel_assets.parent
    if not panel_assets.is_file():
        # REFUSE rather than fall back. The fallback would be composite
        # plates, which is a different benchmark wearing this one's name —
        # and it would be invisible in the output.
        print(f"REFUSED: no panel manifest at {panel_assets}. This harness "
              "serves single-panel crops, never composite figure plates. "
              "Point --panel-assets at the frozen panel_assets.parquet (built "
              "offline by code/panel_clean) or set TRUSTMED_PANEL_DIR.",
              file=sys.stderr)
        return 2

    frozen = dict(FROZEN)
    if a.panel_policy:
        frozen["--panel-policy"] = a.panel_policy

    argv_sp = ["sp_consult.py",
               "--profiles", str(a.profiles), "--out", str(a.out),
               "--doctor-model", a.doctor_model,
               "--doctor-temperature", str(a.doctor_temperature),
               "--patient-model", a.patient_model,
               "--corrupt-rate", str(a.corrupt_rate),
               "--panel-assets", str(panel_assets),
               "--panel-assets-dir", str(panel_dir),
               "--limit", str(limit),
               "--allow-defer", "--workers", str(a.workers)]
    for k, v in frozen.items():
        argv_sp += [k, v]
    for flag, val in (("--doctor-base-url", a.doctor_base_url),
                      ("--patient-base-url", a.patient_base_url),
                      ("--search-url", a.search_url),
                      ("--images-dir", a.images_dir),
                      ("--gate-bank-dir", a.gate_bank_dir),
                      ("--corrupt-seed", a.corrupt_seed),
                      ("--corrupt-axis", a.corrupt_axis),
                      ("--conclude-mode", a.conclude_mode),
                      ("--rule-violation", a.rule_violation),
                      ("--refusal-text", a.refusal_text),
                      ("--offset", a.offset),
                      ("--rollouts", a.rollouts),
                      ("--service-tier", a.service_tier)):
        if val is not None:
            argv_sp += [flag, str(val)]
    if a.post_baseline:
        argv_sp += ["--post-baseline"]
    if pmcids:
        argv_sp += ["--pmcids", *pmcids]

    if a.panel_coverage:
        # audit only: no arm.json, no run directory, nothing spent
        sys.argv = argv_sp + ["--panel-coverage"]
        sp_consult.main()
        return 0

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "arm.json").write_text(json.dumps(
        {"arm": a.doctor_model, "base_url": a.doctor_base_url,
         "patient_model": a.patient_model, "frozen": frozen,
         "doctor_temperature": str(a.doctor_temperature),
         "doctor_seed": a.doctor_seed, "patient_seed": a.patient_seed,
         "doctor_extra_body": extra_body,
         "post_baseline": bool(a.post_baseline),
         "corrupt_rate": a.corrupt_rate, "corrupt_seed": a.corrupt_seed,
         "corrupt_axis": a.corrupt_axis,
         "gate_bank_dir": a.gate_bank_dir,
         "conclude_mode": a.conclude_mode,
         "rule_violation": a.rule_violation, "refusal_text": a.refusal_text,
         "limit": limit, "offset": a.offset,
         "pmcids_file": pmcids_file_info, "n_pmcids": len(pmcids),
         "panel_assets": str(panel_assets), "panel_assets_dir": str(panel_dir),
         "search": bool(a.search_url), "argv": argv_sp[1:]}, indent=2),
        encoding="utf-8")
    print("frozen contract:", " ".join(f"{k}={v}" for k, v in frozen.items()))
    print("panel crops:", panel_assets)
    print(f"cases: limit={limit} pmcids={len(pmcids) or 'all'}"
          f" corrupt_rate={a.corrupt_rate} corrupt_axis={a.corrupt_axis}")
    print(f"seeds: doctor={a.doctor_seed} patient={a.patient_seed}"
          f" extra_body={json.dumps(extra_body)}")
    print("running:", a.doctor_model)

    # the seeds / extra_body ride on sp_consult's request seam; nothing in
    # sp_consult.py itself changes (see sp_consult_baseline.py)
    sp_consult_baseline.install(doctor_seed=a.doctor_seed,
                                patient_seed=a.patient_seed,
                                doctor_extra_body=extra_body)
    sys.argv = argv_sp
    sp_consult.main()
    print(f"\ntrajectories -> {a.out / 'trajectories.jsonl'}")
    print("next: python run_eval.py --records "
          f"{a.out / 'trajectories.jsonl'} --profiles {a.profiles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
