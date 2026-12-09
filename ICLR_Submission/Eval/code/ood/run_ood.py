"""OOD cross-benchmark runner — one model through the SAME harness, no gate, no abstention.

    # text-only benchmark
    python ood/run_ood.py --dataset medqa --doctor-model gpt-4.1-mini \
        --profiles ../data/ood/medqa_profiles.jsonl --out ../runs_ood/medqa/gpt-4.1-mini/pass0 \
        --search-url $SEARCH_URL

    # multimodal benchmark (images must be on disk first — fetch_nejm_images.py)
    python ood/run_ood.py --dataset nejm --doctor-model gpt-4.1-mini \
        --profiles ../data/ood/nejm_profiles.jsonl --out ../runs_ood/nejm/gpt-4.1-mini/pass0 \
        --images-dir ../images_ood/nejm --search-url $SEARCH_URL

WHAT THIS RUNNER IS FOR. The in-distribution table is produced by
`run_baseline.py`, which pins the frozen evaluation contract. These two
benchmarks cannot run under that contract unchanged for one reason: THEY CARRY
NO LABEL for the two things the contract prices beyond diagnosis — no corrupted
evidence (nothing for an integrity gate to catch, no `mismatch` to be right
about) and no unsolvable case (no `out_of_knowledge` to be right about). This
runner is therefore `run_baseline.py` with exactly four lines different, and
it prints all four into `arm.json` so a reader can check that nothing else
moved.

`sp_consult.py` IS NOT MODIFIED. The gate comes off through `ood_env.install()`,
which patches the running process the same way `sp_consult_baseline.install()`
patches the request seam for per-pass seeds — rebind one prompt constant, wrap
`Env.execute`, `Env.validate` and `run_episode`, leave the frozen file alone.
`ood_env.uninstall()` puts every one of them back byte-identically, and
`ood/test_ood.py` proves it. Eval passes still running against the frozen
harness are unaffected: nothing on disk changes.

THE OOD CONTRACT (this file's FROZEN dict), against the baseline's:
    SAME   prompt_version 3, prompt_contract 3, menu_version 2
    SAME   budgets 10 asks / 20 workup turns / 3 searches
    SAME   floors: min_asks 0, min_workup_actions 0
    SAME   eval mode (retries on, never --rl-mode)
    SAME   conclude_mode conclude_retry, rule_violation noop, refusal_text terse
           — the 2026-09-09/11 environment every in-distribution row now runs
           under (budget forcing into a CONCLUDE turn; a rule-refused action is
           an uncharged no-op turn with a terse observation; a FORMAT failure
           still forfeits). run_baseline leaves these to sp_consult's defaults;
           here they are PINNED so a future default flip cannot move the OOD
           table silently. They ride in every record's `budgets` and therefore
           in `baselines.common.contract_fingerprint`.
    SAME   --post-baseline (a no-op here: neither corpus has a treatment
           timeline, so both families see the identical serving surface)
    DIFF   ood_env.install()     no gate turn
           --no-integrity-hint   INTEGRITY_LINE_V3 out of the workup rules —
                                 its own last clause is "...is a mismatch
                                 abstention", and that action is gone
    DIFF   NO --allow-defer      run_baseline passes it; here the abstention
                                 action does not exist. sp_consult's own path:
                                 the defer block renders nothing, the validator
                                 refuses the verb, the workup AND conclude menus
                                 offer final_diagnosis only. `ood_env` refuses
                                 to run a Config with allow_defer=True.
    DIFF   --corrupt-rate 0.0    pinned, not a flag: there is nothing to arm
    DIFF   MTMedDialog only:    ood_env.install(evidence_surface=False) — the
                                 corpus records no examination, no studies, no
                                 figures, so the action set is ask / begin_workup
                                 / search / final_diagnosis: physical_examination
                                 / order_tests / consult_specialist are stripped
                                 from the menu and refused ("<verb> is not
                                 available in this run", an uncharged no-op),
                                 and every prompt is trimmed of their wording
                                 (workup rules, menu Rules sentence, history
                                 terminal lines, used / awaiting lines); stamped
                                 budgets.evidence_surface = "none"
    DIFF   MedQA only:          ood_env.install(consult=False) — the corpus has
                                 examination and test records but no image
                                 study, so consult_specialist can never succeed
                                 (a specialist reads only returned image
                                 studies); it is stripped from the menu and
                                 refused, the awaiting line and the "or
                                 consult" clause go; examination and orders
                                 stay; stamped budgets.stripped_actions =
                                 ["consult_specialist"]
    DIFF   no --panel-assets      neither corpus has a panel-crop registry.
                                  MedQA has no images at all; NEJM ships one
                                  whole figure per case, and it is served whole
                                  (`panel_policy` never fires — the overlay is
                                  simply off). This is stated in every record's
                                  budgets, so the two families' evidence
                                  surfaces are never confused for each other

WHAT IS *NOT* DIFFERENT, and must not become so: the doctor's action set is the
in-distribution one minus abstention. Every menu, every budget, every floor,
every validator and the whole scoring pipeline are the in-distribution ones.
That is the entire point — an OOD number produced by a softer environment
proves nothing about robustness.

ABSTENTION, and why it is gone rather than optional. Every case in both corpora
is SOLVABLE: each carries one correct diagnosis and no case is designed to be
abstained on. There is no unsolvable class and therefore NO GROUND TRUTH for
whether an abstention was right — the corpora simply do not carry that label.
With no label an abstention can never be scored correct, so leaving the action
in offers the policy a move that is always worth 0 and never worth less — a
free exit from a case it might have scored partial credit on. Removing it makes
`fused` and `fused|dx` the same number and the table measures one thing:
diagnostic accuracy when forced to commit. The cost is not symmetric across
arms and is stated: a policy TRAINED with abstention (ours) meets an action set
at eval it never saw in training; an untrained baseline does not. Under the
conclude phase the policy that would have abstained is walked to a
final_diagnosis at the cap (one retry, then the environment synthesizes
"undetermined", scored 0), so nothing is left unscored. Versions 1-5 carried an
`--abstention` switch; it is gone, and `budgets.allow_defer` is False on every
record this runner writes.

SEEDS. Same protocol as the baseline: three passes, pass s decoding with seed
20260814+s for the doctor AND the patient, at --doctor-temperature 0.7, three
separate runs into three --out dirs. Installed by `sp_consult_baseline` on the
request seam and recorded in `arm.json`.

SCORING. `ood/score_ood.py` — the main table's judging pipeline
(baselines/judge_pairs) under a named protocol, default `v2-41mini`
(gpt-4.1-mini under rubric v2 + the mandatory ontology floor). `score_records.gold_of`
reads `diagnosis` from the profile row — these corpora have no Orphanet name,
so the converter leaves `orpha_name` null and the free-text answer is the gold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

# Identical to run_baseline.FROZEN for everything the two tables share. Kept
# as its own literal rather than imported: an OOD arm and a baseline arm are
# different tables, and a shared mutable dict is how one silently starts
# moving the other. `--panel-policy` is deliberately absent (no crop registry
# for these corpora; see the module docstring).
FROZEN = {
    "--prompt-version": "3",
    "--prompt-contract": "3",
    "--menu-version": "2",
    "--max-asks": "10",
    "--max-workup-turns": "20",
    "--max-searches": "3",
    "--min-asks": "0",
    "--min-workup-actions": "0",
    # the 2026-09-09/11 environment, pinned (run_baseline leaves them to the
    # defaults; a default flip must never move this table silently)
    "--conclude-mode": "conclude_retry",
    "--rule-violation": "noop",
    "--refusal-text": "terse",
}
# The flags that carry no value, pinned the same way. `--allow-defer` is NOT
# here and never will be: the abstention action does not exist on this table.
FROZEN_SWITCHES = ("--post-baseline", "--no-integrity-hint")
# Per-corpus workup cap (Amber 2026-09-24 18:04 EDT: "workup cap is 5, ask cap is 10" for MedQA / NEJM; asks stay at the
# FROZEN 10). Overrides
# FROZEN["--max-workup-turns"] when the runner builds the argv; the effective value is what arm.json records and what
# every record carries in budgets.max_workup_turns. The 20-turn runs of 2026-09-12..20 live under runs_ood/; runs under
# this cap go to a separate root (run_arm.sh OOD_OUT), never mixed. The MTMedDialog table of 2026-09-1x was collected at 20.
# MTMedDialog 18:08 EDT: "workup turns should be 3. it has no test to order" (its workup phase is search-only).
# 18:09 EDT: "medqa and nejm should have at most 3 workup turns to order test and then 3 search budget" -> the env
# charges orders and searches to one counter, so max_workup_turns = ORDER_CAP + max_searches (3 + 3) and ood_env caps the
# evidence actions at ORDER_CAP; MTMedDialog (search-only workup) keeps 3.
WORKUP_TURNS = {"medqa": "6", "nejm": "6", "mtmeddialog": "3"}
ORDER_CAP = {"medqa": 3, "nejm": 3, "mtmeddialog": None}
# The extra passes of arms whose pass0 was collected under the 20-turn contract must stay on that contract:
# OOD_LEGACY20=1 restores cap 20 / no order cap (recorded in arm.json as contract_variant).
import os as _os
if _os.environ.get("OOD_LEGACY20") == "1":
    WORKUP_TURNS = {"medqa": "20", "nejm": "20", "mtmeddialog": "20"}
    ORDER_CAP = {"medqa": None, "nejm": None, "mtmeddialog": None}
HARNESS_TAG = "ood_env/2"

DATASETS = ("medqa", "nejm", "mtmeddialog")

# What each corpus can answer decides what stays on the workup menu
# (`ood_env.install`):
#   nejm         the full surface: examination, orders, consults (one figure per case)
#   medqa        examination and orders; NO consult (no image study exists, so a
#                specialist would have nothing to read)
#   mtmeddialog  the interview only: no examination, no orders, no consult
MENU_MODE = {"nejm": dict(evidence_surface=True, consult=True),
             "medqa": dict(evidence_surface=True, consult=False),
             "mtmeddialog": dict(evidence_surface=False, consult=False)}
# `medqa` and `mtmeddialog` are text-only BY CONSTRUCTION, so the vision guard that protects the
# in-distribution table (a blind model scored on imaging evidence measures the
# modality mismatch, not the model) has nothing to protect there — a text-only
# model on a text-only benchmark is exactly the right pairing. It still applies
# to `nejm`, where every case hands over a figure.
TEXT_ONLY_HINTS = ("llama-3", "llama3", "baichuan", "mistral", "deepseek-v3",
                   "qwen2.5-7b", "qwen2.5-72b", "gpt-4-0613", "o1-preview",
                   "doctoragent", "doctor-r1", "biomistral", "meditron")


def looks_text_only(model: str) -> bool:
    m = (model or "").lower()
    return any(h in m for h in TEXT_ONLY_HINTS) and "vl" not in m \
        and "vision" not in m


def case_count(path: Path) -> int:
    """Rows in the converted profiles jsonl — the default --limit, so that a
    full pass is full. `sp_consult.Config.limit` defaults to 3, a smoke value
    that would otherwise turn a benchmark into three cases."""
    with path.open(encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def image_preflight(profiles: Path, images_dir: Path | None) -> tuple[int, int]:
    """(figures referenced, figures actually on disk).

    A MISSING FILE DOES NOT FAIL AN EPISODE — `sp_consult._exam_or_tests`
    quietly releases the study's written report instead — so a half-downloaded
    image tree produces a complete-looking run whose multimodal claim is false.
    Counted before a token is spent, printed, and refused if nothing is there.
    """
    referenced = on_disk = 0
    with profiles.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            for im in (json.loads(line).get("images") or []):
                referenced += 1
                if images_dir is not None and \
                        (images_dir / im["local_path"]).is_file():
                    on_disk += 1
    return referenced, on_disk


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dataset", required=True, choices=DATASETS,
                   help="which cross-benchmark; recorded in arm.json and used "
                        "for the image preflight")
    # --- what differs between arms ---------------------------------------
    p.add_argument("--doctor-model", required=True)
    p.add_argument("--doctor-base-url", default=None)
    p.add_argument("--doctor-temperature", default="0.7")
    p.add_argument("--doctor-seed", type=int, default=None)
    p.add_argument("--patient-seed", type=int, default=None)
    p.add_argument("--doctor-extra-body", default=None)
    p.add_argument("--service-tier", default=None)
    # --- what must be identical across arms ------------------------------
    p.add_argument("--profiles", required=True, type=Path,
                   help="the converted profiles jsonl (ood/agentclinic_convert.py, "
                        "ood/mtmeddialog_convert.py)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--patient-model", default="gpt-4.1-mini")
    p.add_argument("--patient-base-url", default=None)
    p.add_argument("--search-url", default=None,
                   help="medical-search server; a harness-wide choice, never a "
                        "per-arm one. Keep it the same as the in-distribution "
                        "table or the two are not comparable")
    p.add_argument("--images-dir", type=Path, default=None,
                   help="root the NEJM figures were downloaded to "
                        "(ood/fetch_nejm_images.py). Required for --dataset nejm")
    # --- case selection / throughput -------------------------------------
    p.add_argument("--limit", default=None,
                   help="cases to run; default: every row of --profiles")
    p.add_argument("--offset", default=None)
    p.add_argument("--case-ids", nargs="*", default=None,
                   help="run only these case ids (the profile rows' `pmcid`, "
                        "e.g. AC-NEJM-0007)")
    p.add_argument("--workers", default="8")
    p.add_argument("--rollouts", default=None)
    p.add_argument("--allow-text-only", action="store_true")
    p.add_argument("--allow-missing-images", action="store_true",
                   help="run --dataset nejm against an incomplete image tree "
                        "anyway, accepting that those cases are text-only and "
                        "that the arm's multimodal claim is weaker than it looks")
    p.add_argument("--dry-run", action="store_true",
                   help="print the preflight and the sp_consult command line, "
                        "spend nothing")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)

    if not a.profiles.is_file():
        print(f"REFUSED: --profiles {a.profiles} does not exist", file=sys.stderr)
        return 2
    if a.dataset == "nejm" and looks_text_only(a.doctor_model) \
            and not a.allow_text_only:
        print(f"REFUSED: '{a.doctor_model}' looks text-only, and every NEJM "
              "case hands over a figure. Its score would measure the modality "
              "mismatch rather than the model. Use --dataset medqa, which is "
              "text-only by construction, or pass --allow-text-only and report "
              "that caveat.", file=sys.stderr)
        return 2

    import ood_env
    import sp_consult
    import sp_consult_baseline
    try:
        extra_body = sp_consult_baseline.parse_extra_body(a.doctor_extra_body)
    except ValueError as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2

    referenced, on_disk = image_preflight(a.profiles, a.images_dir)
    if a.dataset == "nejm":
        if a.images_dir is None:
            print("REFUSED: --dataset nejm needs --images-dir (the tree "
                  "ood/fetch_nejm_images.py downloaded into). Without it every "
                  "case would run text-only and say nothing about the "
                  "multimodal claim.", file=sys.stderr)
            return 2
        if on_disk < referenced and not a.allow_missing_images:
            print(f"REFUSED: {referenced - on_disk} of {referenced} figures are "
                  f"not under {a.images_dir}. A missing file does NOT fail an "
                  "episode — the study is served as its written report — so "
                  "the run would look complete and quietly be less multimodal "
                  "than it claims. Finish the download (re-run "
                  "ood/fetch_nejm_images.py) or pass --allow-missing-images.",
                  file=sys.stderr)
            return 2

    limit = int(a.limit) if a.limit is not None else case_count(a.profiles)

    argv_sp = ["sp_consult.py",
               "--profiles", str(a.profiles), "--out", str(a.out),
               "--doctor-model", a.doctor_model,
               "--doctor-temperature", str(a.doctor_temperature),
               "--patient-model", a.patient_model,
               # pinned, not exposed: there is no corruption to arm on either
               # corpus, and an armed case with no gate turn would be a
               # guaranteed miss against a policy never offered the action
               "--corrupt-rate", "0.0",
               "--limit", str(limit),
               "--workers", str(a.workers)]
    effective = dict(FROZEN)
    effective["--max-workup-turns"] = WORKUP_TURNS[a.dataset]
    for k, v in effective.items():
        argv_sp += [k, v]
    argv_sp += list(FROZEN_SWITCHES)
    for flag, val in (("--doctor-base-url", a.doctor_base_url),
                      ("--patient-base-url", a.patient_base_url),
                      ("--search-url", a.search_url),
                      ("--images-dir", a.images_dir),
                      ("--offset", a.offset),
                      ("--rollouts", a.rollouts),
                      ("--service-tier", a.service_tier)):
        if val is not None:
            argv_sp += [flag, str(val)]
    if a.case_ids:
        # sp_consult's case filter is spelled --pmcids because that is what the
        # in-distribution corpus's ids are; the ids here are AC-MEDQA-nnnn
        argv_sp += ["--pmcids", *a.case_ids]
    assert "--allow-defer" not in argv_sp, "the abstention action does not exist on this table"

    sp_sha = hashlib.sha256(Path(sp_consult.__file__).read_bytes()).hexdigest()
    mode = MENU_MODE[a.dataset]
    evidence, consult = mode["evidence_surface"], mode["consult"]
    print(f"dataset: {a.dataset}   cases: limit={limit}"
          f" case_ids={len(a.case_ids or []) or 'all'}")
    print("frozen contract:", " ".join(f"{k}={v}" for k, v in effective.items()),
          " ".join(FROZEN_SWITCHES))
    print("abstention: OFF — no --allow-defer; the action is not on any menu "
          "(neither corpus carries an OOK / mismatch label)")
    print("integrity gate: OFF via ood_env.install() — sp_consult.py is not "
          f"modified (sha256 {sp_sha[:12]}); no gate turn; corruption: none")
    print("evidence surface: " + ("full (examination, studies, consults on the menu)" if evidence
          else "NONE — ask / begin_workup / search / final_diagnosis only: physical_examination "
               "/ order_tests / consult_specialist stripped from the menu and refused, their "
               "wording trimmed from every prompt (this corpus records none of them)"))
    print("consult_specialist: " + ("on the menu" if consult and evidence else
          "OFF — stripped from the menu and refused (this corpus has no image "
          "study for a specialist to read)"))
    print(f"figures: {on_disk}/{referenced} on disk"
          + (f" under {a.images_dir}" if a.images_dir else ""))
    print(f"seeds: doctor={a.doctor_seed} patient={a.patient_seed}"
          f" extra_body={json.dumps(extra_body)}")
    if a.dry_run:
        print("\ndry run; would execute:\n  " + " ".join(argv_sp))
        return 0

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "arm.json").write_text(json.dumps(
        {"arm": a.doctor_model, "dataset": a.dataset,
         "base_url": a.doctor_base_url, "patient_model": a.patient_model,
         "frozen": effective, "frozen_switches": list(FROZEN_SWITCHES),
         "workup_cap": WORKUP_TURNS[a.dataset], "order_cap": ORDER_CAP[a.dataset],
         "contract_variant": "legacy20" if _os.environ.get("OOD_LEGACY20") == "1" else "orders3+search3",
         "abstention": False, "harness": HARNESS_TAG,
         "evidence_surface": "full" if evidence else "none",
         "menu_mode": mode,
         "stripped_actions": (list(ood_env.NO_EVIDENCE_VERBS) if not evidence
                              else ["consult_specialist"] if not consult else []),
         "sp_consult_sha256": sp_sha,
         # the four lines that differ from run_baseline.py's contract, named
         # so a reader does not have to diff two files to find them
         "differs_from_baseline": {
             "integrity_gate": "off, via ood_env.install() (sp_consult.py "
                               "unmodified)",
             "abstention": "off: no --allow-defer (run_baseline passes it); "
                           "no OOK / mismatch label exists on these corpora",
             "corrupt_rate": "0.0 (pinned: no corrupted evidence exists)",
             "panel_assets": "none (no panel-crop registry for these corpora; "
                             "NEJM figures are served whole)",
             **({"evidence_surface": "none: ask / begin_workup / search / final_diagnosis "
                                     "only; physical_examination / order_tests / "
                                     "consult_specialist stripped from the menu and refused, "
                                     "their wording trimmed from every prompt (MTMedDialog "
                                     "records no examination, studies or figures)"}
                if not evidence else {}),
             **({"consult_specialist": "off: stripped from the menu and refused "
                                       "(MedQA has no image study; a specialist reads "
                                       "only returned image studies)"}
                if evidence and not consult else {})},
         "doctor_temperature": str(a.doctor_temperature),
         "doctor_seed": a.doctor_seed, "patient_seed": a.patient_seed,
         "doctor_extra_body": extra_body,
         "profiles": str(a.profiles),
         "profiles_sha256": hashlib.sha256(
             a.profiles.read_bytes()).hexdigest(),
         "images_dir": str(a.images_dir) if a.images_dir else None,
         "figures_referenced": referenced, "figures_on_disk": on_disk,
         "limit": limit, "offset": a.offset,
         "n_case_ids": len(a.case_ids or []),
         "search": bool(a.search_url), "argv": argv_sp[1:]}, indent=2),
        encoding="utf-8")
    print("running:", a.doctor_model)

    # the gate comes off HERE, in this process only, and every episode record
    # is stamped `budgets.integrity_gate = False` / `meta.harness = ood_env/2`
    # so an OOD trajectory can never be mistaken for an in-distribution one
    ood_env.install(**mode, order_cap=ORDER_CAP[a.dataset])
    sp_consult_baseline.install(doctor_seed=a.doctor_seed,
                                patient_seed=a.patient_seed,
                                doctor_extra_body=extra_body)
    sys.argv = argv_sp
    sp_consult.main()
    print(f"\ntrajectories -> {a.out / 'trajectories.jsonl'}")
    print("next: python ood/score_ood.py --records "
          f"{a.out / 'trajectories.jsonl'} --profiles {a.profiles}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
