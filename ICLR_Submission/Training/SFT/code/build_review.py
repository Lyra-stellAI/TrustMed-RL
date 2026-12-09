"""Assemble the human review pack for a collected SFT run.

    python -u build_review.py --out results/sft_dryrun3 \
        --profiles <profiles.parquet> [--name "dry run 3"] [--no-traces]

    review/sft_review.jsonl        one record per training turn: the pair the
                                   student would imitate + the verdict that
                                   decided it (`sft_review_view.py` reads this)
    review/all_pairs.jsonl         the same pairs, `export_sft`'s own shape,
                                   no verdict join
    review/all_trajectories.jsonl  every collected record, batches in order
    review/<batch>_trace.html      `gen_prompt_trace` per batch

THIS FILE EXISTS BECAUSE THE PACK WAS HAND-ROLLED (dry run 3, defect 8). Three
runs' review packs were assembled by an ops pass typed into a session, which is
how `sft_review_view.py` came to document a schema nothing produced, and how
three of its `meta` fields shipped null in every pack ever built. Committing the
builder makes the pack reproducible, reviewable and diffable between runs.

READ-ONLY ON THE RUN. Inputs are `<out>/*/trajectories.jsonl` and
`<out>/qc_manifest.json`; everything is written under `--review-dir` (default
`<out>/review`). Nothing here re-judges, re-scores or re-decides anything: the
verdicts come from the QC manifest and the panel block the judges already wrote
into the records. Point `--review-dir` somewhere else and an archived run can be
re-packed without being touched.

PAIRS ARE NOT REBUILT A SECOND WAY. `export_sft.export_episode` is the same
replay QC scanned for leakage and the exporter wrote the training file from, so
a turn's prompt in the review pack is byte-identical to the one that trains —
which is the only reason reading the pack is worth anything. Forfeited turns are
NOT emitted (the exporter's default): a rejected action is not a pair, and the
trace pages show it in full anyway.

HAND-REVIEW EPISODES COME FIRST. `qc_filter.hand_review_flags` marks a kept
episode whose fused score cleared the bar only because the ontology floored it;
those episodes are written to the top of `sft_review.jsonl` so the reader meets
them before the 600 turns they would otherwise be buried in. Everything else
keeps collection order (batch, then the order the run wrote them).

THREE META FIELDS ARE FILLED THAT THE HAND-ROLL LEFT NULL, and one changed
meaning:

  * `outcome_subkind`, `claim_specificity`, `corruption_bound` were read off
    `metrics`, which never carried them; they are computed here from the record
    by the same `score_records` functions QC grades the terminal with.
  * `outcome_kind` is `classify_outcome`'s kind (`dx` / `defer_ook` /
    `defer_mismatch` / ...), the value `qc_manifest.json` carries and the value
    `sft_review_view.py` documents as a QC join. The hand-roll put
    `metrics.outcome` there — the raw terminal verb — which is kept as
    `final_verb` so nothing is lost.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from export_sft import asset_paths_for, export_episode      # noqa: E402
from qc_filter import config_from_budgets                   # noqa: E402
from score_records import gold_of, claim_specificity, classify_outcome  # noqa: E402
from sp_consult import done_key, load_profiles              # noqa: E402

TRACE_SCRIPT = Path(__file__).resolve().parent / "gen_prompt_trace.py"
SCHEMA = "sp_consult/v3"


def batch_dirs(out: Path) -> list[Path]:
    """The collection's batch directories, in name order (B1..B6)."""
    return sorted(p.parent for p in out.glob("*/trajectories.jsonl"))


def load_run(out: Path) -> list[tuple[Path, list[dict]]]:
    """[(batch dir, records)] — the run in the order it was collected."""
    run = []
    for d in batch_dirs(out):
        recs = [json.loads(line) for line
                in (d / "trajectories.jsonl").open(encoding="utf-8")
                if line.strip()]
        run.append((d, [r for r in recs if r.get("schema") == SCHEMA]))
    return run


def verdicts(qc_manifest: Path | None) -> tuple[dict[str, dict], float | None]:
    """{done_key: qc episode} + the keep bar the run was filtered at.

    A missing manifest is not an error: the pack still assembles, every turn
    reads as unjudged, and that is exactly what a pre-QC read-through of a
    fresh collection wants."""
    if not qc_manifest or not qc_manifest.is_file():
        return {}, None
    qc = json.loads(qc_manifest.read_text(encoding="utf-8"))
    return ({e["key"]: e for e in qc.get("episodes") or []},
            qc.get("keep_bar"))


def review_meta(rec: dict, verdict: dict, gt: str, keep_bar: float | None) -> dict:
    """The `meta` block of one review record: QC's verdict + the panel's, joined
    onto the episode the turn came from (see `sft_review_view.py`)."""
    metrics = rec.get("metrics") or {}
    final = rec.get("final") or {}
    corruption = rec.get("corruption") or {}
    panel = metrics.get("panel") or None
    kind, subkind = classify_outcome(rec)
    reasons = verdict.get("reasons")
    return {
        "pmcid": rec["meta"]["pmcid"],
        "batch": verdict.get("batch") or rec["meta"].get("sft_batch"),
        "bucket": verdict.get("bucket") or rec["meta"].get("sft_bucket"),
        "tier": verdict.get("tier") or rec["meta"].get("sft_tier"),
        # `qc_keep` is None, not False, when there is no verdict to join:
        # "the panel never ran" and "the gates rejected it" are different facts
        # and the viewer prints them differently
        "qc_keep": (not reasons) if reasons is not None else None,
        "qc_exclude_reason": ", ".join(reasons) if reasons else None,
        "hand_review": bool(verdict.get("hand_review")),
        "hand_review_reason": verdict.get("hand_review_reason"),
        "keep_bar": keep_bar,
        "fused_t_reward": metrics.get("fused_t_reward"),
        # the viewer's own column name for the same number
        "t_reward": metrics.get("fused_t_reward"),
        "prefusion_t_reward": (panel or {}).get("prefusion_t_reward"),
        "verdict_source": (panel or {}).get("verdict_source"),
        "gt_diagnosis": gt or None,
        "final_answer": metrics.get("final_answer")
                        or final.get("diagnosis") or final.get("reason"),
        "final_verb": metrics.get("outcome"),
        "outcome_kind": kind,
        "outcome_subkind": subkind,
        "claim_specificity": claim_specificity(rec),
        "corruption_kind": corruption.get("kind"),
        "corruption_channel": corruption.get("channel"),
        "corruption_axes": corruption.get("axes"),
        # ARMED is the draw, BOUND is the doctor actually having been handed the
        # corrupted study — the distinction `evidence-blind-dx` turns on
        "corruption_armed": bool(metrics.get("corruption_armed")),
        "corruption_bound": bool(corruption),
        "corruption_exposed": bool(metrics.get("corruption_exposed")),
        "gate_correct": metrics.get("gate_correct"),
        "panel": panel,
    }


def build(out: Path, profiles: Path, review_dir: Path,
          qc_manifest: Path | None = None) -> dict:
    """Write the three jsonl files. -> a summary dict (the traces are separate:
    they shell out per batch and are the slow half of the pack)."""
    rows = {r["pmcid"]: r for r in load_profiles(profiles)}
    by_key, keep_bar = verdicts(qc_manifest)
    review_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    episodes: list[dict] = []          # [{key, records, pairs, meta-per-pair}]
    for d, recs in load_run(out):
        for rec in recs:
            pmcid = rec["meta"]["pmcid"]
            row = rows.get(pmcid)
            if row is None:
                print(f"warning: {pmcid} is not in {profiles.name}, skipped")
                continue
            cfg = config_from_budgets(rec, profiles, d)
            pairs = export_episode(rec, row, cfg,
                                   asset_paths_for(rec, row, cfg))
            verdict = by_key.get(done_key(rec), {})
            meta = review_meta(rec, verdict, gold_of(row), keep_bar)
            records.append(rec)
            episodes.append({"pairs": pairs, "meta": meta,
                             "hand_review": meta["hand_review"]})

    # hand-review first, collection order otherwise (a stable sort keeps it)
    ordered = sorted(episodes, key=lambda e: not e["hand_review"])

    _write(review_dir / "all_trajectories.jsonl", records)
    _write(review_dir / "all_pairs.jsonl",
           [p for e in episodes for p in e["pairs"]])
    _write(review_dir / "sft_review.jsonl",
           [{"prompt": p["prompt"], "response": p["response"],
             "images": p["images"],
             "meta": {**e["meta"], "turn": p["turn"], "phase": p["phase"]}}
            for e in ordered for p in e["pairs"]])

    kept = sum(1 for e in episodes if e["meta"]["qc_keep"])
    flagged = [e["meta"]["pmcid"] for e in episodes if e["hand_review"]]
    return {"episodes": len(episodes), "kept": kept,
            "pairs": sum(len(e["pairs"]) for e in episodes),
            "hand_review": flagged, "keep_bar": keep_bar,
            "judged": bool(by_key), "dir": str(review_dir)}


def _write(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def traces(out: Path, profiles: Path, review_dir: Path, name: str,
           images_root: Path | None = None) -> list[Path]:
    """One `gen_prompt_trace` page per batch. Shelled out rather than imported:
    that script's page build lives in its `main`, and this fix wave does not
    touch it."""
    written = []
    for d in batch_dirs(out):
        dest = review_dir / f"{d.name}_trace.html"
        cmd = [sys.executable, "-u", str(TRACE_SCRIPT),
               "--trajectories", str(d / "trajectories.jsonl"),
               "--profiles", str(profiles),
               "--name", f"{name} — {d.name}", "--out", str(dest)]
        if images_root:
            cmd += ["--images-root", str(images_root)]
        subprocess.run(cmd, check=True)
        written.append(dest)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True,
                    help="collection root (its */trajectories.jsonl and "
                         "qc_manifest.json are READ)")
    ap.add_argument("--profiles", type=Path, required=True)
    ap.add_argument("--review-dir", type=Path, default=None,
                    help="where the pack is written (default <out>/review)")
    ap.add_argument("--qc-manifest", type=Path, default=None,
                    help="default <out>/qc_manifest.json; absent => every turn "
                         "reads as unjudged")
    ap.add_argument("--name", default=None,
                    help="trace page title (default the run directory's name)")
    ap.add_argument("--images-root", type=Path, default=None)
    ap.add_argument("--no-traces", action="store_true",
                    help="the three jsonl files only")
    a = ap.parse_args()

    review_dir = a.review_dir or a.out / "review"
    qc_manifest = a.qc_manifest or a.out / "qc_manifest.json"
    summary = build(a.out, a.profiles, review_dir, qc_manifest)
    # ASCII on the console: a cp1252 terminal raises on the em dash this file's
    # prose is full of, and `sft_review_view` only gets away with it because it
    # reconfigures stdout first
    print(f"{summary['episodes']} episodes, {summary['pairs']} pairs, "
          f"kept {summary['kept']}"
          + ("" if summary["judged"] else " (no qc_manifest.json — unjudged)"))
    if summary["hand_review"]:
        print(f"HAND REVIEW, listed first: {', '.join(summary['hand_review'])}")
    if not a.no_traces:
        traces(a.out, a.profiles, review_dir, a.name or a.out.name,
               a.images_root)
    print(f"-> {review_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
