"""Export the public order/result sequence for the illustrative paired visits in the report."""
import json
from collections import Counter

import pandas as pd

from workup_extract import OUT, ar, input_paths, report_info, reward


def trace(ep, chart, source):
    with (reward.DEFAULT_ARCHIVE / source["file"]).open("rb") as f:
        f.seek(ep.byte_offset)
        rec = ar.load_json(f.readline())
    assert rec["meta"]["pmcid"] == ep.case and rec["meta"]["rollout_idx"] == ep.roll
    state, audit = ar.VisitState(rec, chart), Counter()
    actions = []
    for ti, t in enumerate(rec["turns"]):
        if t["phase"] == "gate":
            continue
        before_text, before_img = set(state.written), set(state.pictures)
        state.observe(t, audit)
        j = ti + 1
        while j < len(rec["turns"]) and rec["turns"][j]["phase"] == "gate":
            state.observe(rec["turns"][j], audit)
            j += 1
        state.flush_pictures(audit)
        if t["phase"] != "workup" or t["verb"] not in (*ar.ORDER, "consult_specialist"):
            continue
        new = set()
        for token in state.written.keys() - before_text:
            info = report_info(chart, token, state.written[token])
            if info:
                new.add(info[0])
        actions.append(dict(turn=t["turn"], action=t["verb"], request=t["payload"],
                            new_images=len(state.pictures.keys() - before_img),
                            written=[dict(kind=k, name=n, finding=f) for k, n, f in sorted(new)]))
    return dict(rollout=int(ep.roll), diagnosis=rec["final"]["diagnosis"], archived_score=ep.diagnosis_score,
                test_categories_requested=int(ep.test_items), exam_categories_requested=int(ep.exam_items),
                new_defining=int(ep.new_defining), new_major=int(ep.new_major),
                test_findings=int(ep.new_test_reports), exam_findings=int(ep.new_exam_reports),
                order_and_consult_events=actions)


if __name__ == "__main__":
    stem = "gigpo-1"
    eps = pd.read_parquet(OUT / "features" / f"{stem}-episodes.parquet")
    _, sources = input_paths(stem)
    charts, _, _, _ = reward.load_references(reward.GRPO / "data", reward.DEFAULT_RELEASE, reward.DEFAULT_REPORTS)
    examples = []
    for visit, article, rolls, purpose in [
        (1086, "PMC4144218", (8, 5), "Equal test and exam volume, different acquired defining evidence"),
        (451, "PMC4031972", (0, 1), "Identical written findings, different final diagnoses"),
        (450, "PMC3582937", (6, 8), "Archived diagnostic grading sensitivity")]:
        rows = eps[(eps.visit == visit) & eps.roll.isin(rolls)].sort_values("diagnosis_score", ascending=False)
        assert len(rows) == 2 and set(rows.case) == {article} and set(rows.diagnosis_score) == {0, 1}
        ex = dict(purpose=purpose, stem=stem, visit=visit, case=article, checkpoint=int(rows.checkpoint.iloc[0]),
                  same_exact_written_findings=rows.final_reports_id.nunique() == 1,
                  trajectories=[trace(row, charts[article], sources[row.source]) for row in rows.itertuples()])
        examples.append(ex)
    (OUT / "paired_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False), encoding="utf-8")
