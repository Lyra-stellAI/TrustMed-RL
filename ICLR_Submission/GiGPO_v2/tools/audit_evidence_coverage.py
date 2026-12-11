"""Verify v7 source stages and count reward routes on the released patient Parquets."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import pyarrow.parquet as pq

from build_scoped_evidence import stage_inventory
from materialize_parquet import materialize
from prepare_a4_training import rows

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
import a4_case_environment
import key_evidence


def audit(release, source):
    data = source / "a4_training"
    bank = {r["case_id"]: r for r in rows(data / "key_evidence_v7.jsonl")}
    runtime = a4_case_environment.load(data / "runtime", data / "catalog.json", "gigpo_v2_fixed")
    cfg = runtime.core.Config(
        profiles=data / "profiles.jsonl", out=source, integrity_check=False, rl_mode=True,
        rule_violation="format_only", prompt_version=3, prompt_contract=3, anchor_mode="v8_nocheck",
        corrupt_rate=0, panel_policy="crops_only", images_dir=source / "media",
        panel_assets=source / "sources/panel_assets.parquet", panel_assets_dir=source / "media")
    report = {}
    for split in ("train", "val", "val_extended"):
        routes = Counter()
        columns = ["case_id", "source_pmcid", "profile", "a4_profile"]
        for batch in pq.ParquetFile(release / f"{split}.parquet").iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                cid = row["case_id"]
                rubric = bank.pop(cid, None)
                if rubric:
                    stages = {k: json.loads(v) for k, v in row["profile"]["Case_Profile"].items() if v}
                    allowed = stage_inventory({"Case_Profile": stages})
                    if (rubric["source_pmcid"] != row["source_pmcid"]
                            or rubric["inventory_scope"] != key_evidence.INVENTORY_SCOPE
                            or any(not e["source_ids"] or not set(e["source_ids"]) <= allowed.keys()
                                   for e in rubric["evidence"].values())):
                        raise ValueError(f"Wrong patient or out-of-inventory evidence in {cid}")
                ep = runtime.core.parse_profile(json.loads(row["a4_profile"]), cfg)
                env = runtime.core.Env(cfg, ep)
                env.public_policy = runtime.policy_factory()
                records, _ = env.reward_chart(through_etiology=True)
                m = key_evidence.measure_chart(rubric, cid, records, set(), ep.fact_index, set(), version=7)
                images = sum(bool(r.asset_id) for r in ep.records)
                m = key_evidence.complete_measurement(m, {"records_expected": images})
                routes[m["coverage_source"]] += 1
        report[split] = dict(routes)
    if bank:
        raise ValueError("Evidence references remain outside the published patient splits")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "trustmed/gigpo-v2"
    parser.add_argument("--cache-dir", type=Path, default=os.environ.get("GIGPO_V2_CACHE_DIR", cache))
    args = parser.parse_args()
    print(json.dumps(audit(args.release, materialize(args.release, args.cache_dir)), indent=2))
