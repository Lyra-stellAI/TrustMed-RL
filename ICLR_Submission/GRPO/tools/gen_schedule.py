"""Clone a curriculum schedule with a new r_ook ramp (the OOK floor lives in the
schedule JSON, not in env -- see launch/train_config.env section 3).

    python tools/gen_schedule.py --base data/schedule_canary20_v3.json \
        --r-ook-start 0.15 --r-ook-end 0.5 --ramp-frac 0.3333 \
        --out data/schedule_canary20_myrun.json [--note "why"]

Constraint checks mirror validate_rewards: end < mismatch_partial 0.65,
start > coverage_floor default 0.10. A schedule for a run without the integrity
check is written with INTEGRITY_CHECK=0 in the shell (the launcher's switch): that
run has no mismatch price for the abstention to stay under, so end < 1.0, a
full-credit diagnosis, at the precision a plan row carries.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "core"))
import curriculum  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--r-ook-start", type=float, default=None)
    ap.add_argument("--r-ook-end", type=float, default=None)
    ap.add_argument("--ramp-frac", type=float, default=None)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    d = json.loads(a.base.read_text(encoding="utf-8"))
    r = dict(d.get("r_ook") or {})
    if a.r_ook_start is not None:
        r["start"] = a.r_ook_start
    if a.r_ook_end is not None:
        r["end"] = a.r_ook_end
    if a.ramp_frac is not None:
        r["ramp_frac"] = a.ramp_frac
    if not 0.10 < r.get("start", 0.15) <= r.get("end", 0.4):
        sys.exit(f"FATAL r_ook start must satisfy coverage_floor(0.10) < start <= end: {r}")
    if curriculum.integrity_check_from_env():
        if not r.get("end", 0.4) < 0.65:
            sys.exit(f"FATAL r_ook end must stay < mismatch_partial 0.65: {r}")
    elif not round(r.get("end", 0.4), curriculum.R_OOK_DECIMALS) < 1.0:
        sys.exit(f"FATAL r_ook end must stay below a full-credit diagnosis, 1.0 (INTEGRITY_CHECK=0): {r}")
    d["r_ook"] = r
    d["comment"] = (d.get("comment", "") + f" | gen_schedule: r_ook={r}" + (f" ({a.note})" if a.note else ""))
    a.out.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"wrote {a.out}: r_ook {r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
