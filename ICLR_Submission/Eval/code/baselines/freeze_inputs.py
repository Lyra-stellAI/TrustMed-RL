"""Freeze the baseline experiment's inputs: one snapshot, one digest list, one date.

    python baselines/freeze_inputs.py --panel-assets ../../Image/panel_assets.parquet [--force]

Copies the three files every arm reads -- the test split (`test.parquet`), the
profiles (`test_profiles.parquet`) and the crop registry (`panel_assets.parquet`)
-- into `<runs>/frozen_inputs/`, and writes beside them:

  SHA256SUMS          `<sha256>  <name>` per file (sha256sum -c compatible)
  FROZEN_AT           the UTC timestamp of the freeze
  frozen_inputs.json  the same digests plus sha1, byte size and row count per
                      file, and the registry's sha1 prefix (its "manifest id")

An existing snapshot is left alone when every file already matches; a snapshot
that differs is REFUSED unless --force, which moves it to
`frozen_inputs.prev_<FROZEN_AT>` first -- a freeze is never silently
overwritten, and the mismatch manifest (build_mismatch_manifest.py) must be
rebuilt against the new registry afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C  # noqa: E402

SCHEMA = "trustmed-baselines/frozen_inputs/v1"
FILES = ("test.parquet", "test_profiles.parquet", "panel_assets.parquet")


def _rows(path: Path) -> int | None:
    try:
        import pyarrow.parquet as pq
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception:  # noqa: BLE001 - a non-parquet or unreadable file has no row count
        return None


def describe(path: Path) -> dict:
    return {"sha256": C.sha256_file(path), "sha1": C.sha1_file(path),
            "bytes": path.stat().st_size, "rows": _rows(path)}


def sums_text(digests: dict[str, str]) -> str:
    return "".join(f"{digests[name]}  {name}\n" for name in FILES)


def verify(out: Path) -> list[str]:
    """Every way the snapshot dir disagrees with its own SHA256SUMS."""
    sums = out / "SHA256SUMS"
    if not sums.is_file():
        return ["SHA256SUMS missing"]
    diffs = []
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        f = out / name.strip()
        if not f.is_file():
            diffs.append(f"{name}: missing")
        elif C.sha256_file(f) != digest:
            diffs.append(f"{name}: sha256 differs from SHA256SUMS")
    return diffs


def freeze(*, test: Path, profiles: Path, panel_assets: Path, out: Path,
           force: bool = False) -> dict:
    sources = {"test.parquet": Path(test), "test_profiles.parquet": Path(profiles),
               "panel_assets.parquet": Path(panel_assets)}
    for name, src in sources.items():
        if not src.is_file():
            raise SystemExit(f"REFUSED: {name} source missing: {src}")
    want = {name: C.sha256_file(src) for name, src in sources.items()}
    if out.exists():
        have = {name: (C.sha256_file(out / name) if (out / name).is_file() else None)
                for name in FILES}
        if have == want and not verify(out):
            return C.read_json(out / "frozen_inputs.json") | {"unchanged": True}
        if not force:
            changed = [n for n in FILES if have[n] != want[n]]
            raise SystemExit(f"REFUSED: {out} already holds a different freeze "
                             f"(changed: {', '.join(changed)}); pass --force to supersede it "
                             "(the previous snapshot is kept as frozen_inputs.prev_<FROZEN_AT>)")
        prev_stamp = ((out / "FROZEN_AT").read_text(encoding="utf-8").strip()
                      if (out / "FROZEN_AT").is_file() else "unknown")
        backup = out.with_name(out.name + ".prev_" + prev_stamp.replace(":", ""))
        shutil.move(str(out), str(backup))
    out.mkdir(parents=True)
    stamp = C.utc_now()
    files = {}
    for name, src in sources.items():
        shutil.copy2(src, out / name)
        files[name] = {"source": str(src), **describe(out / name)}
    record = {"schema": SCHEMA, "frozen_at": stamp, "files": files,
              "panel_assets_registry_id": files["panel_assets.parquet"]["sha1"][:12]}
    (out / "SHA256SUMS").write_text(sums_text({n: files[n]["sha256"] for n in FILES}),
                                    encoding="utf-8")
    (out / "FROZEN_AT").write_text(stamp + "\n", encoding="utf-8")
    C.write_json(out / "frozen_inputs.json", record)
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--test", type=Path, default=C.SPLIT)
    ap.add_argument("--profiles", type=Path, default=C.PROFILES)
    ap.add_argument("--panel-assets", type=Path, required=True,
                    help="the LIVE crop registry to freeze (ICLR_Submission/Image/panel_assets.parquet)")
    ap.add_argument("--out", type=Path, default=C.RUNS / "frozen_inputs")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify", action="store_true", help="only check --out against its SHA256SUMS")
    a = ap.parse_args(argv)
    if a.verify:
        diffs = verify(a.out)
        print("\n".join(diffs) if diffs else f"{a.out}: OK")
        return 1 if diffs else 0
    rec = freeze(test=a.test, profiles=a.profiles, panel_assets=a.panel_assets, out=a.out,
                 force=a.force)
    print(json.dumps({"out": str(a.out), "frozen_at": rec["frozen_at"],
                      "unchanged": rec.get("unchanged", False),
                      "registry_id": rec["panel_assets_registry_id"],
                      "rows": {n: rec["files"][n]["rows"] for n in FILES}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
