"""baselines/freeze_inputs.py — the input snapshot every arm is pinned to."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import common as C            # noqa: E402
import freeze_inputs as FZ    # noqa: E402


def _inputs(tmp_path, n_rows=3):
    src = tmp_path / "src"
    src.mkdir()
    pd.DataFrame({"pmcid": [f"PMC{i}" for i in range(n_rows)]}).to_parquet(src / "test.parquet")
    pd.DataFrame({"pmcid": [f"PMC{i}" for i in range(n_rows)], "orpha_name": ["x"] * n_rows}
                 ).to_parquet(src / "test_profiles.parquet")
    pd.DataFrame({"image_id": ["PMC0_img_1"], "panel_id": ["a"]}).to_parquet(src / "panel_assets.parquet")
    return src


def test_freeze_writes_sums_stamp_and_record(tmp_path):
    src = _inputs(tmp_path)
    out = tmp_path / "frozen"
    rec = FZ.freeze(test=src / "test.parquet", profiles=src / "test_profiles.parquet",
                    panel_assets=src / "panel_assets.parquet", out=out)
    assert rec["schema"] == FZ.SCHEMA and set(rec["files"]) == set(FZ.FILES)
    assert rec["files"]["test.parquet"]["rows"] == 3
    assert rec["panel_assets_registry_id"] == C.sha1_file(out / "panel_assets.parquet")[:12]
    sums = (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert sums == [f"{C.sha256_file(out / n)}  {n}" for n in FZ.FILES]
    assert (out / "FROZEN_AT").read_text(encoding="utf-8").strip() == rec["frozen_at"]
    assert json.loads((out / "frozen_inputs.json").read_text(encoding="utf-8")) == rec
    assert FZ.verify(out) == []
    # idempotent: same inputs -> unchanged, nothing rewritten
    again = FZ.freeze(test=src / "test.parquet", profiles=src / "test_profiles.parquet",
                      panel_assets=src / "panel_assets.parquet", out=out)
    assert again["unchanged"] is True and again["frozen_at"] == rec["frozen_at"]


def test_freeze_refuses_to_overwrite_without_force_and_keeps_the_previous(tmp_path):
    src = _inputs(tmp_path)
    out = tmp_path / "frozen"
    first = FZ.freeze(test=src / "test.parquet", profiles=src / "test_profiles.parquet",
                      panel_assets=src / "panel_assets.parquet", out=out)
    # the live registry grows (the 2026-08-27 case: 28,811 -> 81,411 rows)
    pd.DataFrame({"image_id": ["PMC0_img_1", "PMC1_img_1"], "panel_id": ["a", "b"]}
                 ).to_parquet(src / "panel_assets.parquet")
    with pytest.raises(SystemExit, match="different freeze.*panel_assets.parquet"):
        FZ.freeze(test=src / "test.parquet", profiles=src / "test_profiles.parquet",
                  panel_assets=src / "panel_assets.parquet", out=out)
    second = FZ.freeze(test=src / "test.parquet", profiles=src / "test_profiles.parquet",
                       panel_assets=src / "panel_assets.parquet", out=out, force=True)
    assert second["files"]["panel_assets.parquet"]["rows"] == 2
    backups = list(tmp_path.glob("frozen.prev_*"))
    assert len(backups) == 1 and FZ.verify(backups[0]) == []
    assert json.loads((backups[0] / "frozen_inputs.json").read_text(encoding="utf-8")) == first


def test_verify_flags_tampering_and_cli(tmp_path, capsys):
    src = _inputs(tmp_path)
    out = tmp_path / "frozen"
    rc = FZ.main(["--test", str(src / "test.parquet"), "--profiles", str(src / "test_profiles.parquet"),
                  "--panel-assets", str(src / "panel_assets.parquet"), "--out", str(out)])
    assert rc == 0 and json.loads(capsys.readouterr().out)["rows"]["test.parquet"] == 3
    (out / "test.parquet").write_bytes(b"tampered")
    assert FZ.verify(out) == ["test.parquet: sha256 differs from SHA256SUMS"]
    assert FZ.main(["--panel-assets", "x", "--out", str(out), "--verify"]) == 1
