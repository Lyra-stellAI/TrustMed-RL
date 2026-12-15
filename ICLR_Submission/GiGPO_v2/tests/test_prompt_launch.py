"""Check the environment selected by the Bash entry points before data or GPU setup."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def launch(tmp_path, entrypoint, **settings):
    bash = shutil.which("bash")
    if os.name == "nt":
        bash = shutil.which("bash.exe", path=str(Path(os.environ["ProgramFiles"]) / "Git/bin"))
    if not bash:
        pytest.skip("Bash required for the GiGPO launchers")
    # train.sh sources TRAIN_CONFIG after it selects the prompt for a fresh run.
    probe = tmp_path / "probe.sh"
    probe.write_bytes(b'echo "selected $ANCHOR_MODE $CASE_ENVIRONMENT $RUN_DIR"\nexit 0\n')
    env = {k: v for k, v in os.environ.items() if k not in {
        "GRPO_HOME", "RESUME_FROM", "RUN_TAG", "CASE_ENVIRONMENT", "PROMPT_MODE",
        "SEED_IDX", "WORKUP_ANCHOR", "HISTORY_ARM", "ANCHOR_MODE",
    }}
    env.update(settings, TRAIN_CONFIG=probe.as_posix(), RUN_DIR=tmp_path.as_posix())
    out = subprocess.run([bash, (ROOT / entrypoint).as_posix(), "--check"], env=env,
                         text=True, capture_output=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return [line.split(maxsplit=3)[1:] for line in out.stdout.splitlines() if line.startswith("selected ")]


def test_all_four_arms_use_adaptive_prompts(tmp_path):
    rows = launch(tmp_path, "anchor_ablation.sh", PROMPT_MODE="fixed")
    assert [(anchor, mode) for anchor, mode, _ in rows] == [
        (f"{workup}_history_{history}", "gigpo_v2_adaptive")
        for workup in ("v8", "v9") for history in ("exact_only", "overlap_2_of_3")
    ]
    assert len({path for _, _, path in rows}) == 4
    assert all("2x2_adaptive_" in path for _, _, path in rows)


def test_single_arm_defaults_to_adaptive_and_allows_fixed(tmp_path):
    assert launch(tmp_path, "train.sh")[0][1] == "gigpo_v2_adaptive"
    assert launch(tmp_path, "train.sh", PROMPT_MODE="fixed")[0][1] == "gigpo_v2_fixed"
