"""Patch 14a — mixed text/image micro-batch gather of `multi_modal_inputs` (no GPU, no verl).

Closes the 08-27 consolidation's M6 gap ("compileall + a 1.3% image rate is not proof a mixed
micro-batch ran"): the exact replacement text that `patch_fork_extra.py` inserts into
`verl/workers/actor/dp_actor.py::_forward_micro_batch` is exec'd here on hand-built micro-batches.

    python tests/test_patch14a_mm_gather.py        # from GRPO/core

Cases:
  1. [text, image, text, image]  -> pixel_values rows == sum of image rows, concatenated in ROW order
  2. [image, text]               -> the old row-0-keyed gather raises KeyError on the text row; new code ok
  3. [text, image]               -> the old gather silently produced {} (dropped the image); new code ok
  4. [text, text]                -> {} (no multimodal kwargs), same as before
  5. keys union: a row missing image_grid_thw does not break the others
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
PATCH = HERE.parent / "verl_integration" / "patch_fork_extra.py"


def _snippet(name: str) -> str:
    """The module-level string constant `name` from patch_fork_extra.py, read via the AST
    (adjacent string literals; nothing executed -- the exec below runs the snippet itself)."""
    tree = ast.parse(PATCH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found in {PATCH}")


def _run(code: str, rows: list[dict]) -> dict:
    """Execute the gather block (dedented to top level) on a fake micro_batch."""
    body = "\n".join(l[8:] if l.startswith("        ") else l for l in code.splitlines())
    ns = {"torch": torch, "micro_batch": {"multi_modal_inputs": rows}, "multi_modal_inputs": {}}
    exec(body, ns)
    return ns["multi_modal_inputs"]


def _img(tag: float, n_patches: int) -> dict:
    return {"pixel_values": torch.full((n_patches, 4), tag), "image_grid_thw": torch.tensor([[1, 2, n_patches // 2]])}


NEW = _snippet("P14A_NEW")
OLD = _snippet("P14A_OLD")
checks = 0


def ok(cond: bool, msg: str) -> None:
    global checks
    assert cond, msg
    checks += 1
    print("  ok:", msg)


# 1. mixed, text first: rows [text, image(3), text, image(5)]
out = _run(NEW, [{}, _img(1.0, 3), {}, _img(2.0, 5)])
ok(set(out) == {"image_grid_thw", "pixel_values"}, "union of keys gathered")
ok(out["pixel_values"].shape == (8, 4), "pixel_values rows == 3 + 5 image patches")
ok(torch.equal(out["pixel_values"][:, 0], torch.tensor([1.0] * 3 + [2.0] * 5)), "concatenated in ROW order (row 1 before row 3)")
ok(out["image_grid_thw"].shape == (2, 3), "one grid row per image row")

# 2. image first, then text: the OLD gather raises KeyError on the text row's {}
try:
    _run(OLD, [_img(1.0, 3), {}])
    raise AssertionError("old gather did not raise")
except KeyError:
    ok(True, "old code: [image, text] raises KeyError (documented failure mode)")
out = _run(NEW, [_img(1.0, 3), {}])
ok(out["pixel_values"].shape == (3, 4), "new code: [image, text] keeps the image")

# 3. text first, then image: the OLD gather silently drops the image
out_old = _run(OLD, [{}, _img(1.0, 3)])
ok(out_old == {}, "old code: [text, image] silently returns {} (images dropped)")
out = _run(NEW, [{}, _img(1.0, 3)])
ok(out["pixel_values"].shape == (3, 4), "new code: [text, image] keeps the image")

# 4. all text
ok(_run(NEW, [{}, {}]) == {}, "all-text micro-batch -> no multimodal kwargs")

# 5. a row carrying only pixel_values still contributes its pixels; grid rows come from the others
out = _run(NEW, [{"pixel_values": torch.full((2, 4), 9.0)}, _img(1.0, 3)])
ok(out["pixel_values"].shape == (5, 4) and out["image_grid_thw"].shape == (1, 3), "per-key union: missing key on one row does not break the gather")

# 6. micro=1 (the validated configuration) is unchanged in behaviour for an image row and a text row
ok(_run(NEW, [_img(1.0, 4)])["pixel_values"].shape == (4, 4), "single image row unchanged")
ok(_run(NEW, [{}]) == {}, "single text row unchanged")

print(f"test_patch14a_mm_gather: {checks} checks passed")
sys.exit(0)
