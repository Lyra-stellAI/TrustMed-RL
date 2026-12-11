#!/usr/bin/env python3
"""Prompt-budget deny list: cases whose six largest served figures cannot fit ONE gate prompt.

Why (2026-09-12). A gate turn carries up to DELIVER_CHUNK (6) figures of one order and no
conversation history; Qwen3-VL spends one token per 32x32 px patch (patch 16 x merge 2) and the
ckpt's preprocessor never downscales below 16.7M px, so six composite plates of ~1.8k x 2.1k px are
~21.6k image tokens before any text. Case PMC6013965 did exactly that at step 20 of both seed2 arms
(`sequence_length=21690 is larger than max_length=15360`, truncation=error by design). 10 of the
4,448 rl_train cases can exceed 12,000 image tokens in one gate; no val pool has one. Amber
2026-09-12 19:02: "drop these from data as well".

One-off data fix (writes the deny list, filters the pool in place, keeps a .bak next to it):

    python3 tools/prompt_budget_deny.py --assets data/panel_assets.parquet --budget 12000 \
        --write-deny data/prompt_overflow_deny_v1.jsonl --filter data/rl_train.jsonl \
        --expect-clean data/rl_val.jsonl data/rl_val_extended.jsonl

Launcher preflight (run_rl.sh; exit 1 when a denied case is in any given pool):

    python3 tools/prompt_budget_deny.py --deny data/prompt_overflow_deny_v1.jsonl --check "$POOL" "$VAL_POOL"

Token estimate per asset: round(w/32) x round(h/32) from the manifest bbox (crops are served at
native size; the whole-plate rows carry the full figure's bbox). Per case, the sum of its six
largest assets is the upper bound of one gate prompt's image tokens (the gate shows only the
figures of the studies the policy ordered).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PX_PER_TOKEN = 32          # Qwen3-VL: patch_size 16 x merge_size 2
FIGURES_PER_GATE = 6       # DELIVER_CHUNK / max_images_per_turn (vLLM --limit-mm-per-prompt)


def asset_tokens(w: float, h: float) -> int:
    """Vision tokens of one served image (smart_resize rounds each side to a multiple of 32)."""
    return max(1, int(round(w / PX_PER_TOKEN))) * max(1, int(round(h / PX_PER_TOKEN)))


def _bbox_wh(b) -> tuple[float, float]:
    b = json.loads(b) if isinstance(b, str) else list(b)
    return float(b[2]) - float(b[0]), float(b[3]) - float(b[1])


def case_budgets(assets_path: Path) -> dict[str, dict]:
    """pmcid -> {top6, n_assets, biggest_wh, kinds} from the served-assets manifest."""
    import pandas as pd
    df = pd.read_parquet(assets_path, columns=["image_id", "panel_asset_id", "bbox", "serving_kind"])
    out: dict[str, dict] = {}
    rows: dict[str, list[tuple[int, int, int, str]]] = {}
    for image_id, bbox, kind in zip(df["image_id"], df["bbox"], df["serving_kind"]):
        w, h = _bbox_wh(bbox)
        pmcid = str(image_id).split("_img_")[0]
        rows.setdefault(pmcid, []).append((asset_tokens(w, h), int(w), int(h), str(kind)))
    for pmcid, lst in rows.items():
        lst.sort(reverse=True)
        top = lst[:FIGURES_PER_GATE]
        big = max(lst, key=lambda t: t[1] * t[2])
        out[pmcid] = {"pmcid": pmcid, "top6_img_tokens": int(sum(t[0] for t in top)),
                      "n_assets": len(lst), "biggest_wh": [big[1], big[2]],
                      "kinds": sorted({t[3] for t in lst})}
    return out


def pool_pmcid(row: dict) -> str | None:
    v = row.get("pmcid") or (row.get("env_kwargs") or {}).get("pmcid")
    return str(v) if v else None


def read_pool(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def read_pool_lines(path: Path) -> list[bytes]:
    """The pool's rows as the exact bytes they are stored in (kept rows are never re-serialised)."""
    return [ln for ln in path.read_bytes().split(b"\n") if ln.strip()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_deny(path: Path) -> dict[str, dict]:
    return {r["pmcid"]: r for r in read_pool(path)}


def offenders(pool: Path, deny: dict[str, dict]) -> list[str]:
    return [p for p in (pool_pmcid(r) for r in read_pool(pool)) if p and p in deny]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--assets", type=Path, help="panel_assets.parquet (bbox + serving_kind per served asset)")
    ap.add_argument("--budget", type=int, default=12000,
                    help="deny a case when its six largest assets sum to MORE than this many image tokens")
    ap.add_argument("--write-deny", type=Path, help="write the deny list (jsonl: pmcid, top6_img_tokens, ...)")
    ap.add_argument("--deny", type=Path, help="an existing deny list (for --check / --filter without --assets)")
    ap.add_argument("--filter", type=Path, nargs="*", default=[], help="pools to filter IN PLACE (a .pre_prompt_deny.bak is kept)")
    ap.add_argument("--expect-clean", type=Path, nargs="*", default=[], help="pools that must contain no denied case (exit 1 otherwise)")
    ap.add_argument("--check", type=Path, nargs="*", default=[], help="preflight: exit 1 if any denied case is in these pools")
    a = ap.parse_args()

    deny: dict[str, dict] = {}
    if a.assets:
        budgets = case_budgets(a.assets)
        deny = {p: b for p, b in budgets.items() if b["top6_img_tokens"] > a.budget}
        print(f"[prompt_budget_deny] {a.assets}: {len(budgets)} cases with served assets; "
              f"{len(deny)} exceed {a.budget} image tokens in one {FIGURES_PER_GATE}-figure gate")
        for p, b in sorted(deny.items(), key=lambda kv: -kv[1]["top6_img_tokens"]):
            print(f"    {p}: top6 {b['top6_img_tokens']:>6d} | assets {b['n_assets']:>2d} | biggest {b['biggest_wh'][0]}x{b['biggest_wh'][1]} | {','.join(b['kinds'])}")
        if a.write_deny:
            a.write_deny.parent.mkdir(parents=True, exist_ok=True)
            tmp = a.write_deny.with_suffix(a.write_deny.suffix + ".tmp")
            with tmp.open("w", encoding="utf-8", newline="\n") as f:       # LF on every platform
                for p, b in sorted(deny.items(), key=lambda kv: -kv[1]["top6_img_tokens"]):
                    f.write(json.dumps({**b, "budget": a.budget, "figures_per_gate": FIGURES_PER_GATE,
                                        "px_per_token": PX_PER_TOKEN}) + "\n")
            os.replace(tmp, a.write_deny)
            print(f"[prompt_budget_deny] wrote {a.write_deny} ({len(deny)} cases, sha256 {sha256(a.write_deny)[:12]})")
    elif a.deny:
        deny = load_deny(a.deny)
    else:
        print("FATAL: give --assets (build the list) or --deny (use an existing list)")
        return 2
    if not deny and (a.filter or a.check or a.expect_clean):
        print("[prompt_budget_deny] deny list is empty: nothing to filter or check")

    rc = 0
    for pool in a.filter:
        lines = read_pool_lines(pool)                 # kept rows stay byte-identical (no re-serialisation, LF only)
        ids = [pool_pmcid(json.loads(ln)) for ln in lines]
        keep = [ln for ln, p in zip(lines, ids) if p not in deny]
        dropped = [p for p in ids if p in deny]
        before = sha256(pool)
        if not dropped:
            print(f"[prompt_budget_deny] {pool}: {len(lines)} rows, nothing to drop (sha256 {before[:12]})")
            continue
        bak = pool.with_name(pool.name + ".pre_prompt_deny.bak")
        if not bak.exists():
            bak.write_bytes(pool.read_bytes())
        tmp = pool.with_suffix(pool.suffix + ".tmp")
        tmp.write_bytes(b"\n".join(keep) + b"\n")
        os.replace(tmp, pool)
        print(f"[prompt_budget_deny] {pool}: {len(lines)} -> {len(keep)} rows, dropped {len(dropped)} {sorted(dropped)}; "
              f"sha256 {before[:12]} -> {sha256(pool)[:12]}; backup {bak.name}")
    for pool in list(a.expect_clean) + list(a.check):
        bad = offenders(pool, deny)
        if bad:
            print(f"FATAL {pool}: {len(bad)} denied case(s) present: {sorted(set(bad))} "
                  f"(a gate prompt of one of them can exceed MAX_PROMPT_LEN; filter the pool with --filter)")
            rc = 1
        else:
            print(f"[prompt_budget_deny] {pool}: clean")
    return rc


if __name__ == "__main__":
    sys.exit(main())
