"""extract_prompt.py <session transcript .jsonl>

Writes ../prompts/Initial_Workup_PROMPT.txt: the text between the triple quotes of
`Initial_Workup_PROMPT = \"\"\"...\"\"\"` in the user's own message of 2026-12-04, taken from the session
transcript character for character (nothing is retyped). Prints what it found and how the text compares with the
prompt texts already on disk.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                   # nogate_cov_20261204
RUN = ROOT.parent                                    # runs/staged_hospital_1023
OUT = ROOT / "prompts" / "Initial_Workup_PROMPT.txt"
MARK = 'Initial_Workup_PROMPT = """'


def texts(content):
    if isinstance(content, str):
        yield content
    elif isinstance(content, list):
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text" and isinstance(block.get("text"), str):
                yield block["text"]


def main() -> int:
    found = []
    with open(sys.argv[1], encoding="utf-8") as fh:
        for line in fh:                              # the file object, never splitlines (U+2028 inside JSON strings)
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("type") != "user":
                continue
            for t in texts((row.get("message") or {}).get("content")):
                if MARK in t and "This session is being continued" not in t:
                    found.append((row.get("timestamp"), t))
    if not found:
        print("no user message holds", MARK)
        return 1
    stamp, message = found[0]
    body = message.split(MARK, 1)[1]
    end = body.index('"""')
    text, after = body[:end], body[end + 3:]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="")
    print(f"messages with the prompt: {len(found)}; taken: the first, sent {stamp}")
    print(f"written {OUT}  {len(text)} chars  sha256 {hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}")
    print("first 60 chars:", repr(text[:60]))
    print("last 60 chars :", repr(text[-60:]))
    print("the user's words after the prompt:", repr(after.strip()[:400]))

    others = {"all_count.txt (12-02 experiment)": RUN / "cat_workup_20261202" / "prompts" / "all_count.txt",
              "CATEGORY_PROMPT_search.txt (12-04)": RUN.parents[3] / "analysis" / "sft_order_cap_20261203" / "prompts" / "CATEGORY_PROMPT_search.txt"}
    nb = RUN / "notebooks" / "tune_category_only.ipynb"
    if nb.is_file():
        for cell in json.loads(nb.read_text(encoding="utf-8")).get("cells", []):
            src = "".join(cell.get("source") or [])
            if cell.get("cell_type") == "code" and 'CATEGORY_PROMPT = """' in src:
                cellbody = src.split('CATEGORY_PROMPT = """', 1)[1]
                others["notebook cell CATEGORY_PROMPT (as saved now)"] = cellbody[:cellbody.index('"""')]
                break
    for name, other in others.items():
        if isinstance(other, Path):
            if not other.is_file():
                print(f"-- {name}: file not found")
                continue
            other = other.read_text(encoding="utf-8")
        a, b = other.strip("\n").split("\n"), text.strip("\n").split("\n")
        diff = [d for d in difflib.unified_diff(a, b, "on disk", "pasted", lineterm="", n=0) if not d.startswith(("---", "+++", "@@"))]
        print(f"-- {name}: {len(other)} chars; lines only on disk {sum(d.startswith('-') for d in diff)}, only in the paste {sum(d.startswith('+') for d in diff)}")
        for d in diff[:40]:
            print("   ", d[:230])
    return 0


if __name__ == "__main__":
    sys.exit(main())
