#!/usr/bin/env python3
"""Smoke test: is the local medical corpus search working?

Hits a running medical_search server (serve_search.sh) and checks the three
things an RL run depends on:
  GET  /health   -> the server is up and a LOCAL corpus (*_local) is loaded
  POST /retrieve -> a clinical query returns real evidence FROM THE CORPUS
  POST /retrieve with `exclude` -> the pmcid self-exclusion path runs
                    (the env already excludes each case's own pmcid — no leakage)

Exit 0 = search works (safe to turn SEARCH_URL on for RL). Exit 1 = server down,
corpus empty, or no evidence returned. Stdlib only.

    python smoke_search.py --url http://127.0.0.1:8130
"""
from __future__ import annotations

import argparse
import json
import urllib.request


def _get(url: str, path: str):
    with urllib.request.urlopen(url + path, timeout=30) as r:
        return json.load(r)


def _post(url: str, path: str, body: dict):
    req = urllib.request.Request(
        url + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://127.0.0.1:8130")
    ap.add_argument("--query", default=("progressive dyspnea with bilateral pulmonary "
                                        "infiltrates and eosinophilia in an immunocompromised adult"))
    ap.add_argument("--exclude-pmcid", default="PMC0000000")
    ap.add_argument("--topk", type=int, default=3)
    a = ap.parse_args()
    ok = True

    # 1. health: server up + a LOCAL corpus loaded
    try:
        h = _get(a.url, "/health")
    except Exception as e:                                    # noqa: BLE001
        print(f"[FAIL] GET /health unreachable: {e}")
        return 1
    srcs = h.get("sources", [])
    local = [s for s in srcs if str(s).endswith("_local")] or list((h.get("local_corpora") or {}).keys())
    status_ok = h.get("status") == "ok"
    print(f"[{'PASS' if status_ok else 'FAIL'}] /health status={h.get('status')} "
          f"reranker={h.get('reranker')} rewriter={h.get('rewriter')} sources={srcs}")
    ok &= status_ok
    if local:
        print(f"[PASS] local corpus loaded: {local}")
    else:
        print("[FAIL] no *_local source / local_corpus — server is not serving a LOCAL corpus")
        ok = False

    # 2. retrieve: a clinical query returns evidence from the corpus
    try:
        r = _post(a.url, "/retrieve",
                  {"queries": [a.query], "topk": a.topk, "return_text": True, "rewrite": True})
    except Exception as e:                                    # noqa: BLE001
        print(f"[FAIL] POST /retrieve: {e}")
        return 1
    res = (r.get("result") or [{}])[0]
    ev = res.get("evidence") or []
    print(f"[{'PASS' if ev else 'FAIL'}] /retrieve returned {len(ev)} docs "
          f"(errors={res.get('errors') or 'none'})")
    for d in ev[:3]:
        label = d.get("title") or d.get("id") or (str(d)[:80] if not isinstance(d, str) else d[:80])
        print(f"         - {str(label)[:90]}")
    ok &= bool(ev)

    # 3. exclusion path runs (pmcid self-exclusion == the leakage guard)
    try:
        rx = _post(a.url, "/retrieve",
                   {"queries": [a.query], "topk": a.topk,
                    "exclude": [{"pmcids": [a.exclude_pmcid]}], "return_text": False})
        excluded = (rx.get("result") or [{}])[0].get("excluded")
        print(f"[PASS] /retrieve with exclude={a.exclude_pmcid} ran (excluded field={excluded})")
    except Exception as e:                                    # noqa: BLE001
        print(f"[FAIL] exclusion request: {e}")
        ok = False

    print("\nSEARCH: " + ("PASS — local corpus retrieval works" if ok else "FAIL — fix before enabling SEARCH_URL"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
