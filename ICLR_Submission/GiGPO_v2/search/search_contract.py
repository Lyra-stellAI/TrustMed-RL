"""The search-tool contract every eval arm and every RL launch must be served under.

Amber 2026-08-27: the search used in the baseline experiment must be EXACTLY
the search used in GiGPO. "Exactly" is a list of facts the server reports on
``GET /health`` under ``serve_contract`` (medical_search.server):

  * ``sources``        the corpora, in fan-out order
  * ``reranker``       none (the frozen serve config; determinism verified for it)
  * ``rewriter``       rule (deterministic v6 query rewrite)
  * ``bm25_backend``   numba (cross-backend scores are NOT bit-identical)
  * ``encoder_device`` cpu  (the MedCPT query encoder; GPU floats differ)
  * ``package_sha256`` the digest of the medical_search code that is serving
  * ``local.<name>``   per corpus: ``sort`` (hybrid_rrf, never the silent
                       BM25-only fallback), ``rows``, and for the IVF-PQ
                       corpus the ``nprobe``/``refine_depth`` in effect

``search_contract.json`` beside this file pins them; :func:`check` diffs a live
``/health`` against the pin; ``run_arm.py`` refuses to spend an episode on a
mismatch and records the verdict in every run manifest.

    python search_contract.py check --url http://127.0.0.1:8131
    python search_contract.py pin --package ../search/medical_search   # after a DELIBERATE code change

stdlib only, on purpose: ``GRPO/search/search_contract.py`` is a byte-identical
copy the RL launcher (``run_rl.sh``) and ``use_store.sh`` call the same way.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CONTRACT = HERE / "search_contract.json"
SCHEMA = "trustmed/search_contract/v1"
# the top-level serve_contract fields the pin compares verbatim
SCALAR_KEYS = ("sources", "reranker", "rewriter", "bm25_backend", "encoder_device",
               "package_sha256")


def load_contract(path: Path | None = None) -> dict:
    path = Path(path) if path else DEFAULT_CONTRACT
    contract = json.loads(path.read_text(encoding="utf-8"))
    if contract.get("schema") != SCHEMA:
        raise SystemExit(f"{path}: schema must be {SCHEMA!r}, got {contract.get('schema')!r}")
    return contract


def fetch_health(url: str, timeout: float = 15.0) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/health")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8") or "{}")


def check(health: dict, contract: dict) -> list[str]:
    """Every way the live server differs from the pin, as human-readable lines.
    Empty list == the server serves the contract."""
    diffs: list[str] = []
    if health.get("status") != "ok":
        diffs.append(f"status: expected 'ok', got {health.get('status')!r}")
    sc = health.get("serve_contract")
    if not isinstance(sc, dict):
        diffs.append("serve_contract: missing -- the server predates it; deploy the "
                     "current medical_search package and restart the server")
        return diffs
    for key in SCALAR_KEYS:
        if key in contract and sc.get(key) != contract[key]:
            diffs.append(f"{key}: expected {contract[key]!r}, got {sc.get(key)!r}")
    served = sc.get("local") or {}
    for name, want in (contract.get("local") or {}).items():
        have = served.get(name)
        if not have:
            diffs.append(f"local.{name}: not served")
            continue
        for k, v in want.items():
            if have.get(k) != v:
                diffs.append(f"local.{name}.{k}: expected {v!r}, got {have.get(k)!r}")
    return diffs


def package_sha256(package_dir: Path) -> str:
    """medical_search.server._package_sha256, re-implemented stdlib-only so the
    checker never imports the package it is pinning: every .py under the
    package (tests/ and __pycache__/ excluded), CRLF folded to LF."""
    base = Path(package_dir)
    digest = hashlib.sha256()
    for path in sorted(base.rglob("*.py"), key=lambda p: p.relative_to(base).as_posix()):
        rel = path.relative_to(base)
        if any(part in ("tests", "__pycache__") for part in rel.parts):
            continue
        digest.update(rel.as_posix().encode("utf-8") + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def pin(contract_path: Path, package_dir: Path) -> str:
    """Rewrite ``package_sha256`` in the contract from the vendored package."""
    contract = load_contract(contract_path)
    digest = package_sha256(package_dir)
    contract["package_sha256"] = digest
    Path(contract_path).write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    return digest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="diff a live server's /health against the pin")
    c.add_argument("--url", required=True)
    c.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    c.add_argument("--timeout", type=float, default=15.0)
    c.add_argument("--json", action="store_true", help="print the verdict as JSON")
    p = sub.add_parser("pin", help="re-pin package_sha256 from a vendored package dir")
    p.add_argument("--package", type=Path, required=True)
    p.add_argument("--contract", type=Path, default=DEFAULT_CONTRACT)
    a = ap.parse_args(argv)
    if a.cmd == "pin":
        print(pin(a.contract, a.package))
        return 0
    contract = load_contract(a.contract)
    try:
        health = fetch_health(a.url, a.timeout)
    except Exception as e:  # noqa: BLE001
        print(f"search server {a.url}: /health failed -- {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    diffs = check(health, contract)
    if a.json:
        print(json.dumps({"url": a.url, "contract": str(a.contract), "ok": not diffs,
                          "diffs": diffs, "serve_contract": health.get("serve_contract")}, indent=2))
    elif diffs:
        print("SEARCH CONTRACT MISMATCH at " + a.url + ":\n  " + "\n  ".join(diffs), file=sys.stderr)
    else:
        print(f"search contract OK at {a.url} (sources={contract.get('sources')}, "
              f"reranker={contract.get('reranker')}, package={contract.get('package_sha256', '')[:12]})")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
