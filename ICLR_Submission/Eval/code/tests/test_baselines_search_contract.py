"""baselines/search_contract.py — the pin every eval arm and RL launch shares."""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE.parent / "baselines"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import search_contract as SC   # noqa: E402

PACKAGE = HERE.parent / "search" / "medical_search"


def _contract():
    return SC.load_contract()


def _health(contract, **overrides):
    sc = {k: contract[k] for k in SC.SCALAR_KEYS}
    sc["local"] = {name: dict(v) for name, v in contract["local"].items()}
    sc["reranker_device"] = None
    sc["versions"] = {"python": "3.12"}
    for k, v in overrides.items():
        if k.startswith("local."):
            _, name, field = k.split(".", 2)
            sc["local"][name][field] = v
        else:
            sc[k] = v
    return {"status": "ok", "sources": sc["sources"], "serve_contract": sc}


def test_pinned_contract_is_the_gigpo_serve_set():
    c = _contract()
    assert c["schema"] == SC.SCHEMA
    assert c["sources"] == ["pubmed_local", "statpearls_local", "textbooks_local"]
    assert c["reranker"] == "none" and c["rewriter"] == "rule"
    assert c["bm25_backend"] == "numba" and c["encoder_device"] == "cpu"
    assert c["local"]["pubmed_local"]["rows"] == 29166067
    assert c["local"]["pubmed_local"]["nprobe"] == 512
    assert c["local"]["pubmed_local"]["refine_depth"] == 1000
    for name in ("pubmed_local", "statpearls_local", "textbooks_local"):
        assert c["local"][name]["sort"] == "hybrid_rrf"
        # corpus identity is pinned so the store and a trainer box cannot serve
        # different index artifacts under the same row counts (Codex P1)
        assert len(c["local"][name]["manifest_sha256"]) == 64
    # the client side of the same contract == run_baseline's FROZEN values
    import run_baseline
    assert str(c["client"]["max_searches"]) == run_baseline.FROZEN["--max-searches"]
    assert str(c["client"]["prompt_version"]) == run_baseline.FROZEN["--prompt-version"]
    assert c["client"]["topk"] == 3 and c["client"]["rewrite"] is True


def test_package_sha256_matches_the_server_and_the_pin():
    sys.path.insert(0, str(PACKAGE.parent))
    from medical_search.server import _package_sha256
    ours = SC.package_sha256(PACKAGE)
    assert ours == _package_sha256(PACKAGE), "checker and server must hash identically"
    assert _contract()["package_sha256"] == ours, \
        "medical_search changed: re-pin deliberately (search_contract.py pin) and re-verify the store"


def test_package_sha256_folds_crlf_and_skips_tests(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        (d / "local_corpus").mkdir(parents=True)
        (d / "tests").mkdir()
    (a / "server.py").write_bytes(b"x = 1\ny = 2\n")
    (b / "server.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    (a / "local_corpus" / "s.py").write_bytes(b"z\n")
    (b / "local_corpus" / "s.py").write_bytes(b"z\r\n")
    (a / "tests" / "t.py").write_bytes(b"only in a\n")
    assert SC.package_sha256(a) == SC.package_sha256(b)
    (b / "server.py").write_bytes(b"x = 1\r\ny = 3\r\n")
    assert SC.package_sha256(a) != SC.package_sha256(b)


def test_check_passes_on_a_matching_server():
    c = _contract()
    assert SC.check(_health(c), c) == []


@pytest.mark.parametrize("override, needle", [
    ({"reranker": "medcpt"}, "reranker: expected 'none', got 'medcpt'"),
    ({"sources": ["pubmed_local", "statpearls_local", "wikipedia_local", "textbooks_local"]},
     "sources: expected"),
    ({"bm25_backend": "numpy"}, "bm25_backend"),
    ({"encoder_device": "cuda"}, "encoder_device: expected 'cpu', got 'cuda'"),
    ({"package_sha256": "0" * 64}, "package_sha256"),
    ({"local.pubmed_local.sort": "bm25_only"}, "local.pubmed_local.sort: expected 'hybrid_rrf', got 'bm25_only'"),
    ({"local.pubmed_local.nprobe": 128}, "local.pubmed_local.nprobe: expected 512, got 128"),
    ({"local.pubmed_local.manifest_sha256": "f" * 64}, "local.pubmed_local.manifest_sha256"),
    ({"local.textbooks_local.rows": 1}, "local.textbooks_local.rows"),
])
def test_check_names_every_mismatch(override, needle):
    c = _contract()
    diffs = SC.check(_health(c, **override), c)
    assert len(diffs) == 1 and needle in diffs[0], diffs


def test_check_flags_a_corpus_not_served_and_a_bad_status():
    c = _contract()
    h = _health(c)
    del h["serve_contract"]["local"]["textbooks_local"]
    assert SC.check(h, c) == ["local.textbooks_local: not served"]
    h = _health(c)
    h["status"] = "loading"
    assert any(d.startswith("status:") for d in SC.check(h, c))


def test_check_flags_a_server_that_predates_serve_contract():
    c = _contract()
    diffs = SC.check({"status": "ok", "sources": c["sources"]}, c)
    assert len(diffs) == 1 and "predates" in diffs[0]


def test_cli_check_and_pin(tmp_path, monkeypatch, capsys):
    c = _contract()
    monkeypatch.setattr(SC, "fetch_health", lambda url, timeout=15.0: _health(c))
    assert SC.main(["check", "--url", "http://x:1"]) == 0
    assert "search contract OK" in capsys.readouterr().out
    monkeypatch.setattr(SC, "fetch_health", lambda url, timeout=15.0: _health(c, reranker="medcpt"))
    assert SC.main(["check", "--url", "http://x:1", "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False and out["diffs"] == ["reranker: expected 'none', got 'medcpt'"]

    def boom(url, timeout=15.0):
        raise OSError("refused")
    monkeypatch.setattr(SC, "fetch_health", boom)
    assert SC.main(["check", "--url", "http://x:1"]) == 1

    # pin rewrites only package_sha256, from a package dir
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "server.py").write_bytes(b"x = 1\n")
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(c), encoding="utf-8")
    assert SC.main(["pin", "--package", str(pkg), "--contract", str(path)]) == 0
    pinned = json.loads(path.read_text(encoding="utf-8"))
    assert pinned["package_sha256"] == SC.package_sha256(pkg)
    assert pinned["sources"] == c["sources"]
