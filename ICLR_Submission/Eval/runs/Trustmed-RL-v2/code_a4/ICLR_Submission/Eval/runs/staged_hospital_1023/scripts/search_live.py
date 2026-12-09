"""search_live.py [--port 8130] [--sources <names>] [--keep <folder>] [--ncbi-key]

The medical-search server (Eval/code/search/medical_search, not edited) on this machine, with no rented box:

    PubMed       live, through NCBI E-utilities
    Wikipedia    live, through its API (the lead section of an article)
    StatPearls   from the StatPearls archive on this disk, when its corpus is built (`statpearls_local`: the
                 chapters cut into paragraphs, BM25 — the package's own local source, without its dense half);
                 live through the NCBI Bookshelf otherwise (`statpearls`)

The live StatPearls source is of no use at present: it reads a chapter's text off its Bookshelf page, and NCBI
answers a program's request for that page with a "Checking your browser - reCAPTCHA" page (2026-12-04: 92
chapters, 92 empty texts), so a StatPearls result is a title and never among the three a search returns.
The corpus is built once from Dataset/statpearls/statpearls.tar.gz (a few minutes, 1.6 GB), into
<keep>/Dataset/local_corpus/statpearls:

    cd Eval/code/search     (PYTHONPATH = that folder)
    python scripts/corpus_build_statpearls.py --tarball <the archive> --root <keep>/Dataset/local_corpus
    python scripts/index_build_bm25.py --corpus statpearls --root <keep>/Dataset/local_corpus

Without --sources the server takes `pubmed,statpearls_local,wikipedia` when that corpus is there, and
`pubmed,statpearls,wikipedia` when not; /health names what it serves.

What comes back is what the sites hold today — not the frozen corpora of the paper's evaluation (PubMed +
StatPearls + textbooks from disk, code/baselines/search_contract.json). Ranking, the three results a search
returns, the rule rewriter and the absent reranker are that contract's.

What this file adds to `python -m medical_search.server`:
  * a question asked again — a replayed turn of a notebook session — gets the answer it got the first time, word
    for word and with no request: every answer is kept in <keep>/answers.jsonl (no end date; delete a line, or the
    file, to have a question asked afresh). The package keeps what each site returned (its own cache, moved under
    <keep> with TRUSTMED_ROOT), which is not enough: a site that did not answer the first time (a Wikipedia
    "429 Too Many Requests" in 1 of 26 questions on 2026-12-04) is asked again and changes the three results.
    An answer in which no source answered is not kept. An answer belongs to the sources it was made with
  * nothing of the sender goes out. The package writes this project's name into the User-Agent and into the
    `tool` field of an NCBI request, and adds NCBI_API_KEY / NCBI_EMAIL when the environment holds them; here
    every request goes out under a plain client name, with no key and no e-mail address (NCBI then allows 3
    requests a second, which one notebook does not reach). `--ncbi-key` sends the environment's NCBI_API_KEY
    (10 a second); the e-mail address is never sent
  * the doctor's question is rewritten per source by rule (no model is called), and there is no reranker —
    whatever MEDICAL_SEARCH_REWRITER / MEDICAL_SEARCH_RERANKER say in the environment
  * a local corpus is opened without the package's dense query encoder (a model download that a corpus with no
    dense index never uses)

The article a case comes from is left out of every answer: the environment sends its id with each search.
Started and stopped from the notebook: stepper.search("up" | "status" | "stop").
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]               # runs/staged_hospital_1023
SEARCH = ROOT.parents[1] / "code" / "search"             # Eval/code/search: holds the medical_search package
CLIENT = "medical-search/1.0"                            # the name every request goes out under
LIVE = "pubmed,statpearls,wikipedia"
WITH_ARCHIVE = "pubmed,statpearls_local,wikipedia"


class PlainClient(urllib.request.BaseHandler):
    """Every request of this process goes out under CLIENT: as its User-Agent, and as the `tool` an NCBI request
    names."""
    handler_order = 100                                  # before the handlers that complete a request (500)

    def http_request(self, req):
        for held in (req.headers, req.unredirected_hdrs):
            for name in [n for n in held if n.lower() == "user-agent"]:
                del held[name]
        req.add_unredirected_header("User-agent", CLIENT)
        parts = urllib.parse.urlsplit(req.full_url)
        query = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
        if any(k == "tool" for k, _ in query):
            query = [(k, CLIENT.split("/")[0] if k == "tool" else v) for k, v in query]
            req.full_url = urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))
        return req

    https_request = http_request


def plain_client() -> None:
    urllib.request.install_opener(urllib.request.build_opener(PlainClient()))


def corpus_root(keep: Path) -> Path:
    return Path(keep) / "Dataset" / "local_corpus"


def built(keep: Path, corpus: str = "statpearls") -> bool:
    """Is the local corpus `corpus` under `keep` built — its manifest there, with a finished BM25 index?"""
    manifest = corpus_root(keep) / corpus / "manifest.json"
    try:
        return "bm25_shards" in json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False


class NoEncoder:
    """Stands where the package's dense query encoder would: it is handed to a local corpus when the corpus is
    opened and used only by a dense index, which the corpora opened here do not have."""
    device = None

    def __call__(self, queries):
        raise RuntimeError("this server opens its local corpora without a dense index")


def keep_answers(app, path: Path, model, sources: str = "") -> None:
    """Put a /retrieve in front of the app's own that answers a request it has answered before with that answer,
    kept in `path` (one JSON line per request). `model` is the request model of the app's /retrieve. A request is
    the same when its questions, the articles left out, the number of results, the rewrite switch and the
    `sources` the server runs with are the same. An answer with a question for which no source answered (no
    evidence, only errors) is passed on and not kept."""
    routes = app.router.routes
    own = next(r.endpoint for r in routes if getattr(r, "path", None) == "/retrieve")
    kept, lock, log = {}, threading.Lock(), logging.getLogger("search_live")
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                kept[row["request"]] = row["answer"]

    def retrieve(request) -> dict:
        asked = request.model_dump() if hasattr(request, "model_dump") else request.dict()
        key = json.dumps({**asked, "sources": sources}, sort_keys=True, ensure_ascii=False)
        with lock:
            if key in kept:
                log.info("KEPT ANSWER queries=%r", asked.get("queries"))
                return kept[key]
        answer = own(request)
        if any(not one.get("evidence") and one.get("errors") for one in answer.get("result") or []):
            return answer
        with lock:
            if key not in kept:
                kept[key] = answer
                path.parent.mkdir(parents=True, exist_ok=True)
                with open(path, "a", encoding="utf-8") as out:
                    out.write(json.dumps({"request": key, "answer": answer}, ensure_ascii=False) + "\n")
            return kept[key]

    retrieve.__annotations__ = {"request": model, "return": dict}      # the classes themselves: FastAPI reads them
    app.post("/retrieve")(retrieve)
    routes.insert(0, routes.pop())                                      # the first route that matches answers


def main() -> None:
    ap = argparse.ArgumentParser(description="medical-search on this machine: PubMed and Wikipedia live, "
                                             "StatPearls from the archive on this disk")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8130)
    ap.add_argument("--sources", default=None, help=f"default: {WITH_ARCHIVE} when the StatPearls corpus is built "
                                                    f"under --keep, {LIVE} when not")
    ap.add_argument("--keep", default=str(ROOT / ".search"), help="the folder the answers, the sites' responses "
                                                                  "and the local corpora are kept in")
    ap.add_argument("--ncbi-key", action="store_true", help="send the environment's NCBI_API_KEY with NCBI requests")
    a = ap.parse_args()
    keep = Path(a.keep)
    sources = a.sources or (WITH_ARCHIVE if built(keep) else LIVE)
    os.environ["TRUSTMED_ROOT"] = str(keep)              # read by the package when it is imported
    os.environ["MEDICAL_SEARCH_LOCAL_ROOT"] = str(corpus_root(keep))
    os.environ["MEDICAL_SEARCH_RERANKER"] = "none"
    os.environ["MEDICAL_SEARCH_REWRITER"] = "rule"       # "llm" would call a paid model for every question
    for name in ("NCBI_EMAIL",) + (() if a.ncbi_key else ("NCBI_API_KEY",)):
        os.environ.pop(name, None)                       # the package reads both at every request
    sys.path.insert(0, str(SEARCH))
    plain_client()
    from medical_search import server
    local = [name for name in sources.split(",") if name.strip().endswith("_local")]
    if local:                                            # before the server opens them itself, with its encoder
        from medical_search.local_corpus import register_local_sources
        opened = register_local_sources(names=[name.strip() for name in local], encoder=NoEncoder())
        missing = sorted({name.strip() for name in local} - set(opened))
        if missing:
            raise SystemExit(f"search_live: no built corpus for {', '.join(missing)} under {corpus_root(keep)} "
                             "(see the top of this file for the two build commands)")
    make_app = server.create_app

    def create_app(*args, **kwargs):
        app = make_app(*args, **kwargs)
        keep_answers(app, keep / "answers.jsonl", server.RetrieveRequest, sources)
        return app

    server.create_app = create_app                       # server.main() builds its one app through this name
    sys.argv = [sys.argv[0], "--host", a.host, "--port", str(a.port), "--sources", sources]
    server.main()


if __name__ == "__main__":
    main()
