"""box_corpus_check.py -- runs ON the box: every data file of the public corpus dataset against the copy on disk.

    ssh <box> '/workspace/dlenv/bin/python -' < scripts/box_corpus_check.py

Lists the files of Trustmed-RL/trustmed-medical-retrieval (public: no token) under pubmed/ and wikipedia/ with the
size the dataset gives, and says for each whether the box holds it at that size. Sizes only: the content was checked
against the md5 list of the search package when the corpus was staged (logs/corpus_finish.out, "CORPUS_OK").
"""
import os

from huggingface_hub import HfApi

REPO = "Trustmed-RL/trustmed-medical-retrieval"
ROOT = "/workspace/corpus/local_corpus"

info = HfApi().dataset_info(REPO, files_metadata=True)
count = {"ok": 0, "MISSING": 0, "SIZE DIFFERS": 0}
listed = held = 0
for s in sorted(info.siblings, key=lambda s: s.rfilename):
    if not s.rfilename.startswith(("pubmed/", "wikipedia/")):
        continue
    path = os.path.join(ROOT, s.rfilename)
    have = os.path.getsize(path) if os.path.isfile(path) else None
    state = "MISSING" if have is None else ("ok" if have == s.size else "SIZE DIFFERS")
    count[state] += 1
    listed += s.size or 0
    held += have or 0
    print(f"{state:<13}{(s.size or 0) / 1e9:>8.2f} GB  {s.rfilename}")
print(f"dataset revision {info.sha[:12]}: {sum(count.values())} files, {listed / 1e9:.1f} GB listed, "
      f"{held / 1e9:.1f} GB on the box | ok {count['ok']}, missing {count['MISSING']}, size differs {count['SIZE DIFFERS']}")
