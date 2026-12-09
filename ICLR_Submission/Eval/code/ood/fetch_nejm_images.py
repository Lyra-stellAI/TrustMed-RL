"""Download the NEJM Image-Challenge figures a converted profile set points at.

    python ood/fetch_nejm_images.py --profiles ../data/ood/nejm_profiles.jsonl \
        --images-dir ../images_ood/nejm

The converter records where each figure WILL be (`images[].local_path`,
relative to the `--images-dir` a run is given) and the URL it comes from
(`images[].url`); this script is the only thing that touches the network. It is
a separate step on purpose: the environment must never fetch during an episode
— a run whose evidence depends on a live third-party host is not reproducible,
and a mid-run 403 would silently turn an imaged case into a text-only one.

RESUMABLE AND VERIFIED. An existing non-empty file is skipped, so a partial
download is finished by re-running. Every response is checked to be an actual
image before it is written (the host answers a rate limit with an HTML page,
which as `<case>.jpg` would reach the doctor as an unreadable attachment and be
served, silently, as "no picture"). `--check` reports coverage and exits
without downloading.

IF THE HOST REFUSES. `csvc.nejm.org` is a public content server, but it rate
limits. `--sleep` spaces the requests out and `--retries` backs off; the script
reports every case it could not fetch and exits non-zero, so a run is never
started against a half-present image tree by accident.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")
# The first bytes of the formats a served figure may arrive in. Checked instead
# of the Content-Type header alone because a rate-limit page is often served as
# `image/jpeg` with HTML in the body.
_MAGIC = ((b"\xff\xd8\xff", "jpeg"), (b"\x89PNG\r\n\x1a\n", "png"),
          (b"GIF87a", "gif"), (b"GIF89a", "gif"),
          (b"RIFF", "webp"), (b"II*\x00", "tiff"), (b"MM\x00*", "tiff"))


def looks_like_image(blob: bytes) -> str | None:
    for magic, kind in _MAGIC:
        if blob.startswith(magic):
            return kind
    return None


def fetch(url: str, timeout: float, retries: int, sleep: float) -> bytes:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA,
                                                       "Accept": "image/*,*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, OSError) as e:  # noqa: PERF203
            last = e
            if attempt < retries:
                # exponential with jitter: a shared host answers a burst with a
                # rate limit, and hammering it turns a slow run into a failed one
                time.sleep(sleep * (2 ** attempt) + random.random())
    raise RuntimeError(str(last))


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--profiles", type=Path, required=True,
                   help="the converted nejm_profiles.jsonl")
    p.add_argument("--images-dir", type=Path, required=True,
                   help="root the `local_path`s are written under; this is the "
                        "directory the run is then given as --images-dir")
    p.add_argument("--check", action="store_true",
                   help="report coverage and exit, downloading nothing")
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--sleep", type=float, default=1.0,
                   help="seconds between requests (default 1.0)")
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args(argv)

    rows = [json.loads(line) for line in
            a.profiles.read_text(encoding="utf-8").splitlines() if line.strip()]
    wanted = [(row["pmcid"], im["url"], a.images_dir / im["local_path"])
              for row in rows for im in (row.get("images") or []) if im.get("url")]
    if a.limit:
        wanted = wanted[: a.limit]

    have = [w for w in wanted if w[2].is_file() and w[2].stat().st_size > 0]
    print(f"{len(have)}/{len(wanted)} figures already under {a.images_dir}")
    if a.check:
        missing = [c for c, _, _ in wanted if not (
            a.images_dir / f"{c}.jpg").is_file()]
        if missing:
            print(f"missing: {len(missing)} — first: {missing[:5]}")
        return 0 if not missing else 1

    a.images_dir.mkdir(parents=True, exist_ok=True)
    failed: list[tuple[str, str]] = []
    fetched = 0
    for i, (case_id, url, dest) in enumerate(wanted, start=1):
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        try:
            blob = fetch(url, a.timeout, a.retries, a.sleep)
        except RuntimeError as e:
            failed.append((case_id, str(e)[:120]))
            continue
        kind = looks_like_image(blob)
        if kind is None:
            # a login wall or a rate-limit page. Written as <case>.jpg it would
            # be served to the doctor as a broken attachment and counted as
            # evidence, which is worse than having no image at all.
            failed.append((case_id, f"not an image ({len(blob)} bytes, "
                                    f"starts {blob[:16]!r})"))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(blob)
        fetched += 1
        if i % 20 == 0 or i == len(wanted):
            print(f"  {i}/{len(wanted)} ({fetched} fetched, {len(failed)} failed)")
        time.sleep(a.sleep)

    print(f"fetched {fetched}, failed {len(failed)}, "
          f"total on disk {sum(1 for _, _, d in wanted if d.is_file())}"
          f"/{len(wanted)}")
    for case_id, why in failed[:20]:
        print(f"  FAILED {case_id}: {why}", file=sys.stderr)
    if failed:
        print("\nRe-run to retry only the missing ones. Do NOT start a run "
              "against a partial tree: sp_consult serves a study whose file is "
              "absent as its written report, so the arm would silently be "
              "scored on fewer images than it says it used.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
