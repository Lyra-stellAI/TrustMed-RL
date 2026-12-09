"""batch_status.py [batch id ...] -- the state of OpenAI Batch jobs (default: the last 8 of this account's key).

Uses OPENAI_API_KEY2 of the root .env, on this machine only. Prints status, request counts and timings; never the key.
"""
import datetime
import sys
from pathlib import Path

from openai import OpenAI

REPO = Path(__file__).resolve().parents[6]


def key() -> str:
    for line in (REPO / ".env").read_text(encoding="utf-8").split("\n"):
        if line.startswith("OPENAI_API_KEY2="):
            return line.split("=", 1)[1].strip().strip("\"'")
    sys.exit("no OPENAI_API_KEY2 in the root .env")


def when(ts) -> str:
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%H:%M:%SZ") if ts else "-"


def main() -> int:
    client = OpenAI(api_key=key(), timeout=60.0, max_retries=1)
    jobs = [client.batches.retrieve(i) for i in sys.argv[1:]] if sys.argv[1:] else list(client.batches.list(limit=8).data)
    for b in jobs:
        c = b.request_counts
        print(f"{b.id}  {b.status:<12} total {c.total if c else '?'} done {c.completed if c else '?'} failed "
              f"{c.failed if c else '?'}  created {when(b.created_at)} in_progress {when(b.in_progress_at)} "
              f"completed {when(b.completed_at)}  endpoint {b.endpoint}"
              + (f"  errors: {str(b.errors)[:300]}" if b.errors else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
