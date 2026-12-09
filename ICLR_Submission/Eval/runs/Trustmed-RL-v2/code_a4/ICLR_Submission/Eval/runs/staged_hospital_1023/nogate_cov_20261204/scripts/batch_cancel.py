"""batch_cancel.py <batch id> ... -- cancel OpenAI Batch jobs of this account's key (OPENAI_API_KEY2, this machine only)."""
import sys

from batch_status import key
from openai import OpenAI

client = OpenAI(api_key=key(), timeout=60.0, max_retries=1)
for i in sys.argv[1:]:
    b = client.batches.cancel(i)
    print(b.id, b.status)
