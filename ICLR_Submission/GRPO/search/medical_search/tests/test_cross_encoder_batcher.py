"""DynamicBatcher unit tests -- torch-free (a fake forward_fn stands in for the
GPU model). Covers correctness, cross-request coalescing, error propagation,
VRAM-bounding chunk semantics, and concurrent no-cross-talk.
"""
import sys
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from medical_search.cross_encoder import DynamicBatcher


def _docs(*texts):
    return [{"title": "", "content": t} for t in texts]


class DynamicBatcherTest(unittest.TestCase):
    def test_scores_one_request_in_order(self):
        # forward returns the length of each doc text -> deterministic, per-pair
        b = DynamicBatcher(lambda pairs: [float(len(t)) for (_q, t) in pairs],
                           max_batch=8, wait_ms=1.0)
        self.assertEqual(b.score("q", _docs("a", "bbb", "cc")), [1.0, 3.0, 2.0])

    def test_empty_documents_returns_empty_without_forward(self):
        calls = []
        b = DynamicBatcher(lambda pairs: calls.append(pairs) or [0.0] * len(pairs),
                           max_batch=8, wait_ms=1.0)
        self.assertEqual(b.score("q", []), [])
        self.assertEqual(calls, [])

    def test_forward_error_propagates_to_caller(self):
        def boom(pairs):
            raise RuntimeError("cuda oom")
        b = DynamicBatcher(boom, max_batch=8, wait_ms=1.0)
        with self.assertRaisesRegex(RuntimeError, "cuda oom"):
            b.score("q", _docs("a", "b"))

    def test_length_mismatch_is_caught_and_raised(self):
        b = DynamicBatcher(lambda pairs: [0.0], max_batch=8, wait_ms=1.0)
        with self.assertRaisesRegex(ValueError, "scores for"):
            b.score("q", _docs("a", "b", "c"))

    def test_single_request_larger_than_max_batch_is_chunked(self):
        seen = []

        def fwd(pairs):
            seen.append(len(pairs))
            return [float(len(t)) for (_q, t) in pairs]

        # forward_fn receives the whole coalesced flat list; the REAL forward
        # chunks internally. Here we assert the batcher passes everything through
        # and the result is correct end-to-end for >max_batch docs.
        b = DynamicBatcher(fwd, max_batch=4, wait_ms=1.0)
        texts = [str(i) * (i + 1) for i in range(10)]
        out = b.score("q", _docs(*texts))
        self.assertEqual(out, [float(i + 1) for i in range(10)])

    def test_concurrent_requests_do_not_cross_talk(self):
        # forward tags each score with the query id so any misrouting is caught.
        def fwd(pairs):
            return [float(int(q)) + 0.001 * len(t) for (q, t) in pairs]

        b = DynamicBatcher(fwd, max_batch=64, wait_ms=20.0)

        def one(i):
            docs = _docs("x", "yy", "zzz")
            got = b.score(str(i), docs)
            return i, got

        with ThreadPoolExecutor(max_workers=16) as ex:
            results = list(ex.map(one, range(32)))
        for i, got in results:
            self.assertEqual(got, [i + 0.001, i + 0.002, i + 0.003])

    def test_cross_request_coalescing_happens(self):
        # Record every forward's batch size; with a wide window and a barrier
        # that releases all submitters together, the worker must fold several
        # requests into one forward -> fewer forwards than requests, and at
        # least one forward wider than a single request (3 pairs).
        batch_sizes = []
        lock = threading.Lock()

        def fwd(pairs):
            with lock:
                batch_sizes.append(len(pairs))
            return [0.0] * len(pairs)

        n = 16
        b = DynamicBatcher(fwd, max_batch=1000, wait_ms=150.0)
        barrier = threading.Barrier(n)

        def one(_i):
            barrier.wait()                 # all submit within microseconds
            return b.score("q", _docs("a", "b", "c"))

        with ThreadPoolExecutor(max_workers=n) as ex:
            list(ex.map(one, range(n)))

        self.assertTrue(batch_sizes, "no forward ran")
        self.assertLess(len(batch_sizes), n,
                        f"no coalescing: {len(batch_sizes)} forwards for {n} requests")
        self.assertGreater(max(batch_sizes), 3,
                           f"widest forward {max(batch_sizes)} <= one request")
        self.assertEqual(sum(batch_sizes), n * 3)   # every pair scored exactly once

    def test_worker_survives_a_failing_batch_and_serves_the_next(self):
        state = {"fail_next": True}

        def fwd(pairs):
            if state["fail_next"]:
                state["fail_next"] = False
                raise RuntimeError("transient")
            return [float(len(t)) for (_q, t) in pairs]

        b = DynamicBatcher(fwd, max_batch=8, wait_ms=1.0)
        with self.assertRaises(RuntimeError):
            b.score("q", _docs("a"))
        # the worker thread must still be alive and serve the next request
        self.assertEqual(b.score("q", _docs("ab", "c")), [2.0, 1.0])


if __name__ == "__main__":
    unittest.main()
