import http.client
import importlib.util
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


RESOLVE = _load("resolve_case_pmids")


class NormalizePmcidTest(unittest.TestCase):
    def test_digits_only_gets_pmc_prefixed(self):
        self.assertEqual(RESOLVE._normalize_pmcid("123"), "PMC123")

    def test_already_prefixed_uppercase_is_unchanged(self):
        self.assertEqual(RESOLVE._normalize_pmcid("PMC123"), "PMC123")

    def test_lowercase_prefix_is_uppercased(self):
        self.assertEqual(RESOLVE._normalize_pmcid("pmc123"), "PMC123")

    def test_mixed_case_prefix_is_uppercased(self):
        self.assertEqual(RESOLVE._normalize_pmcid("Pmc123"), "PMC123")

    def test_blank_or_none_normalizes_to_empty_string(self):
        self.assertEqual(RESOLVE._normalize_pmcid(""), "")
        self.assertEqual(RESOLVE._normalize_pmcid(None), "")

    def test_surrounding_whitespace_is_stripped(self):
        self.assertEqual(RESOLVE._normalize_pmcid("  123 "), "PMC123")


class BatchUrlConstructionTest(unittest.TestCase):
    def test_url_contains_comma_joined_ids_and_fixed_params(self):
        url = RESOLVE._build_url(["PMC1", "PMC2", "PMC3"])
        self.assertTrue(url.startswith(RESOLVE.IDCONV_URL))
        self.assertIn("ids=PMC1,PMC2,PMC3", url)
        self.assertIn("format=json", url)
        self.assertIn("tool=trustmed", url)
        self.assertIn("email=amberwxz98%40gmail.com", url)  # urlencode escapes '@'

    def test_single_id_batch(self):
        url = RESOLVE._build_url(["PMC42"])
        self.assertIn("ids=PMC42", url)


class BatchedTest(unittest.TestCase):
    def test_splits_into_fixed_size_chunks_with_remainder(self):
        chunks = list(RESOLVE._batched(list(range(7)), 3))
        self.assertEqual(chunks, [[0, 1, 2], [3, 4, 5], [6]])

    def test_exact_multiple_has_no_short_final_chunk(self):
        chunks = list(RESOLVE._batched(list(range(6)), 3))
        self.assertEqual(chunks, [[0, 1, 2], [3, 4, 5]])

    def test_rejects_non_positive_size(self):
        with self.assertRaises(ValueError):
            list(RESOLVE._batched([1], 0))


class ParseRecordsTest(unittest.TestCase):
    def test_resolves_records_with_pmid(self):
        payload = {
            "records": [
                {"pmcid": "PMC1", "pmid": "1001"},
                {"pmcid": "PMC2", "pmid": "1002"},
            ]
        }
        resolved = RESOLVE._parse_records(payload)
        self.assertEqual(resolved, {"PMC1": 1001, "PMC2": 1002})
        self.assertIsInstance(resolved["PMC1"], int)

    def test_record_without_pmid_is_excluded(self):
        payload = {"records": [{"pmcid": "PMC1"}, {"pmcid": "PMC2", "pmid": "1002"}]}
        self.assertEqual(RESOLVE._parse_records(payload), {"PMC2": 1002})

    def test_error_status_record_without_pmid_is_excluded(self):
        payload = {
            "records": [
                {"pmcid": "PMC1", "status": "error", "errmsg": "invalid id"},
                {"pmcid": "PMC2", "pmid": "1002"},
            ]
        }
        self.assertEqual(RESOLVE._parse_records(payload), {"PMC2": 1002})

    def test_missing_record_entirely_means_caller_computes_it_unresolved(self):
        # idconv can simply omit an id from "records" -- _parse_records only
        # reports what it found; the caller derives "unresolved" itself as
        # set(batch) - resolved.keys().
        payload = {"records": [{"pmcid": "PMC2", "pmid": "1002"}]}
        resolved = RESOLVE._parse_records(payload)
        self.assertEqual(RESOLVE._unresolved(["PMC1", "PMC2"], resolved), ["PMC1"])

    def test_non_numeric_pmid_is_excluded(self):
        payload = {"records": [{"pmcid": "PMC1", "pmid": "not-a-number"}]}
        self.assertEqual(RESOLVE._parse_records(payload), {})

    def test_empty_records_list(self):
        self.assertEqual(RESOLVE._parse_records({"records": []}), {})
        self.assertEqual(RESOLVE._parse_records({}), {})


class FetchRetryTest(unittest.TestCase):
    def test_retries_429_then_succeeds(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"records": []}'
        error_429 = urllib.error.HTTPError("url", 429, "too many", {}, None)
        with patch.object(RESOLVE.time, "sleep"), \
             patch.object(RESOLVE, "_retry_delay", return_value=0), \
             patch.object(
                 RESOLVE.urllib.request, "urlopen",
                 side_effect=[error_429, response],
             ) as request:
            result = RESOLVE._fetch("http://x")

        self.assertEqual(result, b'{"records": []}')
        self.assertEqual(request.call_count, 2)

    def test_retries_remote_disconnect(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b"ok"
        with patch.object(RESOLVE.time, "sleep"), \
             patch.object(RESOLVE, "_retry_delay", return_value=0), \
             patch.object(
                 RESOLVE.urllib.request, "urlopen",
                 side_effect=[http.client.RemoteDisconnected("closed"), response],
             ) as request:
            result = RESOLVE._fetch("http://x")

        self.assertEqual(result, b"ok")
        self.assertEqual(request.call_count, 2)

    def test_non_retriable_http_error_raises_immediately(self):
        error_404 = urllib.error.HTTPError("url", 404, "not found", {}, None)
        with patch.object(
            RESOLVE.urllib.request, "urlopen", side_effect=error_404
        ) as request:
            with self.assertRaises(urllib.error.HTTPError):
                RESOLVE._fetch("http://x")
        self.assertEqual(request.call_count, 1)

    def test_exhausts_attempts_and_raises(self):
        error_503 = urllib.error.HTTPError("url", 503, "unavailable", {}, None)
        with patch.object(RESOLVE.time, "sleep"), \
             patch.object(RESOLVE, "_retry_delay", return_value=0), \
             patch.object(
                 RESOLVE.urllib.request, "urlopen", side_effect=error_503
             ) as request:
            with self.assertRaises(urllib.error.HTTPError):
                RESOLVE._fetch("http://x", attempts=3)
        self.assertEqual(request.call_count, 3)


class RateLimiterTest(unittest.TestCase):
    def test_spaces_calls_by_interval(self):
        limiter = RESOLVE._RateLimiter(2.0)
        with patch.object(RESOLVE.time, "monotonic", return_value=100.0), \
             patch.object(RESOLVE.time, "sleep") as sleep:
            limiter.wait()
            limiter.wait()
        sleep.assert_called_once_with(0.5)

    def test_rejects_non_positive_rps(self):
        with self.assertRaises(ValueError):
            RESOLVE._RateLimiter(0)


class RetryDelayTest(unittest.TestCase):
    def test_caps_at_sixty_and_honors_retry_after(self):
        with patch.object(RESOLVE.random, "uniform", return_value=0.0):
            self.assertEqual(RESOLVE._retry_delay(10), 60.0)
            self.assertEqual(RESOLVE._retry_delay(2), 4.0)
        self.assertEqual(RESOLVE._retry_delay(0, "7"), 7.0)


class LoadUniquePmcidsTest(unittest.TestCase):
    def test_dedupes_normalizes_and_drops_nulls(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.parquet"
            frame = pd.DataFrame(
                {
                    "pmcid": ["PMC1", "pmc1", "123", None, "PMC2"],
                    "other": [1, 2, 3, 4, 5],
                }
            )
            frame.to_parquet(path)
            result = RESOLVE.load_unique_pmcids(path)

        self.assertEqual(result, ["PMC1", "PMC123", "PMC2"])


class AtomicWriteTest(unittest.TestCase):
    def test_writes_json_and_leaves_no_tmp_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sub" / "out.json"
            RESOLVE._atomic_write_json(path, {"PMC1": 100})

            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")), {"PMC1": 100}
            )
            self.assertFalse(path.with_name(path.name + ".tmp").exists())

    def test_failed_write_leaves_original_file_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.json"
            RESOLVE._atomic_write_json(path, {"PMC1": 1})

            with patch.object(
                RESOLVE.json, "dump", side_effect=RuntimeError("boom")
            ):
                with self.assertRaises(RuntimeError):
                    RESOLVE._atomic_write_json(path, {"PMC2": 2})

            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")), {"PMC1": 1}
            )
            self.assertFalse(path.with_name(path.name + ".tmp").exists())


class LoadResolvedMapTest(unittest.TestCase):
    def test_missing_file_returns_empty_dict(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pmcid_to_pmid.json"
            self.assertEqual(RESOLVE.load_resolved_map(path), {})

    def test_normalizes_keys_and_casts_values_to_int(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pmcid_to_pmid.json"
            path.write_text(json.dumps({"pmc1": "100", "PMC2": 200}), encoding="utf-8")
            self.assertEqual(
                RESOLVE.load_resolved_map(path), {"PMC1": 100, "PMC2": 200}
            )


class ResumeMergeTest(unittest.TestCase):
    """The resumability contract: already-resolved pmcids are never
    re-requested from NCBI, and a batch that fails outright doesn't lose any
    other batch's progress. Exercises `run()` end to end with `resolve_batch`
    mocked -- no network."""

    def test_already_resolved_pmcids_are_skipped_no_network_call(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles.parquet"
            pd.DataFrame({"pmcid": ["PMC1", "PMC2"]}).to_parquet(profiles)
            out_root = root / "out"
            map_path = out_root / "pubmed" / "pmcid_to_pmid.json"
            map_path.parent.mkdir(parents=True)
            map_path.write_text(json.dumps({"PMC1": 100}), encoding="utf-8")

            with patch.object(
                RESOLVE, "resolve_batch", return_value={"PMC2": 200}
            ) as fetch, patch.object(RESOLVE.time, "sleep"):
                summary = RESOLVE.run(
                    profiles_path=profiles, root=out_root, batch_size=200, rps=1000
                )

            fetch.assert_called_once_with(["PMC2"])
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["resolved"], 2)
            self.assertEqual(summary["unresolved"], 0)
            written = json.loads(map_path.read_text(encoding="utf-8"))
            self.assertEqual(written, {"PMC1": 100, "PMC2": 200})

    def test_one_failed_batch_does_not_lose_other_batches_progress(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles.parquet"
            pd.DataFrame({"pmcid": ["PMC1", "PMC2"]}).to_parquet(profiles)
            out_root = root / "out"

            def fake_resolve_batch(batch):
                if batch == ["PMC1"]:
                    raise urllib.error.URLError("boom")
                return {pmcid: int(pmcid[3:]) for pmcid in batch}

            with patch.object(
                RESOLVE, "resolve_batch", side_effect=fake_resolve_batch
            ), patch.object(RESOLVE.time, "sleep"):
                summary = RESOLVE.run(
                    profiles_path=profiles, root=out_root, batch_size=1, rps=1000
                )

            self.assertEqual(summary["resolved"], 1)
            self.assertEqual(summary["unresolved"], 1)
            unresolved = json.loads(
                (out_root / "pubmed" / "unresolved_pmcids.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(unresolved, ["PMC1"])
            resolved = json.loads(
                (out_root / "pubmed" / "pmcid_to_pmid.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(resolved, {"PMC2": 2})

    def test_mkdir_creates_missing_pubmed_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "does" / "not" / "exist"
            profiles = Path(directory) / "profiles.parquet"
            pd.DataFrame({"pmcid": ["PMC1"]}).to_parquet(profiles)

            with patch.object(
                RESOLVE, "resolve_batch", return_value={"PMC1": 1}
            ), patch.object(RESOLVE.time, "sleep"):
                RESOLVE.run(profiles_path=profiles, root=root, rps=1000)

            self.assertTrue((root / "pubmed" / "pmcid_to_pmid.json").is_file())

    def test_previously_unresolved_pmcid_is_retried_on_next_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles.parquet"
            pd.DataFrame({"pmcid": ["PMC1"]}).to_parquet(profiles)
            out_root = root / "out"
            pubmed_dir = out_root / "pubmed"
            pubmed_dir.mkdir(parents=True)
            (pubmed_dir / "unresolved_pmcids.json").write_text(
                json.dumps(["PMC1"]), encoding="utf-8"
            )
            # No pmcid_to_pmid.json yet -- PMC1 was unresolved last run.

            with patch.object(
                RESOLVE, "resolve_batch", return_value={"PMC1": 999}
            ) as fetch, patch.object(RESOLVE.time, "sleep"):
                summary = RESOLVE.run(profiles_path=profiles, root=out_root, rps=1000)

            fetch.assert_called_once_with(["PMC1"])
            self.assertEqual(summary["resolved"], 1)


class ArgParsingTest(unittest.TestCase):
    def test_defaults_match_spec(self):
        with patch.object(sys, "argv", ["resolve_case_pmids.py"]):
            args = RESOLVE._parse_args()
        self.assertEqual(args.profiles, RESOLVE.DEFAULT_PROFILES)
        self.assertEqual(args.batch_size, 200)
        self.assertEqual(args.rps, 3.0)
        self.assertEqual(Path(args.root), RESOLVE.resolve_root())


class ConsumerIntegrationTest(unittest.TestCase):
    """Proves a map written by this script's own write path is read back
    correctly by `local_corpus.source._load_pmcid_to_pmid` -- the one real
    consumer of pmcid_to_pmid.json (Task 6)."""

    def test_written_map_is_readable_by_pubmed_local_loader(self):
        from medical_search.local_corpus.source import _load_pmcid_to_pmid

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            map_path = root / "pubmed" / "pmcid_to_pmid.json"
            RESOLVE._atomic_write_json(map_path, {"PMC12345": 67890})

            loaded = _load_pmcid_to_pmid(root)

        self.assertEqual(loaded, {"PMC12345": "67890"})

    def test_run_output_end_to_end_through_the_consumer_loader(self):
        from medical_search.local_corpus.source import _load_pmcid_to_pmid

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profiles = root / "profiles.parquet"
            pd.DataFrame({"pmcid": ["pmc555"]}).to_parquet(profiles)
            out_root = root / "out"

            with patch.object(
                RESOLVE, "resolve_batch", return_value={"PMC555": 42}
            ), patch.object(RESOLVE.time, "sleep"):
                RESOLVE.run(profiles_path=profiles, root=out_root, rps=1000)

            loaded = _load_pmcid_to_pmid(out_root)

        self.assertEqual(loaded, {"PMC555": "42"})


if __name__ == "__main__":
    unittest.main()
