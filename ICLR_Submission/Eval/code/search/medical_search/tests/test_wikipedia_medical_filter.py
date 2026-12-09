"""Unit tests for scripts/corpus_build_wikipedia_medical.py.

No network and no Hugging Face: every test drives the pure filter/probe/
gate/manifest logic on synthetic rows. The MedRAG wikipedia row shape used
throughout is the real one -- id/title/content/contents, where `contents`
is their redundant title+content concatenation that must NOT reach the
corpus.
"""

import json
import tempfile
import unittest
from pathlib import Path

import scripts.corpus_build_wikipedia_medical as W2
from medical_search.local_corpus.manifest import read_manifest, write_manifest


def _row(row_id, title, content="text"):
    return {
        "id": row_id,
        "title": title,
        "content": content,
        "contents": f"{title}. {content}",
    }


class NormalizationTests(unittest.TestCase):
    def test_underscores_become_spaces(self):
        self.assertEqual(W2.normalize_title("Cystic_fibrosis"), "Cystic fibrosis")

    def test_surrounding_and_repeated_whitespace_collapses(self):
        self.assertEqual(W2.normalize_title("  Cystic__fibrosis \n"), "Cystic fibrosis")

    def test_case_is_preserved_matching_is_case_sensitive(self):
        # Documented decision: enwiki titles are case-significant past the
        # first letter (WHO vs Who), so casefolding would merge genuinely
        # different articles. Both sides of the match run through this same
        # function, so nothing is lost by keeping case.
        self.assertEqual(W2.normalize_title("Type 2 diabetes"), "Type 2 diabetes")
        self.assertNotEqual(
            W2.normalize_title("type 2 diabetes"), W2.normalize_title("Type 2 diabetes")
        )

    def test_unicode_is_nfc_normalized_on_both_sides(self):
        # MediaWiki stores titles in NFC, but a decomposed form can reach us
        # through percent-decoding on the Wikidata side. Applying NFC to
        # BOTH sides can only turn a spurious miss into a hit -- NFC is a
        # canonical equivalence, so it never merges two distinct titles.
        decomposed = "Barré syndrome"  # e + combining acute accent
        composed = "Barré syndrome"     # precomposed e-acute
        self.assertNotEqual(decomposed, composed)
        self.assertEqual(W2.normalize_title(decomposed), W2.normalize_title(composed))

    def test_none_and_empty_are_tolerated(self):
        self.assertEqual(W2.normalize_title(None), "")
        self.assertEqual(W2.normalize_title(""), "")


class TitleFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "medical_titles.txt"

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_header_comments_and_blank_lines_are_skipped(self):
        self.path.write_text(
            "# medical_titles.txt -- header\n"
            "# class Q12136 disease 30000\n"
            "\n"
            "Asthma\n"
            "Cystic_fibrosis\n",
            encoding="utf-8",
        )
        # '#' cannot start a real MediaWiki title (it is the fragment
        # separator), so a '#' prefix is an unambiguous comment marker.
        self.assertEqual(W2.load_titles(self.path), {"Asthma", "Cystic fibrosis"})

    def test_missing_file_names_the_builder_that_produces_it(self):
        with self.assertRaises(FileNotFoundError) as caught:
            W2.load_titles(self.path)
        self.assertIn("build_wiki_medical_titles", str(caught.exception))

    def _write(self, *header):
        self.path.write_text(
            "".join(line + "\n" for line in header) + "Asthma\n", encoding="utf-8"
        )

    def test_gate_verdict_is_read_off_the_header(self):
        self._write("# medical_titles.txt -- header", "# gates PASS", "# total 1")
        self.assertEqual(W2.read_gate_verdict(self.path), "PASS")
        self._write("# gates FAIL")
        self.assertEqual(W2.read_gate_verdict(self.path), "FAIL")

    def test_no_gate_line_reads_as_unknown(self):
        self._write("# class Q12136 disease P279* 12000")
        self.assertIsNone(W2.read_gate_verdict(self.path))

    def test_gate_line_search_stops_at_the_first_title(self):
        # A title can never start with '#', so the header is contiguous --
        # and an article literally named "gates PASS" must not be mistaken
        # for provenance.
        self.path.write_text("Asthma\n# gates PASS\n", encoding="utf-8")
        self.assertIsNone(W2.read_gate_verdict(self.path))

    def test_a_gate_passed_list_loads(self):
        self._write("# gates PASS")
        self.assertEqual(W2.load_titles(self.path), {"Asthma"})

    def test_a_gate_failed_list_is_refused(self):
        # The builder already judged this list partial and nothing here
        # could tell from the titles alone -- the build would just quietly
        # produce a smaller corpus.
        self._write("# gates FAIL")
        with self.assertRaises(SystemExit) as caught:
            W2.load_titles(self.path)
        self.assertIn("gates FAIL", str(caught.exception))
        self.assertIn("--allow-failed-titles", str(caught.exception))

    def test_the_override_flag_loads_a_failed_list_anyway(self):
        self._write("# gates FAIL")
        self.assertEqual(W2.load_titles(self.path, allow_failed=True), {"Asthma"})

    def test_a_list_with_no_verdict_still_loads(self):
        self._write("# class Q12136 disease P279* 12000")
        self.assertEqual(W2.load_titles(self.path), {"Asthma"})

    def test_sha256_is_content_addressed(self):
        self.path.write_text("Asthma\n", encoding="utf-8")
        first = W2.sha256_file(self.path)
        self.assertEqual(len(first), 64)
        self.path.write_text("Asthma\nBeriberi\n", encoding="utf-8")
        self.assertNotEqual(W2.sha256_file(self.path), first)


class MatchModeTests(unittest.TestCase):
    def test_section_suffix_is_stripped_at_the_separator(self):
        self.assertEqual(
            W2.strip_section_suffix("Asthma -- Signs and symptoms -- Wheeze"), "Asthma"
        )

    def test_titles_without_the_separator_are_untouched(self):
        self.assertEqual(W2.strip_section_suffix("Asthma"), "Asthma")

    def test_match_key_applies_the_mode(self):
        spliced = "Asthma -- Treatment"
        self.assertEqual(W2.match_key(spliced, "exact"), "Asthma -- Treatment")
        self.assertEqual(W2.match_key(spliced, "stripped"), "Asthma")

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            W2.match_key("Asthma", "fuzzy")

    def test_probe_rates_are_computed_both_ways(self):
        titles = {"Asthma", "Cystic fibrosis"}
        shard = [
            "Asthma",                        # exact hit, also a stripped hit
            "Cystic fibrosis -- Genetics",   # stripped hit only
            "Anarchism",                     # miss either way
            "Anarchism -- History",           # miss either way
        ]
        rates = W2.probe_match_rates(shard, titles)
        self.assertEqual(rates["rows"], 4)
        self.assertAlmostEqual(rates["exact_rate"], 0.25)
        self.assertAlmostEqual(rates["stripped_rate"], 0.5)
        self.assertTrue(rates["separator_present"])

    def test_probe_rates_when_no_separator_is_present(self):
        rates = W2.probe_match_rates(["Asthma", "Anarchism"], {"Asthma"})
        self.assertFalse(rates["separator_present"])
        self.assertEqual(rates["exact_rate"], rates["stripped_rate"])

    def test_stripped_mode_only_wins_when_strictly_better(self):
        self.assertEqual(W2.choose_match_mode(0.03, 0.03), "exact")
        self.assertEqual(W2.choose_match_mode(0.03, 0.031), "stripped")
        self.assertEqual(W2.choose_match_mode(0.03, 0.0), "exact")

    def test_sample_found_rate_is_deterministic(self):
        titles = {f"Title {i}" for i in range(100)}
        shard_keys = {f"Title {i}" for i in range(10)}
        rate = W2.sample_found_rate(titles, shard_keys, sample_size=100)
        self.assertAlmostEqual(rate, 0.1)
        self.assertEqual(rate, W2.sample_found_rate(titles, shard_keys, sample_size=100))

    def test_sample_found_rate_of_empty_title_set_is_zero(self):
        self.assertEqual(W2.sample_found_rate(set(), {"Asthma"}), 0.0)

    def test_probe_verdict_passes_on_a_healthy_shard_row_rate(self):
        # A single shard is 1 of 646, so only ~0.15% of the medical titles
        # can possibly appear in it -- the sample rate is expected to sit
        # under its floor. Either signal alone is enough to continue.
        ok, _detail = W2.probe_verdict(best_rate=0.03, sample_rate=0.0015)
        self.assertTrue(ok)

    def test_probe_verdict_passes_on_a_healthy_sample_rate(self):
        ok, _detail = W2.probe_verdict(best_rate=0.0, sample_rate=0.02)
        self.assertTrue(ok)

    def test_probe_verdict_aborts_when_both_signals_are_dead(self):
        ok, detail = W2.probe_verdict(best_rate=0.0, sample_rate=0.0)
        self.assertFalse(ok)
        self.assertIn("0.0", detail)

    def test_probe_verdict_thresholds_match_the_plan(self):
        self.assertEqual(W2.PROBE_ROW_RATE_FLOOR, 0.001)
        self.assertEqual(W2.PROBE_SAMPLE_FLOOR, 0.005)
        self.assertFalse(W2.probe_verdict(0.0009, 0.0049)[0])
        self.assertTrue(W2.probe_verdict(0.001, 0.0)[0])
        self.assertTrue(W2.probe_verdict(0.0, 0.005)[0])


class FilterTests(unittest.TestCase):
    def test_hit_passes_id_title_content_through_and_drops_contents(self):
        rows = [_row("wiki42", "Asthma", "Airway inflammation.")]
        results = list(W2.filter_rows(rows, {"Asthma"}, "exact"))
        self.assertEqual(len(results), 1)
        key, out = results[0]
        self.assertEqual(key, "Asthma")
        self.assertEqual(
            out, {"id": "wiki42", "title": "Asthma", "content": "Airway inflammation."}
        )

    def test_miss_yields_the_key_with_no_row(self):
        # Every row yields its key, hit or miss -- that is how the caller
        # counts source_titles (all distinct titles seen) separately from
        # matched_titles.
        results = list(W2.filter_rows([_row("1", "Anarchism")], {"Asthma"}, "exact"))
        self.assertEqual(results, [("Anarchism", None)])

    def test_underscored_dump_title_matches_a_spaced_medical_title(self):
        results = list(W2.filter_rows([_row("1", "Cystic_fibrosis")], {"Cystic fibrosis"}, "exact"))
        self.assertIsNotNone(results[0][1])

    def test_matching_is_case_sensitive(self):
        results = list(W2.filter_rows([_row("1", "asthma")], {"Asthma"}, "exact"))
        self.assertIsNone(results[0][1])

    def test_stripped_mode_matches_a_section_spliced_dump_title(self):
        rows = [_row("1", "Asthma -- Signs and symptoms")]
        self.assertIsNone(list(W2.filter_rows(rows, {"Asthma"}, "exact"))[0][1])
        key, out = list(W2.filter_rows(rows, {"Asthma"}, "stripped"))[0]
        self.assertEqual(key, "Asthma")
        # The row keeps its own spliced title; only the MATCH is stripped.
        self.assertEqual(out["title"], "Asthma -- Signs and symptoms")

    def test_empty_title_never_matches(self):
        results = list(W2.filter_rows([_row("1", "")], {""}, "exact"))
        self.assertIsNone(results[0][1])

    def test_missing_id_fails_loud(self):
        # A row without an id would become "wikipedia:None" in the store's
        # doc_id address space; the caller turns this into a SystemExit
        # naming the shard and line.
        with self.assertRaises(KeyError):
            list(W2.filter_rows([{"title": "Asthma", "content": "x"}], {"Asthma"}, "exact"))

    def test_filter_streams_without_materializing_the_shard(self):
        # 29.9M rows across 646 shards: filter_rows must stay a generator,
        # never a list comprehension over an entire shard.
        result = W2.filter_rows(iter([_row("1", "Asthma")]), {"Asthma"}, "exact")
        self.assertEqual(next(result)[0], "Asthma")
        with self.assertRaises(StopIteration):
            next(result)


class RowGateTests(unittest.TestCase):
    def test_one_chunk_per_matched_title_is_the_floor(self):
        self.assertTrue(W2.evaluate_row_gate(100, 100).ok)
        self.assertFalse(W2.evaluate_row_gate(99, 100).ok)

    def test_forty_chunks_per_matched_title_is_the_ceiling(self):
        self.assertTrue(W2.evaluate_row_gate(4_000, 100).ok)
        self.assertFalse(W2.evaluate_row_gate(4_001, 100).ok)

    def test_zero_matched_titles_fails_rather_than_vacuously_passing(self):
        gate = W2.evaluate_row_gate(0, 0)
        self.assertFalse(gate.ok)
        self.assertIn("0", gate.detail)

    def test_gate_ceiling_matches_the_plan(self):
        self.assertEqual(W2.MAX_CHUNKS_PER_TITLE, 40)


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / "wikipedia"

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_extras_carry_every_planned_key(self):
        extras = W2.build_manifest_extras(
            source_titles=6_000_000,
            matched_titles=150_000,
            title_set_size=200_000,
            titles_sha256="abc",
            probe={"mode": "exact", "shard": "chunk/wiki20220301en000.jsonl",
                   "exact_rate": 0.03, "stripped_rate": 0.03},
            shard_count=646,
        )
        self.assertEqual(extras["source_titles"], 6_000_000)
        self.assertEqual(extras["matched_titles"], 150_000)
        self.assertAlmostEqual(extras["match_fraction"], 0.75)
        self.assertEqual(extras["medical_titles_sha256"], "abc")
        self.assertEqual(extras["probe"]["mode"], "exact")
        self.assertEqual(extras["hf_repo"], W2.REPO_ID)

    def test_match_fraction_of_an_empty_title_set_is_zero_not_a_crash(self):
        extras = W2.build_manifest_extras(0, 0, 0, "abc", {}, 0)
        self.assertEqual(extras["match_fraction"], 0.0)

    def test_extras_start_ungated(self):
        # Written BEFORE the row gate runs, so a process killed in that
        # window leaves a manifest that honestly says it was never gated,
        # rather than no manifest at all or one claiming a verdict it never
        # reached.
        extras = W2.build_manifest_extras(1, 1, 1, "abc", {}, 1)
        self.assertIs(extras["gated"], False)

    def test_gated_flips_only_on_a_second_merge(self):
        write_manifest(self.dir, {"rows": 4, "skipped": 0, "source_name": "wikipedia"})
        ungated = W2.merge_manifest_extras(
            self.dir, W2.build_manifest_extras(9, 3, 3, "abc", {"mode": "exact"}, 1)
        )
        self.assertIs(ungated["gated"], False)

        gated = W2.merge_manifest_extras(self.dir, {"gated": True})
        self.assertIs(gated["gated"], True)
        # ...and the second merge keeps everything the first one wrote.
        self.assertEqual(gated["rows"], 4)
        self.assertEqual(gated["matched_titles"], 3)
        self.assertEqual(gated["probe"], {"mode": "exact"})
        self.assertEqual(read_manifest(self.dir)["gated"], True)

    def test_merge_preserves_the_build_manifest_and_adds_extras(self):
        write_manifest(self.dir, {"rows": 1_200_000, "skipped": 3, "source_name": "wikipedia"})
        merged = W2.merge_manifest_extras(self.dir, {"matched_titles": 150_000})

        self.assertEqual(merged["rows"], 1_200_000)
        self.assertEqual(merged["skipped"], 3)
        self.assertEqual(merged["source_name"], "wikipedia")
        self.assertEqual(merged["matched_titles"], 150_000)
        # And it is on disk, not just in the returned dict.
        self.assertEqual(read_manifest(self.dir), merged)


class JsonlStreamTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "shard.jsonl"

    def tearDown(self):
        try:
            self.tmp.cleanup()
        except (OSError, PermissionError):
            pass

    def test_blank_lines_are_skipped(self):
        self.path.write_text(
            json.dumps(_row("1", "Asthma")) + "\n\n" + json.dumps(_row("2", "Beriberi")) + "\n",
            encoding="utf-8",
        )
        self.assertEqual([row["id"] for row in W2.iter_jsonl(self.path)], ["1", "2"])

    def test_end_to_end_filter_of_a_synthetic_shard(self):
        rows = [
            _row("1", "Asthma"),
            _row("2", "Anarchism"),
            _row("3", "Asthma"),          # second chunk of the same article
            _row("4", "Cystic_fibrosis"),
        ]
        self.path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )

        titles = {"Asthma", "Cystic fibrosis", "Beriberi"}
        source_titles, matched_titles, kept = set(), set(), []
        for key, out in W2.filter_rows(W2.iter_jsonl(self.path), titles, "exact"):
            source_titles.add(key)
            if out is not None:
                matched_titles.add(key)
                kept.append(out)

        self.assertEqual(source_titles, {"Asthma", "Anarchism", "Cystic fibrosis"})
        self.assertEqual(matched_titles, {"Asthma", "Cystic fibrosis"})
        self.assertEqual([row["id"] for row in kept], ["1", "3", "4"])
        # 3 rows from 2 matched titles: inside [2 x 1, 2 x 40].
        self.assertTrue(W2.evaluate_row_gate(len(kept), len(matched_titles)).ok)
        # "Beriberi" is in the medical list but absent from the dump --
        # exactly the 2022-dump vs 2026-sitelink drift match_fraction
        # records rather than gates.
        self.assertAlmostEqual(len(matched_titles) / len(titles), 2 / 3)


if __name__ == "__main__":
    unittest.main()
