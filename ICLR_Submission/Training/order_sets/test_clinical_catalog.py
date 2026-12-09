import csv
from collections import defaultdict

import pytest
import torch
from torch.nn.functional import normalize

from clinical_catalog import COARSE_LIST, build_clinical_catalog, catalog_digest, use_clinical_catalog
from tool_catalog import HERE, PE, build_catalog, schemas, tool_text
from tool_selector import WORDS, CatalogTerms, encode


@pytest.fixture(scope="module")
def base():
    with (HERE / "tool_descriptions.tsv").open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream, delimiter="\t")
        return [{"action": r["action"], "argument": r["action"].removeprefix(PE),
                 "function": "physical_examination" if r["action"].startswith(PE) else "order_tests",
                 "description": r["description"], "aliases": r["request_aliases"].split("|"), "examples": []}
                for r in rows]


def test_every_csv_name_is_in_its_tool_schema_and_lexical_features(base):
    catalog = build_clinical_catalog(base)
    expected = defaultdict(list)
    with COARSE_LIST.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            expected[f"{row['L1']}/{row['L2']}"].append(row["L3"])
    tools = {t["action"]: t for t in catalog if t["function"] == "order_tests"}
    assert set(tools) == set(expected) and len(tools) == 82
    assert sum(map(len, expected.values())) == 1036
    terms = CatalogTerms(catalog, True)
    options, exam_options = [s["function"]["parameters"]["properties"][arg]["items"]["oneOf"]
                             for s, arg in zip(schemas(catalog), ("categories", "systems"))]
    assert len(exam_options) == 21
    descriptions = {o["const"]: o["description"] for o in options}
    for idx, tool in enumerate(catalog):
        if tool["action"] not in expected:
            assert tool == base[idx]
            continue
        names = expected[tool["action"]]
        assert tool["examples"] == names
        assert tool["references"] and all(s["url"].startswith("https://") for s in tool["references"])
        assert descriptions[tool["action"]].split("\n    L3 tests: ") == [tool["description"], " | ".join(names)]
        assert terms.transform(names)[:, idx].all()
        assert max(len(WORDS.findall(s.lower())) for s in [tool_text(tool), *names]) <= 220


def test_checkpoint_layers_share_catalog_and_long_categories_use_all_members(base):
    actions = [t["action"] for t in base]
    original = torch.rand(len(base), 2048, generator=torch.Generator().manual_seed(19))
    leaf = {"config": {"encoder": "decision", "tools": base, "actions": actions}, "tool_vectors": original}
    parent = {"config": {"tools": base, "actions": actions}, "parent": leaf}
    wrapped = {"config": {"mode": "skip_order_guard"}, "original": parent}
    assert use_clinical_catalog({"config": {"tools": base[:42]}, "tool_vectors": original[:42]}) is None
    catalog = use_clinical_catalog(wrapped)
    assert catalog is parent["config"]["tools"] is leaf["config"]["tools"]
    exam_indices = [i for i, action in enumerate(actions) if action.startswith(PE)]
    assert torch.equal(original[exam_indices], leaf["tool_vectors"][exam_indices])
    idx = actions.index("Pathology/Immunohistochemistry")
    tool = catalog[idx]
    assert len(tool["examples"]) == 107
    members = encode(tool["examples"], "decision", "cpu")
    scope = encode([tool_text(tool)], "decision", "cpu")
    assert torch.allclose(leaf["tool_vectors"][idx], normalize(scope + members.mean(0))[0])
    assert not torch.allclose(leaf["tool_vectors"][idx], normalize(scope + members[:3].mean(0))[0])
    vectors = leaf["tool_vectors"]
    assert catalog_digest(use_clinical_catalog(wrapped)) == catalog_digest(catalog)
    assert torch.equal(vectors, leaf["tool_vectors"])


def test_hospital_workup_prompts_reuse_the_same_catalog(base, monkeypatch):
    hospital = COARSE_LIST.parent.parent / "nogate_cov_20261204"
    monkeypatch.syspath_prepend(str(hospital))
    from decision import DIAGNOSTIC_GUIDANCE, clinical_workup_template
    catalog = build_clinical_catalog(base)
    expected = {t["action"]: t["examples"] for t in catalog if t["function"] == "order_tests"}
    for filename in ("Initial_Workup_PROMPT_search.txt", "sp_consult_82_adaptive.first_turn.txt",
                     "sp_consult_82_adaptive.turn2_onward.txt"):
        raw = (hospital / "prompts" / filename).read_text(encoding="utf-8")
        prompt = clinical_workup_template(raw, catalog, repeat_guard=True)
        assert prompt.count(DIAGNOSTIC_GUIDANCE) == 1
        assert "under-ordering loses" not in prompt.lower()
        assert "Repeat a previously used examination, test category, or consultation" not in prompt
        assert clinical_workup_template(prompt, catalog, repeat_guard=True) == prompt
        assert "{{ history_facts }}" in prompt and "{{ workup_log }}" in prompt
        lines = prompt.splitlines()
        actual = {name: lines[i + 1].removeprefix("    L3 tests: ").split(" | ")
                  for i, line in enumerate(lines) if (name := line.partition(" — ")[0]) in expected}
        assert actual == expected
        if "{% if over_workup %}" in raw:
            assert "{% if over_workup %}" in prompt
        if "Repeat a previously used examination" in raw:
            assert "Repeat a previously used examination" in clinical_workup_template(raw, catalog)


def test_descriptions_only_uses_scope_vectors_and_removes_name_matches(base):
    actions = [t["action"] for t in base]
    full = build_clinical_catalog(base)
    leaf = {"config": {"encoder": "decision", "tools": base, "actions": actions},
            "tool_vectors": torch.ones(len(base), 2048), "clinical_catalog": full}
    catalog = use_clinical_catalog(leaf, descriptions_only=True)
    assert leaf["clinical_catalog"] is catalog and leaf["config"]["clinical_catalog_sha256"] == catalog_digest(catalog)
    indices = [i for i, t in enumerate(catalog) if t["function"] == "order_tests"]
    inputs = [f"{full[i]['action']}. {full[i]['description']}" for i in indices]
    assert [tool_text(catalog[i]) for i in indices] == inputs
    assert torch.equal(leaf["tool_vectors"][indices], encode(inputs, "decision", "cpu"))
    options = schemas(catalog)[0]["function"]["parameters"]["properties"]["categories"]["items"]["oneOf"]
    assert [o["description"] for o in options] == [full[i]["description"] for i in indices]
    assert all(not catalog[i]["examples"] and not catalog[i]["aliases"] for i in indices)
    assert all(t == base[i] for i, t in enumerate(catalog) if t["function"] == "physical_examination")
    stain = actions.index("Pathology/Special stains")
    assert CatalogTerms(full, True).transform(["Congo red stain"])[0, stain, 0]
    assert not CatalogTerms(catalog, True).transform(["Congo red stain"])[0, stain].any()


def test_descriptions_only_can_render_a_previous_full_prompt(base, monkeypatch):
    hospital = COARSE_LIST.parent.parent / "nogate_cov_20261204"
    monkeypatch.syspath_prepend(str(hospital))
    from decision import DESCRIPTION_GUIDANCE, clinical_workup_template
    raw = (hospital / "prompts/sp_consult_82_adaptive.first_turn.txt").read_text(encoding="utf-8")
    full = build_clinical_catalog(base)
    prose = build_clinical_catalog(base, descriptions_only=True)
    saved = clinical_workup_template(raw, full)
    result = clinical_workup_template(saved, prose)
    assert result == clinical_workup_template(raw, prose)
    assert "    L3 tests: " not in result and result.count(DESCRIPTION_GUIDANCE) == 1
    assert clinical_workup_template(result, full) == saved
    for tool in prose:
        if tool["function"] == "order_tests":
            assert f"{tool['action']} — {tool['description']}\n" in result


def test_descriptions_only_preserves_the_historical_order_ledger(base):
    from skip_order_data import LedgerMapper
    history = [{"turn": 1, "verb": "order_tests", "think": "Order an echocardiogram now.",
                "payload": ["Imaging/Ultrasound"], "observation": "Imaging/Ultrasound: Not available in record."},
               {"turn": 2}]
    full = LedgerMapper(build_clinical_catalog(base)).ledger(history, {2})
    prose = LedgerMapper(build_clinical_catalog(base, descriptions_only=True)).ledger(history, {2})
    assert prose == full and "Imaging/Echocardiography" in prose[2][1]
    assert LedgerMapper(build_clinical_catalog(base, few_examples=True)).ledger(history, {2}) == full


def test_few_examples_restores_archived_terms_with_full_clinical_scope(base, monkeypatch):
    archive = build_catalog([t["action"] for t in base])
    full = build_clinical_catalog(archive)
    few = build_clinical_catalog(full, few_examples=True)
    for old, long, new in zip(archive, full, few, strict=True):
        assert new["description"] == long["description"]
        assert new["examples"] == old["examples"] and new["aliases"] == old["aliases"]
        assert len(new["examples"]) <= 3
    assert sum(bool(t["examples"]) for t in few) == 82
    hospital = COARSE_LIST.parent.parent / "nogate_cov_20261204"
    monkeypatch.syspath_prepend(str(hospital))
    from decision import EXAMPLE_GUIDANCE, clinical_workup_template
    raw = (hospital / "prompts/sp_consult_82_adaptive.first_turn.txt").read_text(encoding="utf-8")
    prompt = clinical_workup_template(clinical_workup_template(raw, full), few)
    assert prompt == clinical_workup_template(raw, few) and prompt.count(EXAMPLE_GUIDANCE) == 1
    assert clinical_workup_template(prompt, full) == clinical_workup_template(raw, full)
