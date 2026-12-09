"""Frozen doctor, real staged hospital orders, and outcome measurements for the workup trial."""
import hashlib
import json
import re
import sqlite3
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from brier_action_supervised import OUT, ROOT
from rlcd_data import DATA
from rsi_evaluate import cases_in
from tool_catalog import PE


SUB = ROOT / "ICLR_Submission"
sys.path.insert(0, str(SUB / "Eval/code"))
import staged_consult as hospital

sys.path.append(str(SUB / "GRPO/core"))
import key_evidence

PROFILES = SUB / "standardized/profiles_per_patient.jsonl"
RUBRICS = SUB / "GRPO/data/key_evidence_rl_train.jsonl"
DOCTOR = ROOT / "models/TrustMed-Qwen3-VL-2B-SFT-seed1"
CATALOG = SUB / "Eval/code/hospital_catalog.json"
ONTOLOGY = SUB / "GRPO/reward/ontology_local.db"
HISTORY_LIMIT = 12
OBSERVATION_CHARS = 2200
PLAN_TOKENS = 44
DX_TOKENS = 28
LETTERS = "ABCDEFGH"


def read_lines(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def sample_ids(n_train, n_test):
    rubrics = {r["case_id"]: r for r in read_lines(RUBRICS) if r["case_id"] == r["pmcid"]}
    files = json.loads((DATA / "experiment_splits.json").read_text(encoding="utf-8"))["files"]
    fitting = cases_in(DATA / files["train"])
    development = fitting | cases_in(DATA / files["calibration"])
    doctor_sft = set((SUB / "split/sft_used_pmcids.txt").read_text().split())
    official_test = set((SUB / "split/test_pmcids.txt").read_text().split())
    all_ids = set(rubrics) - doctor_sft - official_test
    def pick(pool, n, salt):
        if len(pool) < n:
            raise ValueError(f"Too few eligible cases: {len(pool)}")
        return sorted(pool, key=lambda i: hashlib.sha256((salt + i).encode()).digest())[:n]
    train = pick(all_ids & fitting, n_train, "router-training-41-")
    test = pick(all_ids - development, n_test, "router-heldout-41-")
    assert not (set(test) & (development | doctor_sft | set(train)))
    ids = set(train + test)
    rows = {r["case_id"]: r for r in read_lines(PROFILES) if r["case_id"] in ids}
    if set(rows) != ids:
        raise ValueError(f"Missing standardized profiles: {ids - rows.keys()}")
    return train, test, rows, rubrics


@dataclass
class Case:
    ep: object
    rubric: dict
    aliases: list
    history: str
    known: set
    available: set


def make_case(row, rubric, cfg):
    profile = row["profile"]
    case = profile["Case_Profile"]
    initial = {k: case[k] for k in ("OSCE_Examination", "2_Initial_Dx")}
    flat = hospital.adapt_row({**row, "profile": {**profile, "Case_Profile": initial}}, {}, lines=True)
    ep = hospital.parse_profile(flat, cfg)
    facts = flat["OSCE_Examination"]["Patient_Actor"]
    public = []
    for k in ("Demographics", "Chief_Complaint", "History_of_Present_Illness", "Past_Medical_History",
              "Denied_Symptoms", "Medication_History", "Family_History"):
        public.extend(facts.get(k, []))
    public = public[:HISTORY_LIMIT]
    known = {f["fact_id"] for f in public}
    history = "\n".join(f["atomic_fact"] for f in public)
    if not history or not flat["diagnosis"]:
        raise ValueError(f"Case lacks presentation or reference: {ep.pmcid}")
    mapped = {rid for stages in ep.steps.values() for stage in stages for rid in stage}
    available = known | {ep.source_items[rid]["event_id"] for rid in mapped
                         if ep.source_items[rid].get("event_id") and ep.records[rid].findings.strip()}
    return Case(ep, rubric, list(dict.fromkeys(filter(None, [flat["diagnosis"], flat["orpha_name"]]))),
                history, known, available)


def compact(s):
    return " ".join(s.casefold().split())


class Workup:
    def __init__(self, case, cfg):
        self.case = case
        self.env = hospital.StagedEnv(cfg, case.ep)
        self.used = set()
        self.visible = []
        self.observed = set(case.known)
        self.decisions = []

    def public(self):
        previous = "\n".join(f"Workup {i + 1}: {obs}" for i, obs in enumerate(self.visible))
        return f"Patient history:\n{self.case.history}\n{previous}"

    def state(self, plan):
        return {"reasoning": plan, "turn": len(self.visible) + 1,
                "prior_history": [{"turn": 0, "answer": self.case.history}],
                "prior_workup": [{"turn": i + 1, "result": obs} for i, obs in enumerate(self.visible)]}

    def measurement(self):
        return key_evidence.measure_sources(self.case.rubric, self.case.ep.pmcid,
                                            self.case.available, self.observed, version=2)

    def execute(self, indices, actions, names):
        if any(i in self.used for i in indices):
            raise ValueError("Attempted repeat category")
        if not indices:
            self.visible.append("No examination or test ordered this round.")
            return {"verb": "Skip", "payload": [], "observation": self.visible[-1], "new_source_ids": []}
        cats = [actions[i] for i in indices]
        exams = [a.startswith(PE) for a in cats]
        if any(exams) != all(exams):
            raise ValueError("One hospital call cannot mix test and examination verbs")
        verb = "physical_examination" if all(exams) else "order_tests"
        payload = [a[len(PE):] if exam else a + ": " + name for a, exam, name in zip(cats, exams, names, strict=True)]
        error = self.env.validate(verb, payload, "workup", asks_used=0, must_end=False, wk_used=len(self.visible))
        if error:
            raise ValueError(f"Sampled action rejected: {verb} {payload}: {error}")
        raw, images, _ = self.env.execute(verb, payload)
        if images:
            raise ValueError("This protocol uses the written-report hospital")
        display = re.sub(r"\bPT-\d+\b", "patient", raw)[:OBSERVATION_CHARS]
        self.visible.append(display)
        self.used.update(indices)
        before = set(self.observed)
        for _, _, _, delivered in self.env._turn.values():
            for part in delivered:
                record = self.case.ep.records[part.rid]
                sid = self.case.ep.source_items[part.rid].get("event_id")
                if sid and record.findings.strip() and compact(record.findings) in compact(display):
                    self.observed.add(sid)
        return {"verb": verb, "payload": payload, "observation": display,
                "new_source_ids": sorted(self.observed - before)}


def shortlist(names, plan):
    tokens = lambda s: set(re.findall(r"[a-z0-9]+", s.casefold()))
    words = tokens(plan)
    # Exact mentions first. Short names get credit for matching all their terms.
    def relevance(name):
        ts = tokens(name)
        return (compact(name) in compact(plan), len(ts & words) / max(1, len(ts)) ** 0.5)
    return sorted(names, key=relevance, reverse=True)[:len(LETTERS)]


class LocalDoctor:
    def __init__(self, batch_size=8):
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration
        self.tokenizer = AutoTokenizer.from_pretrained(DOCTOR, local_files_only=True, padding_side="left")
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            DOCTOR, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).to("cuda").eval()
        self.model.requires_grad_(False)
        self.batch_size = batch_size
        self.cache = {}
        ids = [self.tokenizer.encode(letter, add_special_tokens=False) for letter in LETTERS]
        if any(len(i) != 1 for i in ids):
            raise ValueError("Option label is not one token")
        self.letter_ids = torch.tensor([i[0] for i in ids], device="cuda")

    @torch.inference_mode()
    def answer(self, prompts, mode, choices=None):
        n = len(prompts)
        if choices is None:
            choices = [0] * n
        keys = [(mode, p, k) for p, k in zip(prompts, choices, strict=True)]
        missing = sorted((k for k in dict.fromkeys(keys) if k not in self.cache), key=lambda k: len(k[1]))
        for offset in range(0, len(missing), self.batch_size):
            group = missing[offset:offset + self.batch_size]
            rendered = [self.tokenizer.apply_chat_template([{"role": "user", "content": key[1]}],
                           tokenize=False, add_generation_prompt=True) for key in group]
            x = self.tokenizer(rendered, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
            if mode == "choice":
                logits = self.model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, self.letter_ids]
                answers = [int(v[:key[2]].argmax()) for v, key in zip(logits, group)]
            else:
                size = PLAN_TOKENS if mode == "plan" else DX_TOKENS
                generated = self.model.generate(**x, do_sample=False, max_new_tokens=size, use_cache=True,
                                                pad_token_id=self.tokenizer.pad_token_id)
                answers = self.tokenizer.batch_decode(generated[:, x.input_ids.size(1):], skip_special_tokens=True)
                answers = [a.strip() for a in answers]
            self.cache.update(zip(group, answers, strict=True))
        return [self.cache[k] for k in keys]

    def plans(self, envs):
        prompts = [e.public() + "\nAs the treating doctor, give a brief clinical rationale and name the next "
                   "specific tests or examination findings you would request. Use one short sentence." for e in envs]
        return self.answer(prompts, "plan")

    def diagnoses(self, envs):
        prompts = [e.public() + "\nWhat single specific disease best explains this presentation and workup? "
                   "Answer with the disease name alone, in English." for e in envs]
        return self.answer(prompts, "diagnosis")

    def fill(self, envs, plans, picked, actions):
        entries = [[None] * len(inds) for inds in picked]
        prompts, options, positions = [], [], []
        for i, (e, plan, inds) in enumerate(zip(envs, plans, picked, strict=True)):
            for j, idx in enumerate(inds):
                a = actions[idx]
                if a.startswith(PE):
                    continue
                names = shortlist(e.env.catalog.tests(a), plan)
                listing = "\n".join(f"{letter}. {name}" for letter, name in zip(LETTERS, names))
                prompts.append(f"{e.public()}\nPlan: {plan}\nChoose one named test in {a}.\n{listing}\nAnswer with its letter only.")
                options.append(names)
                positions.append((i, j))
        answers = self.answer(prompts, "choice", list(map(len, options)))
        for (i, j), names, choice in zip(positions, options, answers, strict=True):
            entries[i][j] = names[choice]
        return entries


def dx_name(text):
    text = text.split("</reasoning>")[-1]
    text = re.sub(r"^.*?<action>\s*final_diagnosis\s*:\s*", "", text, flags=re.S | re.I)
    text = re.sub(r"^\s*(?:the (?:single )?(?:most likely|final|primary|best) diagnosis (?:is|would be)|"
                  r"(?:most likely |final |primary )?diagnosis\s*:|the patient has)\s*", "", text, flags=re.I)
    return re.split(r"\n|\||</action>|[.;]", text.strip().strip("*"))[0].strip(" \t*.'\"")


class DiagnosisScorer:
    """Primary endpoint accepts the reference name or an unambiguous exact ontology synonym."""

    def __init__(self):
        self.db = sqlite3.connect(ONTOLOGY.resolve().as_uri() + "?mode=ro", uri=True)

    @lru_cache(maxsize=8192)
    def concepts(self, name):
        result = set()
        for source in ("medgen", "ordo", "mondo"):
            rows = self.db.execute("SELECT DISTINCT cid FROM names WHERE src=? AND name_lower=? LIMIT 2",
                                   (source, name.casefold())).fetchall()
            if len(rows) == 1:
                result.add((source, rows[0][0]))
        return result

    def score(self, answer, aliases):
        pred = dx_name(answer)
        norm = lambda s: re.sub(r"[^a-z0-9]", "", s.casefold().replace("'s", ""))
        if pred and any(norm(pred) == norm(a) for a in aliases):
            return pred, True, "reference_name"
        if pred and any(self.concepts(pred) & self.concepts(a) for a in aliases):
            return pred, True, "ontology_synonym"
        return pred, False, "no_match"
