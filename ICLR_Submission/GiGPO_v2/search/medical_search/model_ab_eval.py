#!/usr/bin/env python3
"""Paired downstream-model evaluation of the medical search tool.

One Qwen-generated raw query is shared by both arms. The control receives no
retrieved evidence; the treatment receives the current PubMed + StatPearls +
Wikipedia ranked evidence. ``--query-mode planned`` adds a gold-blind,
source-specific query-planning call before retrieval.
"""

import argparse
import concurrent.futures
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "mtmeddialog" / "src"), str(ROOT / "generate_dialog"), str(ROOT)]

from convert import load_cases_any  # noqa: E402
from medical_search import (  # noqa: E402
    execute_query_plan,
    parse_query_plan,
    rank_source_results,
    search_internet,
)
from medical_search.planning import (  # noqa: E402
    FOLLOWUP_SYSTEM_PROMPT,
    PLANNER_SYSTEM_PROMPT,
    followup_user_prompt,
    optimizer_user_prompt,
)
from medical_search.execution import format_evidence_prompt, select_evidence  # noqa: E402
from medical_search.ranking import merge_and_rank  # noqa: E402


QUERY_SYSTEM = """You formulate one literature-search query for a medical diagnosis.
Use only the clinical information supplied. Do not diagnose the patient and do
not invent candidate diseases. Return one concise query and nothing else."""

DIAGNOSIS_SYSTEM = """You are a diagnostic physician. Determine the most likely
diagnosis from the clinical information and the supplied retrieval context.
Return only <diagnosis>the diagnosis</diagnosis>."""

NO_EVIDENCE = "No external evidence was retrieved. Diagnose from the clinical information alone."


def clean_query(text: str) -> str:
    match = re.search(r"<search>(.*?)</search>", text or "", re.I | re.S)
    value = match.group(1) if match else (text or "")
    first_line = value.strip().splitlines()[0].strip().strip('"`')
    return " ".join(first_line.split())


def clean_diagnosis(text: str) -> str:
    match = re.search(r"<diagnosis>(.*?)</diagnosis>", text or "", re.I | re.S)
    return " ".join((match.group(1) if match else text or "").strip().split())


def query_conversation(case) -> list[dict]:
    return [
        {"role": "system", "content": QUERY_SYSTEM},
        {"role": "user", "content": f"Clinical information:\n{case.full_info()}"},
    ]


def planner_conversation(case, raw_query: str) -> list[dict]:
    direct_plan = {"search_topics": [{"topic": raw_query}]}
    return [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": optimizer_user_prompt(case.full_info(), direct_plan),
        },
    ]


def plan_quality_error(plan: dict, forbidden_candidates=()) -> str:
    """Return a concrete planner-quality error that can be sent back for repair."""

    candidates = plan["candidate_queries"]
    candidate_names = [" ".join(item["diagnosis"].lower().split()) for item in candidates]
    syndrome_names = {
        " ".join(item["topic"].lower().split()) for item in plan["syndrome_queries"]
    }
    if len(candidates) < 2:
        return "provide at least two distinct candidate diagnoses"
    if len(set(candidate_names)) != len(candidate_names):
        return "candidate diagnoses must not repeat each other or use duplicate names"
    overlap = sorted(syndrome_names & set(candidate_names))
    if overlap:
        return (
            "syndrome/mechanism topics must not repeat candidate diagnoses: "
            + ", ".join(overlap)
        )
    forbidden = {" ".join(str(name).lower().split()) for name in forbidden_candidates}
    repeated = sorted(set(candidate_names) & forbidden)
    if repeated:
        return "second-round candidates repeat first-round candidates: " + ", ".join(repeated)
    near_repeats = sorted(
        candidate
        for candidate in candidate_names
        if any(
            difflib.SequenceMatcher(None, candidate, old).ratio() >= 0.62
            for old in forbidden
        )
    )
    if near_repeats:
        return (
            "second-round candidates are near-duplicates of first-round diseases; "
            "choose genuinely different diagnoses: " + ", ".join(near_repeats)
        )
    return ""


def repair_planner_conversation(
    case, raw_query: str, previous_raw: str, error: str
) -> list[dict]:
    messages = planner_conversation(case, raw_query)
    messages[1]["content"] += (
        "\n\nYOUR PREVIOUS PLAN WAS INVALID:\n"
        + previous_raw
        + "\n\nVALIDATION ERROR:\n"
        + error
        + "\n\nReturn a corrected complete JSON object only. Preserve broad recall, "
          "include a plausible uncommon mimic, and obey every source rule."
    )
    return messages


def generate_query_plans(model, cases, queries, max_new: int, max_attempts: int = 3):
    """Generate, validate, and selectively repair query plans."""

    plans = [None] * len(cases)
    histories = [[] for _ in cases]
    pending = list(range(len(cases)))
    errors = [""] * len(cases)
    for attempt in range(max_attempts):
        if not pending:
            break
        messages = []
        for index in pending:
            if histories[index]:
                messages.append(
                    repair_planner_conversation(
                        cases[index], queries[index], histories[index][-1], errors[index]
                    )
                )
            else:
                messages.append(planner_conversation(cases[index], queries[index]))
        raw_batch = model.chat(
            messages,
            max_new=max_new,
            desc="query planning" if attempt == 0 else f"query planning repair {attempt}",
        )
        still_pending = []
        for index, raw in zip(pending, raw_batch):
            histories[index].append(raw)
            try:
                plan = parse_query_plan(raw)
                error = plan_quality_error(plan)
            except ValueError as exc:
                plan, error = None, str(exc)
            if error:
                errors[index] = error
                still_pending.append(index)
            else:
                plans[index] = plan
                errors[index] = ""
        pending = still_pending
    return plans, histories, errors


def followup_conversation(case, first_plan: dict, evidence_text: str) -> list[dict]:
    return [
        {"role": "system", "content": FOLLOWUP_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": followup_user_prompt(case.full_info(), first_plan, evidence_text),
        },
    ]


def repair_followup_conversation(
    case, first_plan: dict, evidence_text: str, previous_raw: str, error: str
) -> list[dict]:
    messages = followup_conversation(case, first_plan, evidence_text)
    messages[1]["content"] += (
        "\n\nYOUR PREVIOUS FOLLOW-UP PLAN WAS INVALID:\n" + previous_raw
        + "\n\nVALIDATION ERROR:\n" + error
        + "\n\nReturn corrected complete JSON only. Replace near-duplicate diseases "
          "with genuinely different uncommon mimics."
    )
    return messages


def generate_followup_plans(
    model, cases, first_plans, retrievals, max_new: int, max_attempts: int = 3
):
    """Generate one validated, non-repeating evidence-driven plan per case."""

    plans = [None] * len(cases)
    histories = [[] for _ in cases]
    errors = [""] * len(cases)
    pending = list(range(len(cases)))
    for attempt in range(max_attempts):
        if not pending:
            break
        messages = []
        for index in pending:
            if histories[index]:
                messages.append(repair_followup_conversation(
                    cases[index], first_plans[index], retrievals[index]["evidence"],
                    histories[index][-1], errors[index],
                ))
            else:
                messages.append(followup_conversation(
                    cases[index], first_plans[index], retrievals[index]["evidence"]
                ))
        raw = model.chat(
            messages, max_new=max_new,
            desc=("evidence follow-up planning" if attempt == 0
                  else f"evidence follow-up repair {attempt}"),
        )
        still_pending = []
        for index, text in zip(pending, raw):
            histories[index].append(text)
            try:
                plan = parse_query_plan(text)
                forbidden = [
                    item["diagnosis"]
                    for item in first_plans[index]["candidate_queries"]
                ]
                error = plan_quality_error(plan, forbidden_candidates=forbidden)
            except ValueError as exc:
                plan, error = None, str(exc)
            if error:
                errors[index] = error
                still_pending.append(index)
            else:
                plans[index] = plan
                errors[index] = ""
        pending = still_pending
    return plans, histories, errors


def merge_retrieval_rounds(first: dict, second: dict, first_plan: dict, second_plan: dict) -> dict:
    """Jointly rerank two retrieval rounds under the unchanged context budget."""

    occurrences = first["evidence_occurrences"] + second["evidence_occurrences"]
    ranking_query = " ".join(
        [
            first_plan["clinical_question"], second_plan["clinical_question"],
            first_plan["phenotype_query"], second_plan["phenotype_query"],
            *first_plan["key_findings"], *second_plan["key_findings"],
        ]
    )
    evidence = merge_and_rank(occurrences, ranking_query)
    selection_plan = {
        "clinical_question": ranking_query,
        "phenotype_query": second_plan["phenotype_query"],
        "key_findings": first_plan["key_findings"] + second_plan["key_findings"],
    }
    selected = select_evidence(
        selection_plan, evidence,
        max_documents=3, max_chars_per_document=800, max_total_chars=3000,
    )
    evidence_text = format_evidence_prompt(selected)
    return {
        "rounds": [first, second],
        "search_budget": {
            "planned_calls": (
                first["search_budget"]["planned_calls"]
                + second["search_budget"]["planned_calls"]
            ),
            "results_per_call": first["search_budget"]["results_per_call"],
        },
        "evidence_occurrences": occurrences,
        "ranked_evidence": evidence,
        "selected_evidence": selected,
        "evidence_text": evidence_text,
        "evidence": evidence_text,
        "errors": first["errors"] + second["errors"],
        "all_failed": first["all_failed"] and second["all_failed"],
        "latency_seconds": first["latency_seconds"] + second["latency_seconds"],
    }


def diagnostic_plan_context(first_plan: Optional[dict], followup_plan: Optional[dict]) -> str:
    """Compact planner hypotheses for the diagnosis model; never include gold."""

    rounds = []
    for label, plan in (("first", first_plan), ("follow-up", followup_plan)):
        if not plan:
            continue
        rounds.append({
            "round": label,
            "candidates": [
                {"diagnosis": item["diagnosis"], "rationale": item["rationale"]}
                for item in plan["candidate_queries"]
            ],
        })
    return json.dumps(rounds, ensure_ascii=False) if rounds else "Not available"


def diagnosis_conversation(
    case, query: str, evidence: str, plan_context: str = "Not available"
) -> list[dict]:
    return [
        {"role": "system", "content": DIAGNOSIS_SYSTEM},
        {
            "role": "user",
            "content": (
                f"Clinical information:\n{case.full_info()}\n\n"
                f"Search query:\n{query}\n\n"
                "Search-planner hypotheses (unverified; reject any that conflict "
                f"with the case):\n{plan_context}\n\nRetrieval context:\n{evidence}"
            ),
        },
    ]


def retrieve(case, query: str, limit: int, plan: Optional[dict] = None) -> dict:
    started = time.monotonic()
    excluded_pmcids = [case.source_pmcid] if case.source_pmcid else []
    excluded_pmids = [case.source_pmid] if case.source_pmid else []
    if plan is not None:
        found = execute_query_plan(
            plan,
            limit=limit,
            exclude_pmcids=excluded_pmcids,
            exclude_pmids=excluded_pmids,
        )
        # Keep planned and raw retrieval arms under the same diagnosis-context
        # budget. execute_query_plan's library defaults are intentionally larger.
        selected = select_evidence(
            plan,
            found["evidence"],
            max_documents=3,
            max_chars_per_document=800,
            max_total_chars=3000,
        )
        found["selected_evidence"] = selected
        found["evidence_text"] = format_evidence_prompt(selected)
        return {
            **found,
            # Match the raw retrieval contract consumed by diagnosis_conversation.
            # Keep the full structured list under an explicit audit-only key.
            "ranked_evidence": found["evidence"],
            "evidence": found["evidence_text"],
            "latency_seconds": round(time.monotonic() - started, 3),
        }
    found = search_internet(
        query,
        limit=limit,
        exclude_pmcids=excluded_pmcids,
        exclude_pmids=excluded_pmids,
    )
    ranked = rank_source_results(
        query, found["sources"], max_documents=3,
        max_chars_per_document=800, max_total_chars=3000,
    )
    return {
        "evidence": ranked["evidence_text"],
        "sources": found["sources"],
        "errors": found.get("errors", []),
        "all_failed": found.get("all_failed", False),
        "latency_seconds": round(time.monotonic() - started, 3),
    }


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-path", type=Path, default=ROOT / "Dataset/profiles_test.jsonl")
    p.add_argument("--n-cases", type=int, default=10)
    p.add_argument("--model-id", default="Qwen/Qwen3-VL-8B-Instruct")
    p.add_argument("--backend", choices=["api", "local"], default="api")
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model-batch", type=int, default=16)
    p.add_argument("--search-workers", type=int, default=5)
    p.add_argument("--results-per-source", type=int, default=10)
    p.add_argument("--query-mode", choices=["raw", "planned"], default="raw")
    p.add_argument("--planner-max-new", type=int, default=1024)
    p.add_argument("--search-rounds", type=int, choices=[1, 2], default=1)
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args()


def main():
    args = arguments()
    from llm import make_llm

    if args.backend == "api":
        os.environ.setdefault("OPENAI_API_KEY", "local-vllm")
        os.environ["OPENAI_BASE_URL"] = args.base_url
    cases = load_cases_any(args.data_path, args.n_cases)
    model = make_llm(args.model_id, args.model_batch, args.backend, False)

    raw_queries = model.chat(
        [query_conversation(case) for case in cases], max_new=96, desc="query"
    )
    queries = [clean_query(raw) for raw in raw_queries]
    if any(not query for query in queries):
        raise RuntimeError("model returned an empty search query")

    plans = [None] * len(cases)
    planner_raw = [[] for _ in cases]
    planner_errors = [""] * len(cases)
    if args.query_mode == "planned":
        plans, planner_raw, planner_errors = generate_query_plans(
            model, cases, queries, max_new=args.planner_max_new
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.search_workers) as pool:
        retrievals = list(pool.map(
            lambda item: retrieve(item[0], item[1], args.results_per_source, item[2]),
            zip(cases, queries, plans),
        ))

    followup_plans = [None] * len(cases)
    followup_raw = [[] for _ in cases]
    followup_errors = [""] * len(cases)
    if args.query_mode == "planned" and args.search_rounds == 2:
        followup_plans, followup_raw, followup_errors = generate_followup_plans(
            model, cases, plans, retrievals, max_new=args.planner_max_new
        )

        def second_round(item):
            case, query, plan = item
            return (
                retrieve(case, query, args.results_per_source, plan)
                if plan is not None else None
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=args.search_workers) as pool:
            second_retrievals = list(pool.map(
                second_round,
                zip(cases, queries, followup_plans),
            ))
        retrievals = [
            (merge_retrieval_rounds(first, second, first_plan, second_plan)
             if second is not None else first)
            for first, second, first_plan, second_plan in zip(
                retrievals, second_retrievals, plans, followup_plans
            )
        ]

    control_raw = model.chat(
        [diagnosis_conversation(c, q, NO_EVIDENCE) for c, q in zip(cases, queries)],
        max_new=128, desc="control diagnosis",
    )
    treatment_raw = model.chat(
        [
            diagnosis_conversation(
                c, q, r["evidence"], diagnostic_plan_context(plan, followup)
            )
            for c, q, r, plan, followup in zip(
                cases, queries, retrievals, plans, followup_plans
            )
        ],
        max_new=128, desc="treatment diagnosis",
    )

    args.out.mkdir(parents=True, exist_ok=True)
    common = [
        {
            "idx": case.idx,
            "query": query,
            "query_raw": raw_query,
            "query_mode": args.query_mode,
            "query_plan": plan,
            "query_plan_raw": plan_raw,
            "query_plan_error": plan_error,
            "followup_query_plan": followup_plan,
            "followup_query_plan_raw": followup_plan_raw,
            "followup_query_plan_error": followup_error,
            "gold_dx": case.diagnosis,
            "source_pmcid": case.source_pmcid,
            "retrieval": retrieval,
        }
        for case, query, raw_query, plan, plan_raw, plan_error, followup_plan,
            followup_plan_raw, followup_error, retrieval in zip(
            cases, queries, raw_queries, plans, planner_raw,
            planner_errors, followup_plans, followup_raw, followup_errors, retrievals
        )
    ]
    control = [
        {**row, "pred": clean_diagnosis(raw), "raw": raw, "arm": "control"}
        for row, raw in zip(common, control_raw)
    ]
    treatment = [
        {**row, "pred": clean_diagnosis(raw), "raw": raw, "arm": "medical"}
        for row, raw in zip(common, treatment_raw)
    ]
    for name, rows in (("control", control), ("medical", treatment)):
        directory = args.out / name
        directory.mkdir(exist_ok=True)
        (directory / "gen.json").write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (args.out / "paired.json").write_text(
        json.dumps(
            [{"idx": a["idx"], "query": a["query"],
              "query_mode": a["query_mode"], "query_plan": a["query_plan"],
              "query_plan_raw": a["query_plan_raw"], "gold_dx": a["gold_dx"],
              "query_plan_error": a["query_plan_error"],
              "followup_query_plan": a["followup_query_plan"],
              "followup_query_plan_raw": a["followup_query_plan_raw"],
              "followup_query_plan_error": a["followup_query_plan_error"],
              "control_pred": a["pred"], "medical_pred": b["pred"],
              "retrieval": b["retrieval"]} for a, b in zip(control, treatment)],
            ensure_ascii=False, indent=2,
        ), encoding="utf-8",
    )
    print(f"wrote paired A/B for {len(cases)} cases to {args.out}")


if __name__ == "__main__":
    main()
