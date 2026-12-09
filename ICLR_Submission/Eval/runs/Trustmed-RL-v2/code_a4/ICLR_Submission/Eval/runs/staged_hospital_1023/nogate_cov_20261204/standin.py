"""standin.py — a scripted doctor for testing the launcher with no GPU (`nogate_run.py --standin`).

It is no model and its answers mean nothing clinically: each call of an episode gets the next line of a fixed
script that walks through every kind of action the environment takes (an examination, an order with a copied
description and one category too many, a consultation when a study waits, a search when the prompt offers one, a
repeat, a final diagnosis). Nothing it produces is a result.
"""
from __future__ import annotations

import os
import re

# STANDIN_NO_FINAL=1: after the script the doctor orders these, one a turn, and never concludes by itself
MORE = ["Imaging/Computed tomography", "Imaging/Magnetic resonance imaging", "Imaging/Nuclear medicine",
        "Laboratory/Endocrinology", "Laboratory/Molecular genetics", "Imaging/Ultrasonography",
        "Laboratory/Immunology and autoantibodies", "Pathology/Surgical pathology", "Imaging/Fluoroscopy",
        "Laboratory/Liver and protein chemistry", "Laboratory/Enzymes and metabolic chemistry",
        "Diagnostic procedures/Gastrointestinal endoscopy", "Imaging/CT angiography and venography",
        "Laboratory/CSF and other body fluids", "Laboratory/Flow cytometry and immunophenotyping",
        "Diagnostic procedures/Image-guided sampling", "Physiologic/Gastrointestinal function"]
ASKS = ["When did the symptoms start, and how long does an episode last?",
        "Do you take any regular medication, and do you have any known heart disease?"]
AWAITING = re.compile(r"Studies awaiting interpretation:\s*\n(.*)")
CONSULT = re.compile(r"-> consult ([a-z_]+)")


def _say(reasoning: str, action: str) -> str:
    return f"<reasoning>\n{reasoning}\n</reasoning>\n<action>\n{action}\n</action>"


def answer(prompt: str, phase: str, calls: dict) -> str:
    """`calls`: this episode's counters, kept by the caller ({"history": n, "workup": n})."""
    n = calls.get(phase, 0)
    calls[phase] = n + 1
    if phase == "history":
        if n < len(ASKS):
            return _say("The onset and the drug history are still open.", "ask: " + ASKS[n])
        return _say("The history is covered. I will now proceed to the workup.", "begin_workup")
    if phase == "gate":                                  # only with --keep-gate
        return _say("The returned study matches the order.", "pass")
    if phase != "workup":
        return _say("The evidence supports an arrhythmia.", "final_diagnosis: Cardiac arrhythmia")
    waiting = AWAITING.search(prompt)
    dept = CONSULT.search(waiting.group(1)) if waiting else None
    if dept and n not in (0, 1):
        return _say(f"A study is waiting for its written interpretation; the {dept.group(1)} reading comes first.",
                    f"consult_specialist: {dept.group(1)}")
    script = [
        ("Palpitations: I will check the vital signs and examine the heart and the chest first.",
         # STANDIN_EXAM=<comma list>: the examination names exactly this list (a test of what an examination returns)
         "physical_examination: " + (os.environ.get("STANDIN_EXAM") or (
             "vital signs, general, cardiovascular"
             + (", respiratory, abdomen" if os.environ.get("STANDIN_EXAMS") else "")))),     # five systems: over every limit
        ("The rhythm is the open question. I will order a 12-lead ECG and a complete blood count now; a chest "
         "radiograph can wait.",
         # STANDIN_ORDER=<comma list>: the first order names exactly this list (a test of how a list is read)
         "order_tests: " + (os.environ.get("STANDIN_ORDER") or
                            "Physiologic/Cardiac rhythm testing — 12-lead electrocardiogram (ECG), Laboratory/Hematology, "
                            "Imaging/Radiography")),
        ("Structural heart disease is not excluded. I will order an echocardiogram and a chest X-ray.",
         "order_tests: Imaging/Echocardiography, Imaging/Radiography"),
        ("The returned tracing does not look like the study I ordered.", "abstention: mismatch — modality"),
        ("I am unsure of the diagnostic criteria; a literature search would settle it.",
         "search: What are the diagnostic criteria for Brugada syndrome on the electrocardiogram?"
         if "<action>search:" in prompt else "order_tests: Laboratory/Cardiac and muscle markers"),
        ("Electrolyte disturbance and myocardial injury must be excluded: I will order troponin and electrolytes.",
         "order_tests: Laboratory/Cardiac and muscle markers, Laboratory/Electrolytes and minerals"),
        ("I will repeat the blood count to be sure.", "order_tests: Laboratory/Hematology"),
    ]
    if n < len(script):
        return _say(*script[n])
    if os.environ.get("STANDIN_NO_FINAL"):               # order on until the workup turns are spent: the episode
        more = MORE[(n - len(script)) % len(MORE)]       # then ends on the concluding prompt (phase "conclude" above)
        return _say("One more study before I conclude.", "order_tests: " + more)
    return _say("The evidence supports an arrhythmia.", "final_diagnosis: Cardiac arrhythmia")
