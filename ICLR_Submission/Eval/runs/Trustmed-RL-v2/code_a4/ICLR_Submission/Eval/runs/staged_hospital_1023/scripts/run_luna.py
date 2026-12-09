"""run_luna.py — staged_consult.main() behind one bridge and two observers. Nothing under Eval/code is edited.

    python run_luna.py --order-level hospital --test-catalog <json> --baseline --doctor-model M \
        --doctor-base-url http://127.0.0.1:18000/v1 --patient-model gpt-6-luna --profiles P --out DIR ...

Every flag is staged_consult's (and, after --baseline, run_baseline's). What this file adds:

1. BRIDGE — the patient's temperature. `sp_consult.LLMAgent.complete` sends `temperature` for every model whose
   name does not match `gpt-5|o<digit>`; the patient's is 0.4 and has no command-line flag. `gpt-6-luna` answers
   HTTP 400 to any value but the default (probed 2026-11-29: "'temperature' does not support 0.4 with this model.
   Only the default (1) value is supported."). A request of the PATIENT to a model matching `^gpt-6` goes out
   without `temperature`. Nothing else in that request changes, and no request of the doctor is touched.

2. OBSERVER — the dialogue. A saved record holds actions and returns, not the prompts, and a rejected answer is
   on record nowhere. Every exchange of every agent is appended to `<out>/dialogue.jsonl`: agent, model, phase,
   step, the request parameters as sent (no messages), the messages as sent with each picture replaced by a
   placeholder, the raw answer, seconds, attempts. `LUNA_DIALOGUE=last` keeps only the last message of each
   request (a full pass), `off` writes nothing; default `full`.

3. OBSERVER — the order audit. When an episode ends, one line goes to `<out>/order_audit.jsonl`: every record of
   the case (id, name, section, category, picture or not, shown upfront or not, the item keys and — at order
   level "hospital" — the orders that return it, how many units it has) and which unit went out under which
   order. It is what recall is computed from (`score_orders.py`).

The observers return what the wrapped call returns and write only their own two files; `trajectories.jsonl`,
`state/usage.jsonl`, `arm.json` and `summary.json` are written by the frozen code as always.

HOW. `run_baseline.main()` calls `sp_consult_baseline.install()`, which takes whatever `LLMAgent._create` and
`LLMAgent.complete` are at that moment as its originals; `staged_consult.install()` calls the module's
`_make_run_episode` and binds `StagedEnv`. So the four attributes are wrapped here, before `staged_consult.main()`.
The key pool and the batch gateway of sp_consult_baseline route patient requests around `_create`; the launcher
refuses to start when either is switched on.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2] / "code"
sys.dont_write_bytecode = True
sys.path.insert(0, str(CODE))

import sp_consult as S          # noqa: E402
import staged_consult as G      # noqa: E402

PATIENT_NO_TEMPERATURE = re.compile(r"^gpt-6")      # patient models that take the default temperature only
MODES = ("full", "last", "off")

_LOCK = threading.Lock()
_TL = threading.local()
_COUNT = {"patient_temperature_dropped": 0, "exchanges": 0, "audits": 0, "audit_errors": 0}


def _flag(name: str) -> str | None:
    argv = sys.argv
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


OUT = Path(_flag("--out")) if _flag("--out") else None
MODE = (os.environ.get("LUNA_DIALOGUE") or "full").strip().lower()


def _append(name: str, obj: dict) -> None:
    if OUT is None:
        return
    with _LOCK:
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _plain(content) -> tuple[str, int]:
    """A message's content as text, each picture as a placeholder; and how many pictures it carried."""
    if isinstance(content, str):
        return content, 0
    out, pictures = [], 0
    for part in content or []:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            out.append(str(part.get("text", "")))
        elif kind == "image_url":
            pictures += 1
            out.append("[picture attached]")
        else:
            out.append(f"[{kind or 'part'}]")
    return "\n".join(out), pictures


def _slim(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        text, pictures = _plain(m.get("content"))
        out.append({"role": m.get("role"), "text": text, **({"pictures": pictures} if pictures else {})})
    return out


# --- 1. the bridge, and the request parameters as sent ---------------------------------------------------------
_CREATE = S.LLMAgent._create


def create(self, kwargs: dict):
    if self.name == "patient" and PATIENT_NO_TEMPERATURE.match(str(self.model)) and "temperature" in kwargs:
        kwargs = {k: v for k, v in kwargs.items() if k != "temperature"}
        with _LOCK:
            _COUNT["patient_temperature_dropped"] += 1
    _TL.sent = {k: v for k, v in kwargs.items() if k != "messages"}
    _TL.attempts = getattr(_TL, "attempts", 0) + 1
    return _CREATE(self, kwargs)


# --- 2. the dialogue --------------------------------------------------------------------------------------------
_COMPLETE = S.LLMAgent.complete


def complete(self, messages: list[dict], pmcid: str, phase: str, step: int | None = None) -> str:
    if MODE == "off" or OUT is None:
        return _COMPLETE(self, messages, pmcid, phase, step)
    started = time.time()
    _TL.sent, _TL.attempts = None, 0
    shown = _slim(messages if MODE == "full" else messages[-1:])
    entry = {"ts": round(started, 1), "pmcid": pmcid, "agent": self.name, "model": self.model, "phase": phase,
             "step": step, "n_messages": len(messages), "messages": shown}
    try:
        raw = _COMPLETE(self, messages, pmcid, phase, step)
    except Exception as e:                                               # noqa: BLE001 — logged, then re-raised
        entry.update(error=str(e)[:800], seconds=round(time.time() - started, 2),
                     attempts=getattr(_TL, "attempts", 0), request=getattr(_TL, "sent", None))
        _append("dialogue.jsonl", entry)
        raise
    entry.update(raw=raw, seconds=round(time.time() - started, 2), attempts=getattr(_TL, "attempts", 0),
                 request=getattr(_TL, "sent", None))
    _append("dialogue.jsonl", entry)
    with _LOCK:
        _COUNT["exchanges"] += 1
    return raw


# --- 3. the order audit ----------------------------------------------------------------------------------------
_INIT = G.StagedEnv.__init__


def init(self, cfg, ep, swap_pool=()):
    _INIT(self, cfg, ep, swap_pool)
    _TL.env = self


def audit(env, rec: dict) -> dict:
    ep = env.ep
    steps = getattr(ep, "steps", None) or {}
    parts = getattr(ep, "parts", None)                    # order level "hospital": {item key: {rid: [part, ...]}}
    lines = getattr(ep, "lines", None) or {}
    orders_of = getattr(ep, "orders_of", None) or {}
    source = list(getattr(ep, "source_items", None) or [])
    keys_of: dict[int, list] = {}
    for key, stages in steps.items():
        for n, rids in enumerate(stages):
            for rid in rids:
                keys_of.setdefault(rid, []).append([key, n + 1, len(stages)])
    went: dict[int, list] = {}
    for (rid, part), item in env.units_out.items():
        went.setdefault(rid, []).append([part, item])
    records = []
    for i, r in enumerate(ep.records):
        item = source[i] if i < len(source) else {}
        records.append({
            "rid": r.rid, "name": r.name, "l1": r.l1, "category": r.category, "picture": bool(r.asset_path),
            "stage": (getattr(ep, "stage_of", None) or {}).get(r.rid),
            # dated before this presentation: listed with the history from the first turn on, at no order
            "prior": bool(G.is_prior(G.parse_timeline(item.get("timeline")))),
            "units": len(lines.get(r.rid) or [0]),
            "items": keys_of.get(r.rid, []),
            "orders": orders_of.get(r.rid, []),
            "returned": sorted(went.get(r.rid, [])),
        })
    return {"pmcid": rec.get("meta", {}).get("pmcid"), "order_level": getattr(ep, "order_level", None),
            "by_parts": parts is not None, "unlinked": list(getattr(ep, "unlinked", None) or []),
            "prior_lines": len(getattr(ep, "prior", None) or []),
            "items_with_records": sorted(steps), "records": records}


_MAKE = G._make_run_episode


def make(original):
    inner = _MAKE(original)

    def run_episode(cfg, row, doctor, patient, *args, **kwargs):
        _TL.env = None
        rec = inner(cfg, row, doctor, patient, *args, **kwargs)
        env = getattr(_TL, "env", None)
        if env is not None:
            try:
                _append("order_audit.jsonl", audit(env, rec))
                with _LOCK:
                    _COUNT["audits"] += 1
            except Exception as e:                                       # noqa: BLE001 — never costs the episode
                with _LOCK:
                    _COUNT["audit_errors"] += 1
                _append("order_audit.jsonl", {"pmcid": rec.get("meta", {}).get("pmcid"), "error": repr(e)[:500]})
        return rec
    return run_episode


def main() -> None:
    if MODE not in MODES:
        sys.exit(f"LUNA_DIALOGUE must be one of {MODES}, not {MODE!r}")
    for name in ("OPENAI_API_KEY_POOL", "TRUSTMED_DOCTOR_BATCH"):
        if (os.environ.get(name) or "").strip():
            sys.exit(f"run_luna: {name} is set — it routes requests around the seam the temperature bridge sits on")
    S.LLMAgent._create = create
    S.LLMAgent.complete = complete
    G.StagedEnv.__init__ = init
    G._make_run_episode = make
    if OUT is not None and not _flag("--dump-profiles"):
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "launcher.json").write_text(json.dumps({
            "launcher": str(Path(__file__).resolve()),
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "patient_no_temperature": PATIENT_NO_TEMPERATURE.pattern, "dialogue": MODE,
            "argv": sys.argv[1:]}, indent=1), encoding="utf-8")
    try:
        G.main()
    finally:
        print("run_luna:", json.dumps(_COUNT))


if __name__ == "__main__":
    main()
