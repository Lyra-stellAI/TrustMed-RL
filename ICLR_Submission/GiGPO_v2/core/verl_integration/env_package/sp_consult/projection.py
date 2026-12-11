"""Action projection for the sp_consult env package.

verl-agent projections normalize raw LLM text into env actions and flag
invalid ones so the trainer can penalize them. sp_consult keeps the PARSING
and VALIDATION env-side (`parse_doctor` + `Env.validate` run inside the
episode; an invalid action forfeits the turn), so the projection is the
identity. The validity FLAG, however, is emitted by envs.py per row
(`is_action_valid = not forfeit`, from the gym's info["forfeit"]) so that
under PEN_LOCAL=1 (2026-09-08, plan section 5) the fork's
`apply_invalid_action_penalty` charges the forfeit on that row alone; the env
then emits no penalty in the trainer-facing reward. PEN_LOCAL=0 is the
pre-v5 path (penalty in the env reward, trainer flag off).
"""

from __future__ import annotations


def sp_consult_projection(raw_texts: list[str]) -> tuple[list[str], list[int]]:
    return list(raw_texts), [1] * len(raw_texts)
