#!/usr/bin/env python3
"""GiGPO-side fork patches for langfengQ/verl-agent@20bd331 — apply AFTER patch_fork.py.

Folds the on-box scripts that the 2026-08-27 2B pilot ran by hand
(Long-Horizon/results/pilot_box/remote_patches.py, remote_patches_v2.py,
remote_patch8fix.py) into one idempotent, anchor-checked script:

  P10-telemetry  gigpo/core_gigpo.py     per-step group telemetry -> $GIGPO_TELEMETRY (jsonl)
  P11            rollout_loop.py         anchor_obs = the ACTING step's anchor (post-env.step infos),
                                         not the pre-step obs (off-by-one that poisons A^S groups)
  P13a           ray_trainer.py          stamp adjust_batch's random duplicate rows as pad_dup
  P13b           ray_trainer.py          GiGPO branch: dups get singleton uid/traj_uid/anchor, and
                                         their advantages/returns are zeroed
  P10b           ray_trainer.py          package Patch 10 advantages.jsonl ledger also records pad_dup
  P8fix          ray_trainer.py          package Patch 8 metrics sidecar -> per-value-safe serializer

  P12b           core_algos.py + core_gigpo.py   per-trajectory episode baseline (paper Eq. 3) in
                                         BOTH estimators (2026-08-28; the length-weighted default
                                         over-credited short winners, codex GiGPO review H2)
  P13c           ray_trainer.py          GRPO branch gets the P13b pad-dup treatment too
  P8b            dp_actor.py             actor/kl_loss appended (mean over micro-batches), not
                                         overwritten by the last micro-batch (codex KL review C1)
  P14a           dp_actor.py             mixed text/image micro-batch gather of multi_modal_inputs
                                         (= "11a" of the 08-27 8B plan, renumbered); unlocks PPO_MICRO>1.
                                         Unit test: core/tests/test_patch14a_mm_gather.py (no GPU)
  P28            rollout_loop.py +       a prompt over data.max_prompt_length ABORTS that episode (its rows
                 ray_trainer.py          are dropped, the env is closed) instead of killing the run; never
                                         truncates; rollout/prompt_overflow_aborts + prompt_overflow.jsonl
                                         (2026-09-12). Test: core/tests/test_prompt_overflow_abort.py

NOT folded, deliberately:
  14b/14c (dynamic token-budget micro-batches; optional optimizer in ckpt): deferred by the
      08-27 consolidation (C1: 14b's bare-dict micro-batch crashes update_policy).
  Pilot Patch 2a/2b (phase scheduler + loop guard): the paired GRPO arm runs without them.

GRPO code paths are untouched: P11 writes a key adv_estimator=grpo never reads,
P13b lives inside the GiGPO branch, P13a only adds a flag array, P8fix/P10/P10b
are observability. Known residual (codex H1): pad_dup rows still carry weight in
the entropy (coeff 0.001) and KL (coeff 0.01) terms; zeroing their response_mask
would NaN a micro=1 step, so it is documented, not patched -- the GRPO arm keeps
those rows unmasked in the pg term as well.

    python3 patch_fork_extra.py --fork /workspace/verl-agent          # apply (idempotent)
    python3 patch_fork_extra.py --fork /workspace/verl-agent --check  # anchors only, no writes

Every anchor must occur exactly once BEFORE any file is written; each edited
file is ast-parsed after the edit.
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

NL = chr(10)

# ----------------------------------------------------------------------------
# P11: rollout_loop anchor alignment
# ----------------------------------------------------------------------------
P11_ANCHOR = "            if 'tool_calling' in infos[0]:"
P11_INSERT = (
    "            # Patch 11: row t's action was decided in the state the env\n"
    "            # stamped in THIS step's info; the pre-step obs carried the\n"
    "            # PREVIOUS step's anchor (off-by-one that poisons A^S groups).\n"
    "            batch.non_tensor_batch['anchor_obs'] = np.array(\n"
    "                [((info.get('anchor_obs') if isinstance(info, dict) else None)\n"
    "                  or ('noanchor:%d' % _pi))\n"
    "                 for _pi, info in enumerate(infos)], dtype=object)\n\n")

# ----------------------------------------------------------------------------
# P12: per-trajectory episode baseline
# ----------------------------------------------------------------------------
P12_OLD = "                        compute_mean_std_cross_steps: bool = True,"
P12_NEW = ("                        compute_mean_std_cross_steps: bool = False,"
           "  # Patch 12: per-trajectory A^E baseline (paper Eq.3); True"
           " length-weights R_i by trajectory length")

# ----------------------------------------------------------------------------
# P10-telemetry: core_gigpo group telemetry
# ----------------------------------------------------------------------------
P10_ANCHOR = ("    scores = episode_advantages + step_advantage_w * step_advantages\n"
              "    return scores, scores")
P10_NEW = (
    "    scores = episode_advantages + step_advantage_w * step_advantages\n"
    "    try:  # Patch 10: per-step group telemetry for collapse/hacking forensics\n"
    "        import os as _os, json as _json\n"
    "        _path = _os.environ.get(\"GIGPO_TELEMETRY\")\n"
    "        if _path:\n"
    "            _mask = response_mask.sum(-1).clamp(min=1)\n"
    "            _row_ret = token_level_rewards.sum(-1).tolist()\n"
    "            _ae = (episode_advantages.sum(-1) / _mask).tolist()\n"
    "            _asv = (step_advantages.sum(-1) / _mask).tolist()\n"
    "            _groups = {}\n"
    "            for _i in range(len(_row_ret)):\n"
    "                _g = _groups.setdefault(str(index[_i]), {\"traj\": [], \"ret\": [], \"ae\": [], \"as\": []})\n"
    "                _g[\"traj\"].append(str(traj_index[_i]))\n"
    "                _g[\"ret\"].append(round(_row_ret[_i], 4))\n"
    "                _g[\"ae\"].append(round(_ae[_i], 4))\n"
    "                _g[\"as\"].append(round(_asv[_i], 4))\n"
    "                _g.setdefault(\"row\", []).append(_i)  # Patch 10c: batch row = join key with advantages.jsonl\n"
    "            from collections import Counter as _C\n"
    "            _sg = _C(step_group_uids.tolist() if hasattr(step_group_uids, \"tolist\") else list(step_group_uids))\n"
    "            _sizes = _C(_sg.values())\n"
    "            _mb = response_mask.bool()\n"
    "            _line = {\"n_rows\": len(_row_ret), \"groups\": _groups,\n"
    "                     \"step_groups\": {\"distinct\": len(_sg),\n"
    "                                      \"collided\": sum(1 for _v in _sg.values() if _v >= 2),\n"
    "                                      \"sizes\": {str(_k): _v for _k, _v in sorted(_sizes.items())}},\n"
    "                     \"batch\": {\"adv_mean\": float(scores[_mb].mean()),\n"
    "                                \"adv_std\": float(scores[_mb].std()),\n"
    "                                \"adv_max\": float(scores[_mb].max()),\n"
    "                                \"adv_min\": float(scores[_mb].min()),\n"
    "                                \"as_nonzero_rows\": int(sum(1 for _x in _asv if abs(_x) > 1e-9))},\n"
    "                     \"timing_s\": ({\"ae\": round(_t22b - _t22a, 5), \"grouping\": round(_t22c - _t22b, 5), \"as\": round(_t22d - _t22c, 5)} if \"_t22d\" in dir() else {})}\n"
    "            with open(_path, \"a\") as _f:\n"
    "                _f.write(_json.dumps(_line) + chr(10))\n"
    "    except Exception:\n"
    "        pass\n"
    "    return scores, scores")

# ----------------------------------------------------------------------------
# P12c (2026-09-08, plan section 5 / gpt-5.6-sol review G3): with PEN_LOCAL=1 the
# fork's apply_invalid_action_penalty lowers the invalid ROW's episode score by
# coef. P12b takes one score per trajectory = the FIRST row met in batch order --
# which, after _balance_batch reorders rows by token length, can be an invalid
# row, so `term - coef` leaks into the group mean/std and every legal row's A^E.
# One vote per trajectory = the MAX over its rows: all rows carry the episode
# return, invalid rows carry return - coef, so the max is the unpenalised
# return whenever the trajectory has one legal row. Row-level normalisation
# below is untouched (the invalid row still lands coef/std lower).
# ----------------------------------------------------------------------------
_P12C_LOOP_OLD = ('    seen_pairs = set()\n'
                  '    with torch.no_grad():\n'
                  '        bsz = scores.shape[0]\n'
                  '        for i in range(bsz):\n'
                  '            if (index[i], traj_index[i]) in seen_pairs:\n'
                  '                continue\n'
                  '            id2score[index[i]].append(scores[i])\n'
                  '            if not compute_mean_std_cross_steps:\n'
                  '                seen_pairs.add((index[i], traj_index[i]))\n')
_P12C_LOOP_NEW = ('    seen_pairs = set()\n'
                  '    with torch.no_grad():\n'
                  '        bsz = scores.shape[0]\n'
                  '        _traj_best = {}  # Patch 12c: one vote per trajectory = its UNPENALISED score\n'
                  '        for i in range(bsz):\n'
                  '            if compute_mean_std_cross_steps:\n'
                  '                id2score[index[i]].append(scores[i])\n'
                  '                continue\n'
                  '            _k = (index[i], traj_index[i])\n'
                  '            if _k not in _traj_best or scores[i] > _traj_best[_k]:\n'
                  '                _traj_best[_k] = scores[i]\n'
                  '        if not compute_mean_std_cross_steps:\n'
                  '            for (_idx, _t), _v in _traj_best.items():\n'
                  '                id2score[_idx].append(_v)\n')
_P12C_GRPO_PREFIX = ('            shape is (bs, response_length)\n'
                     '    """\n'
                     '    scores = token_level_rewards.sum(dim=-1)\n'
                     '\n'
                     '    id2score = defaultdict(list)\n'
                     '    id2mean = {}\n'
                     '    id2std = {}\n')
P12C_GRPO_OLD = _P12C_GRPO_PREFIX + _P12C_LOOP_OLD      # the GRPO estimator's loop (unique with its docstring tail)
P12C_GRPO_NEW = _P12C_GRPO_PREFIX + _P12C_LOOP_NEW
P12C_GIGPO_OLD = _P12C_LOOP_OLD                          # core_gigpo.py has exactly one such loop
P12C_GIGPO_NEW = _P12C_LOOP_NEW

# ----------------------------------------------------------------------------
# P10c (2026-09-08, review G4/G14): the two ledgers get a stable join key (batch
# row position) and the per-row validity flag / post-penalty step return, so a
# forfeit row's A^E/A^S deduction can be read off the run without a fork change
# to the estimator's signature.
# ----------------------------------------------------------------------------
P10C1_OLD = '                _g["as"].append(round(_asv[_i], 4))\n'
P10C1_NEW = ('                _g["as"].append(round(_asv[_i], 4))\n'
             '                _g.setdefault("row", []).append(_i)  # Patch 10c: batch row = join key with advantages.jsonl\n')
P10C2_OLD = '                            _pd = batch.non_tensor_batch.get("pad_dup")  # Patch 10b'
P10C2_NEW = ('                            _pd = batch.non_tensor_batch.get("pad_dup")  # Patch 10b\n'
             '                            _va = batch.non_tensor_batch.get("is_action_valid")  # Patch 10c\n'
             '                            _sr = batch.batch.get("step_rewards") if hasattr(batch.batch, "get") else None')
P10C3_OLD = '                                        "pad_dup": (bool(_pd[_i]) if _pd is not None else False)}) + chr(10))'
P10C3_NEW = ('                                        "pad_dup": (bool(_pd[_i]) if _pd is not None else False),\n'
             '                                        "row": _i,\n'
             '                                        "valid": (bool(_va[_i]) if _va is not None else True),\n'
             '                                        "step_ret": (float(_sr[_i]) if _sr is not None else None)}) + chr(10))')

# ----------------------------------------------------------------------------
# P13a: stamp adjust_batch pad duplicates
# ----------------------------------------------------------------------------
P13A_OLD = "                    batch = adjust_batch(self.config, batch)"
P13A_NEW = (
    "                    _pre_adjust_bs = len(batch)  # Patch 13a\n"
    "                    batch = adjust_batch(self.config, batch)\n"
    "                    # Patch 13a: adjust_batch pads by CONCATENATING random\n"
    "                    # duplicate rows at the END; stamp them so advantage\n"
    "                    # grouping can exclude them (the flag array permutes\n"
    "                    # together with the batch under balance_batch).\n"
    "                    import numpy as _np13\n"
    "                    _flags = _np13.zeros(len(batch), dtype=bool)\n"
    "                    if len(batch) > _pre_adjust_bs:\n"
    "                        _flags[_pre_adjust_bs:] = True\n"
    "                    batch.non_tensor_batch['pad_dup'] = _flags")

# ----------------------------------------------------------------------------
# P13b: keep dups out of GiGPO groups + zero their advantage
# ----------------------------------------------------------------------------
P13B_OLD = (
    "    elif adv_estimator == AdvantageEstimator.GiGPO:\n"
    "        advantages, returns = core_gigpo.compute_gigpo_outcome_advantage(\n"
    "            token_level_rewards=data.batch['token_level_rewards'], # for episode group reward computing\n"
    "            step_rewards=data.batch['step_rewards'], # for step group reward computing\n"
    "            response_mask=data.batch['response_mask'],\n"
    "            anchor_obs=data.non_tensor_batch['anchor_obs'],\n"
    "            index=data.non_tensor_batch['uid'],\n"
    "            traj_index=data.non_tensor_batch['traj_uid'],\n"
    "            step_advantage_w=step_advantage_w,\n"
    "            mode=gigpo_mode,\n"
    "            enable_similarity=gigpo_enable_similarity,\n"
    "            similarity_thresh=gigpo_similarity_thresh,\n"
    "            )\n"
    "        data.batch['advantages'] = advantages\n"
    "        data.batch['returns'] = returns")
P13B_NEW = (
    "    elif adv_estimator == AdvantageEstimator.GiGPO:\n"
    "        # Patch 13b: adjust_batch duplicates (pad_dup) must not sit inside\n"
    "        # real episode/step groups (they would double-weight their source\n"
    "        # row's return in every baseline). Give them singleton identities,\n"
    "        # then zero their advantage so they contribute no gradient.\n"
    "        _uid = data.non_tensor_batch['uid']\n"
    "        _tid = data.non_tensor_batch['traj_uid']\n"
    "        _aob = data.non_tensor_batch['anchor_obs']\n"
    "        _pad = data.non_tensor_batch.get('pad_dup')\n"
    "        if _pad is not None and _pad.any():\n"
    "            import numpy as _np13\n"
    "            _uid = _np13.array([('%s#pad%d' % (u, i)) if _pad[i] else u\n"
    "                                for i, u in enumerate(_uid)], dtype=object)\n"
    "            _tid = _np13.array([('%s#pad%d' % (t, i)) if _pad[i] else t\n"
    "                                for i, t in enumerate(_tid)], dtype=object)\n"
    "            _aob = _np13.array([('pad:%d' % i) if _pad[i] else a\n"
    "                                for i, a in enumerate(_aob)], dtype=object)\n"
    "        advantages, returns = core_gigpo.compute_gigpo_outcome_advantage(\n"
    "            token_level_rewards=data.batch['token_level_rewards'], # for episode group reward computing\n"
    "            step_rewards=data.batch['step_rewards'], # for step group reward computing\n"
    "            response_mask=data.batch['response_mask'],\n"
    "            anchor_obs=_aob,\n"
    "            index=_uid,\n"
    "            traj_index=_tid,\n"
    "            step_advantage_w=step_advantage_w,\n"
    "            mode=gigpo_mode,\n"
    "            enable_similarity=gigpo_enable_similarity,\n"
    "            similarity_thresh=gigpo_similarity_thresh,\n"
    "            )\n"
    "        if _pad is not None and _pad.any():\n"
    "            import torch as _t13\n"
    "            _pm = _t13.from_numpy(_pad.astype('bool')).to(advantages.device)\n"
    "            advantages = advantages.masked_fill(_pm.unsqueeze(-1), 0.0)\n"
    "            returns = returns.masked_fill(_pm.unsqueeze(-1), 0.0)\n"
    "        data.batch['advantages'] = advantages\n"
    "        data.batch['returns'] = returns")

# ----------------------------------------------------------------------------
# P8fix: per-value-safe metrics serializer (rewrites the package Patch 8 block)
# ----------------------------------------------------------------------------
P8_START = "                try:  # Patch 8"
P8_END = "                except Exception:\n                    pass"
P8_NEW = (
    "                try:  # Patch 8: metrics sidecar for offline curves (per-value safe)\n"
    "                    import json as _json, os as _os\n"
    "                    _d = self.config.trainer.default_local_dir\n"
    "                    _os.makedirs(_d, exist_ok=True)\n"
    "                    _row = {\"step\": int(self.global_steps)}\n"
    "                    for _k, _v in metrics.items():\n"
    "                        try:\n"
    "                            _row[_k] = float(_v)\n"
    "                        except Exception:\n"
    "                            try:\n"
    "                                _row[_k] = str(_v)[:200]\n"
    "                            except Exception:\n"
    "                                pass\n"
    "                    with open(_os.path.join(_d, \"metrics.jsonl\"), \"a\") as _f:\n"
    "                        _f.write(_json.dumps(_row) + chr(10))\n"
    "                except Exception:\n"
    "                    pass")
P8_MARKER = "Patch 8: metrics sidecar for offline curves (per-value safe)"


class Edit:
    def __init__(self, name: str, rel: str, marker: str, find: str, repl: str,
                 optional: bool = False):
        self.name, self.rel, self.marker, self.find, self.repl = name, rel, marker, find, repl
        self.optional = optional                    # skip (not fatal) when the anchor is absent

    def status(self, fork: Path) -> tuple[str, int]:
        txt = (fork / self.rel).read_text(encoding="utf-8")
        if self.marker in txt:
            return "already", 0
        n = txt.count(self.find)
        if n == 0 and self.optional:
            return "skip", 0
        return "pending", n


# ----------------------------------------------------------------------------
# P10b: advantages.jsonl (package Patch 10 in ray_trainer) records pad_dup per row
# ----------------------------------------------------------------------------
P10B1_OLD = '                            _tuid = batch.non_tensor_batch.get("traj_uid")'
P10B1_NEW = ('                            _tuid = batch.non_tensor_batch.get("traj_uid")\n'
             '                            _pd = batch.non_tensor_batch.get("pad_dup")  # Patch 10b\n'
             '                            _va = batch.non_tensor_batch.get("is_action_valid")  # Patch 10c\n'
             '                            _sr = batch.batch.get("step_rewards") if hasattr(batch.batch, "get") else None')
P10B2_OLD = '                                        "resp_len": _n}) + chr(10))'
P10B2_NEW = ('                                        "resp_len": _n,\n'
             '                                        "pad_dup": (bool(_pd[_i]) if _pd is not None else False),\n'
             '                                        "row": _i,\n'
             '                                        "valid": (bool(_va[_i]) if _va is not None else True),\n'
             '                                        "step_ret": (float(_sr[_i]) if _sr is not None else None)}) + chr(10))')

# ----------------------------------------------------------------------------
# P12b (2026-08-28, codex GiGPO review H2 + KL review): per-trajectory episode
# baseline (paper Eq. 3) for BOTH estimators. The fork copies the episode return
# onto every step row and, with compute_mean_std_cross_steps=True, lets every row
# into the per-uid mean/std (length-weighted baseline: a 6-turn winner in a
# [5..23]-turn group got A^E +2.95 instead of +1.82 in the 20-step run). The flag
# is not a config key, so both defaults flip here; GRPO and GiGPO stay identical.
# ----------------------------------------------------------------------------
P12B_GRPO_OLD = ('    compute_mean_std_cross_steps: bool = True,\n'
                 '):\n'
                 '    """\n'
                 '    Compute advantage for GRPO, operating only on Outcome reward')
P12B_GRPO_NEW = ('    compute_mean_std_cross_steps: bool = False,  # Patch 12b: per-trajectory baseline (paper Eq.3), same as GiGPO A^E\n'
                 '):\n'
                 '    """\n'
                 '    Compute advantage for GRPO, operating only on Outcome reward')
P12B_GIGPO_OLD = "                        compute_mean_std_cross_steps: bool = True,"
P12B_GIGPO_NEW = ("                        compute_mean_std_cross_steps: bool = False,"
                  "  # Patch 12b: per-trajectory A^E baseline (paper Eq.3), same as the GRPO estimator")

# ----------------------------------------------------------------------------
# P13c (codex GiGPO review H3): the GRPO branch gets the same pad-dup treatment
# as P13b -- dups out of the group baseline, advantages/returns zeroed.
# ----------------------------------------------------------------------------
P13C_OLD = (
    "        # Call compute_grpo_outcome_advantage with parameters matching its definition\n"
    "        advantages, returns = core_algos.compute_grpo_outcome_advantage(\n"
    "            token_level_rewards=data.batch[\"token_level_rewards\"],\n"
    "            response_mask=grpo_calculation_mask,\n"
    "            index=data.non_tensor_batch[\"uid\"],\n"
    "            traj_index=data.non_tensor_batch['traj_uid'],\n"
    "            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,\n"
    "        )\n"
    "        data.batch[\"advantages\"] = advantages\n"
    "        data.batch[\"returns\"] = returns")
P13C_NEW = (
    "        # Patch 13c: adjust_batch duplicates (pad_dup) must not sit inside the\n"
    "        # GRPO group baseline nor train a second copy of their source row --\n"
    "        # same treatment as the GiGPO branch (Patch 13b).\n"
    "        _uid = data.non_tensor_batch['uid']\n"
    "        _tid = data.non_tensor_batch['traj_uid']\n"
    "        _pad = data.non_tensor_batch.get('pad_dup')\n"
    "        if _pad is not None and _pad.any():\n"
    "            import numpy as _np13\n"
    "            _uid = _np13.array([('%s#pad%d' % (u, i)) if _pad[i] else u\n"
    "                                for i, u in enumerate(_uid)], dtype=object)\n"
    "            _tid = _np13.array([('%s#pad%d' % (t, i)) if _pad[i] else t\n"
    "                                for i, t in enumerate(_tid)], dtype=object)\n"
    "        # Call compute_grpo_outcome_advantage with parameters matching its definition\n"
    "        advantages, returns = core_algos.compute_grpo_outcome_advantage(\n"
    "            token_level_rewards=data.batch[\"token_level_rewards\"],\n"
    "            response_mask=grpo_calculation_mask,\n"
    "            index=_uid,\n"
    "            traj_index=_tid,\n"
    "            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,\n"
    "        )\n"
    "        if _pad is not None and _pad.any():\n"
    "            import torch as _t13\n"
    "            _pm = _t13.from_numpy(_pad.astype('bool')).to(advantages.device)\n"
    "            advantages = advantages.masked_fill(_pm.unsqueeze(-1), 0.0)\n"
    "            returns = returns.masked_fill(_pm.unsqueeze(-1), 0.0)\n"
    "        data.batch[\"advantages\"] = advantages\n"
    "        data.batch[\"returns\"] = returns")

# ----------------------------------------------------------------------------
# P8b (codex KL review C1): actor/kl_loss was ASSIGNED per micro-batch, so the
# logged value was the last micro-batch's KL (one sequence at micro=1); the pg
# metrics are appended and mean-reduced. Append the KL too -> logged KL = mean
# over the step's micro-batches. Metric only; the loss term is unchanged.
# ----------------------------------------------------------------------------
P8B_OLD = ('                        metrics["actor/kl_loss"] = kl_loss.detach().item()\n'
           '                        metrics["actor/kl_coef"] = self.config.kl_loss_coef')
P8B_NEW = ('                        append_to_dict(metrics, {"actor/kl_loss": kl_loss.detach().item(),  # Patch 8b: mean over micro-batches, not the last one\n'
           '                                                 "actor/kl_coef": self.config.kl_loss_coef})')

# ----------------------------------------------------------------------------
# P14a (2026-08-28; = "Patch 11a" of the 08-27 8B serving plan, RENUMBERED because
# "Patch 11" here is the anchor alignment): mixed-row multimodal gather in
# dp_actor._forward_micro_batch. The fork gathers multi_modal_inputs from ROW 0's
# keys; since Patch 6b2 text rows carry {}, any micro-batch that mixes text and
# image rows either raises KeyError (image row 0) or silently drops every image
# (text row 0) -- the reason ppo_micro_batch_size_per_gpu was forced to 1. Gather
# over the union of keys of the rows that carry them, in row order: with
# use_remove_padding the packed sequence is in row order and Qwen3-VL scatters
# image embeddings into the <|image_pad|> positions in sequence order, so text
# rows contribute no image tokens and the concatenation stays aligned.
# Prerequisite for PPO_MICRO>1 (must divide ppo_mini_batch_size, e.g. 8 | 72).
# 14b (token-budget dynamic micro-batches) and 14c (optional optimizer in ckpt)
# remain DEFERRED (08-27 consolidation C1/H1/H4).
# ----------------------------------------------------------------------------
P14A_OLD = (
    '        if "multi_modal_inputs" in micro_batch:\n'
    '            for key in micro_batch["multi_modal_inputs"][0].keys():\n'
    '                multi_modal_inputs[key] = torch.cat([inputs[key] for inputs in micro_batch["multi_modal_inputs"]], dim=0)')
P14A_NEW = (
    '        if "multi_modal_inputs" in micro_batch:\n'
    '            # Patch 14a: rows may MIX images and text (text rows carry {}, Patch 6b2);\n'
    '            # gather the union of keys over the rows that have them, in row order.\n'
    '            _mm_rows = [r for r in micro_batch["multi_modal_inputs"] if r]\n'
    '            for key in sorted({k for r in _mm_rows for k in r}):\n'
    '                multi_modal_inputs[key] = torch.cat([r[key] for r in _mm_rows if key in r], dim=0)')

# ----------------------------------------------------------------------------
# P17 (2026-08-29, ultra review F9): the val dataset hard-coded global_step=-1, so
# trajectories_val.jsonl records could not be attributed to the checkpoint that
# produced them. _validate now stamps the trainer step into the dataset first.
# ----------------------------------------------------------------------------
P17_ANCHOR = "        for test_data in self.val_dataloader:\n"
P17_INSERT = ("        # Patch 17: stamp the trainer step into the static val dataset so every\n"
              "        # validation record names the checkpoint it evaluates\n"
              "        _val_ds = getattr(self.val_dataloader, \"dataset\", None)\n"
              "        if hasattr(_val_ds, \"set_step\"):\n"
              "            _val_ds.set_step(int(self.global_steps))\n")

# ----------------------------------------------------------------------------
# P18 (2026-08-29, parent WI-4.2): the StatefulDataLoader state (data.pt) must NOT be
# restored on top of the curriculum sampler -- the sampler fast-forwards itself from the
# trainer's resume step (persisted plans), and data.pt would double-skip rows.
# ----------------------------------------------------------------------------
P18_OLD = "        dataloader_local_path = os.path.join(global_step_folder, \"data.pt\")\n"
P18_NEW = ("        dataloader_local_path = os.path.join(global_step_folder, \"data.pt\")\n"
           "        if getattr(self.config, \"curriculum\", None) is not None:   # Patch 18: curriculum sampler resumes itself\n"
           "            print(\"Patch 18: curriculum sampler installed; data.pt not restored\")\n"
           "            dataloader_local_path = os.path.join(global_step_folder, \"data.pt.ignored\")\n")
# ----------------------------------------------------------------------------
# P20 (2026-08-29, full-run rev 5): a checkpoint load restores the optimizer state INCLUDING
# its learning rate; a rollback relaunch with LR x 0.5 must re-apply the configured lr.
# ----------------------------------------------------------------------------
P20_OLD = ("        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)\n"
           "\n"
           "        if self._is_offload_param:\n"
           "            offload_fsdp_model_to_cpu(self.actor_module_fsdp)\n")
P20_NEW = ("        self.checkpoint_manager.load_checkpoint(local_path=local_path, hdfs_path=hdfs_path, del_local_after_load=del_local_after_load)\n"
           "        # Patch 20: the configured lr wins over the lr stored in the optimizer state\n"
           "        _lr = float(self.config.actor.optim.lr)\n"
           "        for _g in self.actor_optimizer.param_groups:\n"
           "            _g[\"lr\"] = _lr\n"
           "        if getattr(self, \"actor_lr_scheduler\", None) is not None and hasattr(self.actor_lr_scheduler, \"base_lrs\"):\n"
           "            self.actor_lr_scheduler.base_lrs = [_lr for _ in self.actor_lr_scheduler.base_lrs]\n"
           "        print(f\"Patch 20: optimizer lr set to {_lr} after checkpoint load\")\n"
           "\n"
           "        if self._is_offload_param:\n"
           "            offload_fsdp_model_to_cpu(self.actor_module_fsdp)\n")

# ----------------------------------------------------------------------------
# P22 (2026-09-01, paper efficiency table): time the three GiGPO-only stages
# (A^E norm, anchor grouping, A^S norm) separately -- the paper's
# "GiGPO adds X s over GRPO" table (their 0.05/0.01/0.53 s). Read by the
# Patch-10 telemetry line (guarded: absent timers write an empty dict).
P22_OLD = ('    # Compute episode relative advantages (Eq. 3 in the paper).' + NL
           + '    episode_advantages = episode_norm_reward(token_level_rewards, response_mask, index, traj_index, epsilon, remove_std)')
P22_NEW = ('    # Compute episode relative advantages (Eq. 3 in the paper).' + NL
           + '    import time as _t22; _t22a = _t22.perf_counter()  # Patch 22: stage timers' + NL
           + '    episode_advantages = episode_norm_reward(token_level_rewards, response_mask, index, traj_index, epsilon, remove_std)' + NL
           + '    _t22b = _t22.perf_counter()')
P22B_OLD = '    step_group_uids = build_step_group(anchor_obs, index, enable_similarity, similarity_thresh)'
P22B_NEW = ('    step_group_uids = build_step_group(anchor_obs, index, enable_similarity, similarity_thresh)' + NL
            + '    _t22c = _t22.perf_counter()  # Patch 22b')
P22C_OLD = '    step_advantages = step_norm_reward(step_rewards, response_mask, step_group_uids, epsilon, remove_std)'
P22C_NEW = ('    step_advantages = step_norm_reward(step_rewards, response_mask, step_group_uids, epsilon, remove_std)' + NL
            + '    _t22d = _t22.perf_counter()  # Patch 22c')

# ----------------------------------------------------------------------------
# P21 (2026-09-01, canary20 v4rew+v6 consolidation): GIGPO_STD_FLOOR — clamp the
# group std under mean_std_norm before dividing, in BOTH GiGPO estimators (A^E
# episode groups, A^S anchor groups) and the GRPO arm's core_algos path, so the
# arms stay identical. Near-degenerate groups (tiny std) otherwise mint outsized
# advantages: canary20 actor-effective SD 1.703 vs the 1.0-1.6 acceptance band;
# floor 0.125 reconstructs to ~1.599. Env knob GIGPO_STD_FLOOR (run_rl.sh),
# default 0 = byte-identical to the unpatched math.
_P21_DIV = 'scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)'

def _p21_new(tag):
    return ('scores[i] = (scores[i] - id2mean[index[i]]) / (torch.clamp(id2std[index[i]], '
            'min=float(__import__("os").environ.get("GIGPO_STD_FLOOR", "0") or 0)) + epsilon)'
            '  # ' + tag)

P21_GRPO_OLD = ('            if norm_adv_by_std_in_grpo:' + NL
                + '                ' + _P21_DIV)
P21_GRPO_NEW = ('            if norm_adv_by_std_in_grpo:' + NL
                + '                ' + _p21_new('Patch 21: std floor (GRPO)'))
P21_EP_TAIL = NL + '        episode_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask'
P21_ST_TAIL = NL + '        step_advantages = scores.unsqueeze(-1).tile([1, response_length]) * response_mask'
P21_GIGPO_EP_OLD = '            else:' + NL + '                ' + _P21_DIV + P21_EP_TAIL
P21_GIGPO_EP_NEW = '            else:' + NL + '                ' + _p21_new('Patch 21a: std floor (A^E)') + P21_EP_TAIL
P21_GIGPO_ST_OLD = '            else:' + NL + '                ' + _P21_DIV + P21_ST_TAIL
P21_GIGPO_ST_NEW = '            else:' + NL + '                ' + _p21_new('Patch 21b: std floor (A^S)') + P21_ST_TAIL

# P22d: a fork that already carries the PRE-timing P10 block (marker-only idempotence,
# codex finding 7) never receives the timing_s field -- retrofit it. `optional`: on a fresh
# fork the old P10 line does not exist and this edit is skipped (new P10 already has timing).
P22D_OLD = ('                                "as_nonzero_rows": int(sum(1 for _x in _asv if abs(_x) > 1e-9))}}')
P22D_NEW = ('                                "as_nonzero_rows": int(sum(1 for _x in _asv if abs(_x) > 1e-9))},' + NL
            + '                     "timing_s": ({"ae": round(_t22b - _t22a, 5), "grouping": round(_t22c - _t22b, 5), "as": round(_t22d - _t22c, 5)} if "_t22d" in dir() else {})}')



# ----------------------------------------------------------------------------
# P26 (2026-09-11, Amber): DX_ADV_SCALE -- a post-normalisation multiplier on the A^E of the rows
# whose trajectory ended in a FULL-credit correct diagnosis. Group z-scoring makes any price
# change a change of every other exit's relative weight (x2 on the correct dx == halving every
# penalty), so "correct diagnoses get a larger training coefficient" has to happen AFTER the
# normalisation, on the advantage itself. The env sets `dx_boost` on the terminal row only
# (envs.py: judge full score, export_gigpo.dx_credit_branch == "full", task has an answer);
# ray_trainer OR-s it over traj_uid (broadcast by ROLLOUT id, never by case uid), drops forfeit
# rows (is_action_valid False) and pad dups, and the estimators scale only rows whose A^E and
# joint advantage are both > 0 and that carry response tokens. A^S is never touched. Scale 1.0
# (the launcher default) leaves every tensor byte-identical.
# ----------------------------------------------------------------------------
# anchored on the is_action_valid lift (present before AND after P24a, which only appends), so one
# pass can apply P24a and P26a in order and a fork that already carries P24 takes P26a alone
P26A_OLD = ("            if 'is_action_valid' in infos[0]:\n"
            "                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)\n"
            "            else:\n"
            "                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)\n")
P26A_NEW = (P26A_OLD +
            "            # Patch 26: terminal-only boost eligibility (full-credit correct dx); same broadcast\n"
            "            batch.non_tensor_batch['dx_boost'] = np.array(\n"
            "                [bool(info.get('dx_boost', False)) for info in infos], dtype=bool)\n")

def _p26_mask(tag: str) -> str:
    """the mask block, tagged per branch (26b GRPO / 26c GiGPO) so that each Edit's marker is
    introduced by that Edit alone -- with one shared tag the GiGPO mask read as "already" once
    the GRPO branch carried its copy (2026-09-11 fix)"""
    return (
    "        # Patch " + tag + ": dx boost mask -- the env's terminal-row dx_boost OR-ed over the ORIGINAL\n"
    "        # traj_uid (rollout identity, never the case uid), minus forfeit rows and pad dups\n"
    "        import os as _os26\n"
    "        import numpy as _np26\n"
    "        _bs26 = float(_os26.environ.get('DX_ADV_SCALE', '1') or 1)\n"
    "        _bm26 = None\n"
    "        _dxb26 = data.non_tensor_batch.get('dx_boost')\n"
    "        if _bs26 != 1.0 and _dxb26 is not None:\n"
    "            _tj26 = _np26.asarray(data.non_tensor_batch['traj_uid'])\n"
    "            _won26 = set(_tj26[_np26.asarray(_dxb26, dtype=bool)].tolist())\n"
    "            _va26 = data.non_tensor_batch.get('is_action_valid')\n"
    "            _pd26 = data.non_tensor_batch.get('pad_dup')\n"
    "            _bm26 = _np26.array([(_t in _won26)\n"
    "                                 and (True if _va26 is None else bool(_va26[_i]))\n"
    "                                 and not (_pd26 is not None and bool(_pd26[_i]))\n"
    "                                 for _i, _t in enumerate(_tj26.tolist())], dtype=bool)\n")

# anchored on the head of the GRPO call (comment + first two kwargs): P13c rewrites that call but keeps
# these four lines verbatim. Statuses are taken against the fork BEFORE this pass writes anything, so an
# anchor that only exists AFTER an earlier edit of the same pass (P13c's `index=_uid`) counts x0 on a
# fresh box and aborts the whole pass -- the 2026-09-11 box bootstrap failure. Kwargs go in right after
# response_mask= (keyword order is free).
P26B_OLD = ("        # Call compute_grpo_outcome_advantage with parameters matching its definition\n"
            "        advantages, returns = core_algos.compute_grpo_outcome_advantage(\n"
            "            token_level_rewards=data.batch[\"token_level_rewards\"],\n"
            "            response_mask=grpo_calculation_mask,\n")
P26B_NEW = (_p26_mask("26b") + P26B_OLD +
            "            boost_mask=_bm26, boost_scale=_bs26,  # Patch 26b\n")

P26C_OLD = ("        advantages, returns = core_gigpo.compute_gigpo_outcome_advantage(\n"
            "            token_level_rewards=data.batch['token_level_rewards'], # for episode group reward computing\n")
P26C_NEW = (_p26_mask("26c") +
            "        advantages, returns = core_gigpo.compute_gigpo_outcome_advantage(\n"
            "            token_level_rewards=data.batch['token_level_rewards'], # for episode group reward computing\n")
P26D_OLD = ("            similarity_thresh=gigpo_similarity_thresh,\n"
            "            )\n")
P26D_NEW = ("            similarity_thresh=gigpo_similarity_thresh,\n"
            "            boost_mask=_bm26, boost_scale=_bs26,  # Patch 26c (kwargs)\n"
            "            )\n")

P26E_OLD = ("                                   similarity_thresh: float = 0.95,\n"
            "                                   ):\n"
            "    \"\"\"\n"
            "    Compute the advantages for GiGPO (https://arxiv.org/abs/2505.10978).\n")
P26E_NEW = ("                                   similarity_thresh: float = 0.95,\n"
            "                                   boost_mask=None,  # Patch 26: per-row bool, dx boost eligibility\n"
            "                                   boost_scale: float = 1.0,\n"
            "                                   ):\n"
            "    \"\"\"\n"
            "    Compute the advantages for GiGPO (https://arxiv.org/abs/2505.10978).\n")
P26F_OLD = ("    # Compute joint advantages (Eq. 8 in the paper).\n"
            "    scores = episode_advantages + step_advantage_w * step_advantages\n")
P26F_NEW = ("    if boost_mask is not None and float(boost_scale) != 1.0:  # Patch 26: dx boost, post-normalisation, A^E only\n"
            "        _bm26 = torch.as_tensor(np.asarray(boost_mask, dtype=bool), device=episode_advantages.device)\n"
            "        _n26 = response_mask.sum(-1)\n"
            "        _ae26 = episode_advantages.sum(-1) / _n26.clamp(min=1)\n"
            "        _jt26 = (episode_advantages + step_advantage_w * step_advantages).sum(-1) / _n26.clamp(min=1)\n"
            "        _bm26 = _bm26 & (_n26 > 0) & (_ae26 > 0) & (_jt26 > 0)\n"
            "        episode_advantages = torch.where(_bm26.unsqueeze(-1), episode_advantages * float(boost_scale), episode_advantages)\n"
            "    # Compute joint advantages (Eq. 8 in the paper).\n"
            "    scores = episode_advantages + step_advantage_w * step_advantages\n")

# same rule as P26b: anchored on the signature tail that P12b preserves, not on P12b's output line
P26G_OLD = ("):\n"
            "    \"\"\"\n"
            "    Compute advantage for GRPO, operating only on Outcome reward\n")
P26G_NEW = ("    boost_mask=None,  # Patch 26: per-row bool, dx boost eligibility\n"
            "    boost_scale: float = 1.0,\n" + P26G_OLD)
P26H_OLD = ("            else:\n"
            "                scores[i] = scores[i] - id2mean[index[i]]\n"
            "        scores = scores.unsqueeze(-1) * response_mask\n"
            "\n"
            "    return scores, scores\n")
P26H_NEW = ("            else:\n"
            "                scores[i] = scores[i] - id2mean[index[i]]\n"
            "        if boost_mask is not None and float(boost_scale) != 1.0:  # Patch 26: dx boost (GRPO arm: A = A^E)\n"
            "            _bm26 = torch.as_tensor(np.asarray(boost_mask, dtype=bool), device=scores.device)\n"
            "            _bm26 = _bm26 & (response_mask.sum(-1) > 0) & (scores > 0)\n"
            "            scores = torch.where(_bm26, scores * float(boost_scale), scores)\n"
            "        scores = scores.unsqueeze(-1) * response_mask\n"
            "\n"
            "    return scores, scores\n")

# ----------------------------------------------------------------------------
# P24 (2026-09-11, Amber): PPO clipping on the tokens of CORRECT-DIAGNOSIS trajectories.
# `actor/pg_clipfrac` mixes both clip sides and every outcome over the whole micro-batch; correct
# diagnoses were 507 of 3339 answer episodes in first32 v6b, so a global 0.2% says nothing about
# whether the tokens that carry the diagnosis reward are already at the ceiling -- which is exactly
# what decides whether raising clip_ratio_high can buy anything. The flag is set by the env on the
# terminal turn (envs.py `dx_correct`), broadcast to every row of its trajectory here, and read in
# the policy loop. The arithmetic lives in env_package/sp_consult/actor_metrics.py (unit-tested
# without a GPU: core/tests/test_actor_instrumentation.py).
# ----------------------------------------------------------------------------
P24A_OLD = ("            if 'is_action_valid' in infos[0]:\n"
            "                batch.non_tensor_batch['is_action_valid'] = np.array([info['is_action_valid'] for info in infos], dtype=bool)\n"
            "            else:\n"
            "                batch.non_tensor_batch['is_action_valid'] = np.ones(batch_size, dtype=bool)\n")
P24A_NEW = (P24A_OLD +
            "\n"
            "            # Patch 24: terminal-only flag; ray_trainer broadcasts it over the trajectory\n"
            "            batch.non_tensor_batch['dx_correct'] = np.array(\n"
            "                [bool(info.get('dx_correct', False)) for info in infos], dtype=bool)\n")

P24B_OLD = ("                            gigpo_similarity_thresh=self.config.algorithm.gigpo.similarity_thresh,\n"
            "                        )\n")
P24B_NEW = (P24B_OLD +
            "\n"
            "                        # Patch 24b: the env sets dx_correct on the terminal row only; every row of\n"
            "                        # that trajectory carries its tokens, so the flag is OR-ed over traj_uid and\n"
            "                        # handed to the actor as a tensor batch key (survives split/chunk/rearrange).\n"
            "                        _dxc = batch.non_tensor_batch.get('dx_correct')\n"
            "                        _dxt = batch.non_tensor_batch.get('traj_uid')\n"
            "                        if _dxc is not None and _dxt is not None:\n"
            "                            _dxt = np.asarray(_dxt)\n"
            "                            _won = set(_dxt[np.asarray(_dxc, dtype=bool)].tolist())\n"
            "                            batch.batch['dx_correct'] = torch.tensor(\n"
            "                                [1.0 if _u in _won else 0.0 for _u in _dxt.tolist()],\n"
            "                                dtype=torch.float32)\n")

P24C_OLD = "from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss, compute_policy_loss_gspo, kl_penalty\n"
P24C_NEW = (P24C_OLD +
            "try:                                   # Patch 24/25: sp_consult actor instrumentation\n"
            "    from agent_system.environments.env_package.sp_consult import actor_metrics as _sp_am\n"
            "except Exception as _e:                # never let instrumentation stop a run\n"
            "    print('WARN sp_consult actor_metrics unavailable:', repr(_e)[:120])\n"
            "    _sp_am = None\n")

P24D_OLD = ('        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]\n'
            "        if multi_turn:\n")
P24D_NEW = ('        select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]\n'
            '        if "dx_correct" in data.batch.keys():          # Patch 24d\n'
            '            select_keys.append("dx_correct")\n'
            "        if multi_turn:\n")

P24E_OLD = ('                    data = {\n'
            '                        "actor/pg_loss": pg_loss.detach().item(),\n')
P24E_NEW = ('                    # Patch 24e: clipping split by sign and by correct diagnosis\n'
            '                    _sp_extra = {}\n'
            '                    if _sp_am is not None:\n'
            '                        try:\n'
            '                            _sel = data["dx_correct"] if "dx_correct" in data.keys() else None\n'
            '                            _sp_extra = _sp_am.success_clip_metrics(\n'
            '                                old_log_prob=old_log_prob, log_prob=log_prob,\n'
            '                                advantages=advantages, response_mask=response_mask,\n'
            '                                clip_high=clip_ratio_high, clip_low=clip_ratio_low,\n'
            '                                row_select=_sel)\n'
            '                        except Exception as _e:\n'
            '                            print("WARN Patch 24e:", repr(_e)[:160]); _sp_extra = {}\n'
            + P24E_OLD)

P24F_OLD = ("                    }\n"
            "                    append_to_dict(metrics, data)\n"
            "\n"
            "                grad_norm = self._optimizer_step()\n"
            '                data = {"actor/grad_norm": grad_norm.detach().item()}\n'
            "                append_to_dict(metrics, data)\n")
P24F_NEW = ("                    }\n"
            "                    data.update(_sp_extra)                      # Patch 24f\n"
            "                    append_to_dict(metrics, data)\n"
            "\n"
            "                grad_norm = self._optimizer_step()\n"
            '                data = {"actor/grad_norm": grad_norm.detach().item()}\n'
            '                data.update(getattr(self, "_sp_step_metrics", None) or {})   # Patch 25\n'
            "                append_to_dict(metrics, data)\n")

# ----------------------------------------------------------------------------
# P25 (2026-09-11, Amber): record the pre-clip gradient AND what was actually applied.
# `clip_grad_norm_` returns the norm BEFORE clipping and then scales the gradients by
# min(1, grad_clip/preclip); verl logs that return value as `actor/grad_norm`, which reads like the
# applied norm and is not -- on first32 v6b it sat at 1.25-2.09 against grad_clip 1.0, i.e. every
# mini-batch was scaled to 48-80% and nothing said so. The parameter delta is measured directly on a
# fixed sample (ParamDeltaProbe), because Adam rescales per parameter and the gradient norm cannot
# stand in for the size of the step.
# ----------------------------------------------------------------------------
P25_OLD = ("        # if grad_norm is not finite, skip the update\n"
           "        if not torch.isfinite(grad_norm):\n"
           '            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")\n'
           "            self.actor_optimizer.zero_grad()\n"
           "        else:\n"
           "            self.actor_optimizer.step()\n"
           "        return grad_norm\n")
P25_NEW = ("        # Patch 25: pre-clip norm, the scale clipping applied, and the real parameter delta\n"
           "        self._sp_step_metrics = {}\n"
           "        if _sp_am is not None:\n"
           "            try:\n"
           "                self._sp_step_metrics = _sp_am.clip_metrics(grad_norm, self.config.grad_clip)\n"
           "                if getattr(self, '_sp_probe', None) is None:\n"
           "                    self._sp_probe = _sp_am.ParamDeltaProbe(self.actor_module.parameters())\n"
           "                self._sp_probe.snapshot()\n"
           "            except Exception as _e:\n"
           "                print('WARN Patch 25 snapshot:', repr(_e)[:160]); self._sp_probe = None\n"
           "\n"
           "        # if grad_norm is not finite, skip the update\n"
           "        if not torch.isfinite(grad_norm):\n"
           '            print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")\n'
           "            self.actor_optimizer.zero_grad()\n"
           "            self._sp_step_metrics['actor/step_skipped_nonfinite'] = 1.0\n"
           "        else:\n"
           "            self.actor_optimizer.step()\n"
           "            self._sp_step_metrics['actor/step_skipped_nonfinite'] = 0.0\n"
           "            if getattr(self, '_sp_probe', None) is not None:\n"
           "                try:\n"
           "                    self._sp_step_metrics.update(self._sp_probe.delta())\n"
           "                except Exception as _e:\n"
           "                    print('WARN Patch 25 delta:', repr(_e)[:160])\n"
           "        return grad_norm\n")


EDITS = [
    Edit("P18 no data.pt under the curriculum sampler", "verl/trainer/ppo/ray_trainer.py", "Patch 18", P18_OLD, P18_NEW),
    Edit("P22 stage timer A^E", "gigpo/core_gigpo.py", "Patch 22: stage timers", P22_OLD, P22_NEW),
    Edit("P22d retrofit timing into old P10", "gigpo/core_gigpo.py", "timing_s", P22D_OLD, P22D_NEW, optional=True),
    Edit("P22b stage timer grouping", "gigpo/core_gigpo.py", "Patch 22b", P22B_OLD, P22B_NEW),
    Edit("P22c stage timer A^S", "gigpo/core_gigpo.py", "Patch 22c", P22C_OLD, P22C_NEW),
    Edit("P21 GRPO std floor", "verl/trainer/ppo/core_algos.py", "Patch 21: std floor (GRPO)", P21_GRPO_OLD, P21_GRPO_NEW),
    Edit("P21a GiGPO A^E std floor", "gigpo/core_gigpo.py", "Patch 21a", P21_GIGPO_EP_OLD, P21_GIGPO_EP_NEW),
    Edit("P21b GiGPO A^S std floor", "gigpo/core_gigpo.py", "Patch 21b", P21_GIGPO_ST_OLD, P21_GIGPO_ST_NEW),
    Edit("P20 lr re-applied after load", "verl/workers/fsdp_workers.py", "Patch 20", P20_OLD, P20_NEW),
    Edit("P17 val step stamp", "verl/trainer/ppo/ray_trainer.py", "Patch 17", P17_ANCHOR, P17_INSERT + P17_ANCHOR),
    Edit("P11 anchor alignment", "agent_system/multi_turn_rollout/rollout_loop.py",
         "Patch 11", P11_ANCHOR, P11_INSERT + P11_ANCHOR),
    Edit("P14a mixed-row mm gather", "verl/workers/actor/dp_actor.py", "Patch 14a", P14A_OLD, P14A_NEW),
    Edit("P12b GRPO per-trajectory baseline", "verl/trainer/ppo/core_algos.py", "Patch 12b", P12B_GRPO_OLD, P12B_GRPO_NEW),
    Edit("P12b GiGPO per-trajectory A^E", "gigpo/core_gigpo.py", "Patch 12b", P12B_GIGPO_OLD, P12B_GIGPO_NEW),
    Edit("P13c GRPO pad-dup masking", "verl/trainer/ppo/ray_trainer.py", "Patch 13c", P13C_OLD, P13C_NEW),
    Edit("P8b kl_loss mean over micro-batches", "verl/workers/actor/dp_actor.py", "Patch 8b", P8B_OLD, P8B_NEW),
    Edit("P10 group telemetry", "gigpo/core_gigpo.py", "Patch 10", P10_ANCHOR, P10_NEW),
    Edit("P13a stamp pad_dup", "verl/trainer/ppo/ray_trainer.py", "Patch 13a", P13A_OLD, P13A_NEW),
    Edit("P13b dups out of GiGPO groups", "verl/trainer/ppo/ray_trainer.py", "Patch 13b", P13B_OLD, P13B_NEW),
    Edit("P10b ledger pad_dup (1/2)", "verl/trainer/ppo/ray_trainer.py", "Patch 10b", P10B1_OLD, P10B1_NEW),
    Edit("P10b ledger pad_dup (2/2)", "verl/trainer/ppo/ray_trainer.py", '"pad_dup": (bool(_pd[_i])', P10B2_OLD, P10B2_NEW),
    Edit("P12c GRPO unpenalised group vote", "verl/trainer/ppo/core_algos.py", "Patch 12c", P12C_GRPO_OLD, P12C_GRPO_NEW),
    Edit("P12c GiGPO unpenalised group vote", "gigpo/core_gigpo.py", "Patch 12c", P12C_GIGPO_OLD, P12C_GIGPO_NEW),
    Edit("P10c groups ledger row key", "gigpo/core_gigpo.py", "Patch 10c", P10C1_OLD, P10C1_NEW, optional=True),
    Edit("P10c advantages ledger valid (1/2)", "verl/trainer/ppo/ray_trainer.py", "Patch 10c", P10C2_OLD, P10C2_NEW, optional=True),
    Edit("P10c advantages ledger valid (2/2)", "verl/trainer/ppo/ray_trainer.py", '"valid": (bool(_va[_i])', P10C3_OLD, P10C3_NEW, optional=True),
    Edit("P24a rollout dx_correct", "agent_system/multi_turn_rollout/rollout_loop.py",
         "Patch 24", P24A_OLD, P24A_NEW),
    Edit("P24b broadcast dx_correct", "verl/trainer/ppo/ray_trainer.py", "Patch 24b", P24B_OLD, P24B_NEW),
    Edit("P24c dp_actor import", "verl/workers/actor/dp_actor.py", "Patch 24/25", P24C_OLD, P24C_NEW),
    Edit("P24d dp_actor select_keys", "verl/workers/actor/dp_actor.py", "Patch 24d", P24D_OLD, P24D_NEW),
    Edit("P24e dp_actor clip metrics", "verl/workers/actor/dp_actor.py", "Patch 24e", P24E_OLD, P24E_NEW),
    Edit("P24f/P25 metric merge", "verl/workers/actor/dp_actor.py", "Patch 24f", P24F_OLD, P24F_NEW),
    Edit("P25 optimizer step accounting", "verl/workers/actor/dp_actor.py", "Patch 25", P25_OLD, P25_NEW),
    Edit("P26a rollout dx_boost", "agent_system/multi_turn_rollout/rollout_loop.py", "Patch 26", P26A_OLD, P26A_NEW),
    Edit("P26b GRPO branch mask + kwargs", "verl/trainer/ppo/ray_trainer.py", "Patch 26b", P26B_OLD, P26B_NEW),
    Edit("P26c GiGPO branch mask", "verl/trainer/ppo/ray_trainer.py", "Patch 26c: dx boost mask", P26C_OLD, P26C_NEW),
    Edit("P26c GiGPO branch kwargs", "verl/trainer/ppo/ray_trainer.py", "Patch 26c (kwargs)", P26D_OLD, P26D_NEW),
    Edit("P26 core_gigpo signature", "gigpo/core_gigpo.py", "Patch 26: per-row bool", P26E_OLD, P26E_NEW),
    Edit("P26 core_gigpo boost", "gigpo/core_gigpo.py", "Patch 26: dx boost, post-normalisation", P26F_OLD, P26F_NEW),
    Edit("P26 core_algos signature", "verl/trainer/ppo/core_algos.py", "Patch 26: per-row bool", P26G_OLD, P26G_NEW),
    Edit("P26 core_algos boost", "verl/trainer/ppo/core_algos.py", "Patch 26: dx boost (GRPO arm", P26H_OLD, P26H_NEW),
]

# ----------------------------------------------------------------------------
# P28 (2026-09-12, Amber): a prompt over data.max_prompt_length ABORTS that episode instead of
# killing the run. Both seed2 arms died at step 20 in preprocess_single_sample
# (`sequence_length=21690 is larger than max_length=15360`, truncation=error by design: a gate
# turn carrying six ~1.8k x 2.1k composite plates of PMC6013965 is ~21.6k image tokens). The
# fix keeps truncation=error (nothing is ever silently cut) and:
#   a. preprocess_batch catches the length error for THAT env, substitutes a short placeholder
#      row so the batch keeps one row per env (envs.step maps action i -> env i by index; a bare
#      `continue` would hand every later env the previous env's action), and records (item, len);
#   b. the step loop closes the env (SpConsultEnvironmentManager.abort_one -> SpConsultSession
#      .close(): the episode thread gets _ABORT, no record is written), marks it done and
#      de-activates every row the trajectory already produced, so gather_rollout_data drops the
#      WHOLE episode (no terminal happened; keeping its rows would price it as a zero return and
#      teach the policy to avoid the imaging that produced the big prompt);
#   c. more than env.prompt_overflow_max_per_step (default 3) overflows in one turn raise -- a
#      data or prompt-growth defect must still stop the run loudly;
#   d. ray_trainer logs rollout/prompt_overflow_aborts per step (+ prompt_overflow.jsonl in the
#      run dir) and val/prompt_overflow_aborts per validation.
# Companion: tools/prompt_budget_deny.py removed the 10 rl_train cases that can exceed 12k image
# tokens in one gate, so this path is a guard, not the plan. Non-sp_consult env managers without
# abort_one still get the row de-activation (they never carry images, so they never trip it).
# ----------------------------------------------------------------------------
P28A_OLD = ("        # Process each sample in parallel\n"
            "        for item in range(batch_size):\n"
            "            # Extract per-sample observations\n"
            "            processed = self.preprocess_single_sample(\n"
            "                item=item,\n"
            "                gen_batch=gen_batch,\n"
            "                obs=obs,\n"
            "            )\n"
            "            processed_samples.append(processed)\n")
P28A_NEW = ("        # Process each sample in parallel\n"
            "        self._overflow_items = []  # Patch 28: (item, seq_len) of rows whose prompt exceeds max_prompt_length\n"
            "        for item in range(batch_size):\n"
            "            # Extract per-sample observations\n"
            "            try:\n"
            "                processed = self.preprocess_single_sample(\n"
            "                    item=item,\n"
            "                    gen_batch=gen_batch,\n"
            "                    obs=obs,\n"
            "                )\n"
            "            except (NotImplementedError, RuntimeError) as _e:\n"
            "                # Patch 28 (2026-09-12): data.truncation=error refused THIS env's observation. Never\n"
            "                # truncate; keep one row per env (envs.step maps action i -> env i by index) with a\n"
            "                # short placeholder, and let the step loop abort the episode.\n"
            "                _msg = str(_e)\n"
            "                if 'larger than' not in _msg and 'longer than' not in _msg:\n"
            "                    raise\n"
            "                _len = next((int(t) for t in _msg.replace('=', ' ').split() if t.isdigit()), 0)\n"
            "                self._overflow_items.append((int(item), int(_len)))\n"
            "                processed = self.preprocess_single_sample(\n"
            "                    item=item, gen_batch=gen_batch, obs={'text': {item: 'noop'}})\n"
            "            processed_samples.append(processed)\n")
P28B_OLD = ("            active_masks = np.logical_not(is_done)\n"
            "\n"
            "            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)\n")
P28B_NEW = ("            active_masks = np.logical_not(is_done)\n"
            "\n"
            "            batch = self.preprocess_batch(gen_batch=gen_batch, obs=obs)\n"
            "            # Patch 28 (2026-09-12): prompt overflow -> abort the episode, drop its trajectory. The\n"
            "            # placeholder row still goes through generation (one row per env keeps the env/row index\n"
            "            # alignment envs.step relies on); the env is closed BEFORE the step so it pads this and\n"
            "            # every later turn as done; every row the trajectory already produced is de-activated so\n"
            "            # gather_rollout_data drops the whole episode (no terminal happened).\n"
            "            _ovf = list(getattr(self, '_overflow_items', []))\n"
            "            _ovf_max = int(self.config.env.get('prompt_overflow_max_per_step', 3))\n"
            "            if len(_ovf) > _ovf_max:\n"
            "                raise RuntimeError(f'Patch 28: {len(_ovf)} prompt overflows in one turn (> prompt_overflow_max_per_step='\n"
            "                                   f'{_ovf_max}): {_ovf} -- a data or prompt-growth defect, not a rare big-plate case')\n"
            "            _ovf_events = self.__dict__.setdefault('overflow_events', [])\n"
            "            _ovf_uids = self.__dict__.setdefault('_aborted_traj_uids', set())\n"
            "            if _ovf and bool(self.config.algorithm.filter_groups.get('enable', False)):\n"
            "                # known limitation (codex review 2026-09-12): dynamic sampling filters groups and counts the\n"
            "                # target batch BEFORE gather_rollout_data drops the aborted episode, so it still occupies a\n"
            "                # group slot there. FILTER_GROUPS is off in every arm; if it is ever on, expect this line.\n"
            "                print(f'[Patch 28] WARN filter_groups is enabled: {len(_ovf)} aborted episode(s) still count in the DAPO group filter', flush=True)\n"
            "            for _oi, _olen in _ovf:\n"
            "                _abort = getattr(envs, 'abort_one', None)\n"
            "                _rec = _abort(_oi, 'prompt_overflow') if _abort is not None else {}\n"
            "                active_masks[_oi] = False\n"
            "                is_done[_oi] = True\n"
            "                _ovf_uids.add(str(traj_uid[_oi]))\n"
            "                for _row in total_batch_list[_oi]:\n"
            "                    _row['active_masks'] = False\n"
            "                _ev = {'turn': int(_step), 'env': int(_oi), 'seq_len': int(_olen),\n"
            "                       'max_prompt_length': int(self.config.data.max_prompt_length),\n"
            "                       'traj_uid': str(traj_uid[_oi]), 'rows_dropped': int(len(total_batch_list[_oi])) + 1,\n"
            "                       **{k: v for k, v in (_rec or {}).items() if k != 'env'}}\n"
            "                _ovf_events.append(_ev)\n"
            "                print(f'[Patch 28] prompt overflow, episode aborted and dropped: {_ev}', flush=True)\n")
P28C_OLD = ("                        gen_batch_output = self.traj_collector.multi_turn_loop(\n"
            "                                                                gen_batch=gen_batch,\n"
            "                                                                actor_rollout_wg=self.actor_rollout_wg,\n"
            "                                                                envs=self.envs,\n"
            "                                                                is_train=True,\n"
            "                                                                )\n")
P28C_NEW = (P28C_OLD +
            "                        # Patch 28: prompt-overflow aborts of this step (episodes dropped, never truncated)\n"
            "                        _ovf_ev = list(getattr(self.traj_collector, 'overflow_events', None) or [])\n"
            "                        metrics['rollout/prompt_overflow_aborts'] = float(len(_ovf_ev))\n"
            "                        if _ovf_ev:\n"
            "                            print(f'[Patch 28] step {self.global_steps}: {len(_ovf_ev)} prompt-overflow abort(s)', flush=True)\n"
            "                            try:\n"
            "                                with open(os.path.join(self.config.trainer.default_local_dir, 'prompt_overflow.jsonl'), 'a', encoding='utf-8') as _f:\n"
            "                                    for _e in _ovf_ev:\n"
            "                                        _f.write(json.dumps({'step': int(self.global_steps), 'split': 'train', **_e}, default=str) + chr(10))\n"
            "                            except Exception as _ex:  # noqa: BLE001 -- forensics must never stop a run\n"
            "                                print(f'[Patch 28] could not write prompt_overflow.jsonl: {_ex}', flush=True)\n"
            "                        self.traj_collector.overflow_events = []\n"
            "                        self.traj_collector._aborted_traj_uids = set()\n")
P28D_OLD = ("        for k, v in success_rate.items():\n"
            "            metric_dict[f'val/{k}'] = v\n"
            "\n"
            "        return metric_dict\n")
P28D_NEW = ("        for k, v in success_rate.items():\n"
            "            metric_dict[f'val/{k}'] = v\n"
            "        # Patch 28: prompt-overflow aborts during validation (those episodes are dropped from the val set)\n"
            "        _val_ovf = list(getattr(self.traj_collector, 'overflow_events', None) or [])\n"
            "        metric_dict['val/prompt_overflow_aborts'] = float(len(_val_ovf))\n"
            "        if _val_ovf:\n"
            "            print(f'[Patch 28] validation: {len(_val_ovf)} prompt-overflow abort(s): {_val_ovf}', flush=True)\n"
            "            try:\n"
            "                with open(os.path.join(self.config.trainer.default_local_dir, 'prompt_overflow.jsonl'), 'a', encoding='utf-8') as _f:\n"
            "                    for _e in _val_ovf:\n"
            "                        _f.write(json.dumps({'step': int(self.global_steps), 'split': 'val', **_e}, default=str) + chr(10))\n"
            "            except Exception as _ex:  # noqa: BLE001\n"
            "                print(f'[Patch 28] could not write prompt_overflow.jsonl: {_ex}', flush=True)\n"
            "        self.traj_collector.overflow_events = []\n"
            "        self.traj_collector._aborted_traj_uids = set()\n"
            "\n"
            "        return metric_dict\n")
# P28e (codex review 2026-09-12, P2): success_evaluator scores the aborted env as won=False and
# gather_rollout_data averages success over EVERY env before the inactive rows are dropped, so
# episode/success_rate and val/success_rate would count a dropped episode as a failure. Exclude
# the aborted trajectories (by traj_uid, so dynamic-sampling concatenation cannot shift indices).
P28E_OLD = ("        success_rate = {}\n"
            "        for key, value in success.items():\n"
            "            success_rate[key] = np.mean(value)\n")
P28E_NEW = ("        success_rate = {}\n"
            "        # Patch 28e: an aborted (prompt-overflow) episode has no outcome; keep it out of the success means\n"
            "        _ab = getattr(self, '_aborted_traj_uids', None) or set()\n"
            "        _keep = np.array([_b for _b in range(batch_size) if str(traj_uid[_b]) not in _ab], dtype=int)\n"
            "        for key, value in success.items():\n"
            "            _v = np.asarray(value)\n"
            "            success_rate[key] = (float(np.mean(_v[_keep])) if (_ab and len(_v) == batch_size and len(_keep))\n"
            "                                 else np.mean(value))\n")

EDITS += [
    Edit("GiGPO history anchor ablation", "gigpo/core_gigpo.py", "from history_anchor_ablation import apply_history_steps",
         P22C_OLD, P22C_OLD + '''
    if any(isinstance(obs, str) and obs.startswith("history-study:") for obs in anchor_obs):
        import os, sys
        if os.environ["SP_CONSULT_HOME"] not in sys.path:
            sys.path.append(os.environ["SP_CONSULT_HOME"])
        from history_anchor_ablation import apply_history_steps
        apply_history_steps(anchor_obs, index, traj_index, step_rewards, response_mask, step_advantages, epsilon, remove_std)'''),
    Edit("P28a prompt overflow -> placeholder row", "agent_system/multi_turn_rollout/rollout_loop.py", "Patch 28: (item, seq_len)", P28A_OLD, P28A_NEW),
    Edit("P28b prompt overflow -> abort episode", "agent_system/multi_turn_rollout/rollout_loop.py", "Patch 28 (2026-09-12): prompt overflow -> abort", P28B_OLD, P28B_NEW),
    Edit("P28c train metric + ledger", "verl/trainer/ppo/ray_trainer.py", "Patch 28: prompt-overflow aborts of this step", P28C_OLD, P28C_NEW),
    Edit("P28d val metric + ledger", "verl/trainer/ppo/ray_trainer.py", "Patch 28: prompt-overflow aborts during validation", P28D_OLD, P28D_NEW),
    Edit("P28e aborted episodes out of success means", "agent_system/multi_turn_rollout/rollout_loop.py", "Patch 28e: an aborted", P28E_OLD, P28E_NEW),
]

# ----------------------------------------------------------------------------
# P30 (2026-12-09): the consultation collector. An sp_consult collection is run by
# consult_rollout.py (copied beside rollout_loop.py by patch_fork.py): stage timing in
# rollout_timing.jsonl, ONE engine wake/release per collection instead of one per turn,
# a reply requested only for consultations still in progress, ROLLOUT_SCHEDULE=turns|ready.
# The old loop stays in place below the hand-over and runs under ROLLOUT_SCHEDULE=legacy.
#   P30a rollout_loop.py   import of the collector module
#   P30b rollout_loop.py   vanilla_multi_turn_loop hands an sp_consult collection over
#   P30c fsdp_workers.py   rollout_session_begin / rollout_session_end on the rollout worker
#   P30d fsdp_workers.py   generate_sequences leaves the engine alone inside a session
#   P30e fsdp_workers.py   ... and does not empty the device cache there: the stock flow empties it before
#                          the engine is woken and after it is released, never while the engine holds
#                          its weights and KV cache; session begin / end keep exactly those two points
# Test (runs the patched collector on the real environment, and the three patched worker methods on a
# recording worker): core/tests/test_consult_rollout.py
# ----------------------------------------------------------------------------
P30A_OLD = "from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto\n"
P30A_NEW = (P30A_OLD +
            "from agent_system.multi_turn_rollout import consult_rollout as _consult_rollout"
            "  # Patch 30a: the sp_consult consultation collector\n")
P30B_OLD = ("        batch_size = len(gen_batch.batch)\n"
            "\n"
            "        # Initial observations from the environment\n"
            "        obs, infos = envs.reset(")
P30B_NEW = ("        # Patch 30b: an sp_consult collection is run by the consultation collector (stage timing in\n"
            "        # rollout_timing.jsonl, one engine session per collection, a reply only for consultations in\n"
            "        # progress, ROLLOUT_SCHEDULE=turns|ready). ROLLOUT_SCHEDULE=legacy times and runs the loop below.\n"
            "        if _consult_rollout.takes(self):\n"
            "            return _consult_rollout.collect(self, gen_batch, actor_rollout_wg, envs)\n"
            "\n" + P30B_OLD)
P30C_OLD = ("    @register(dispatch_mode=Dispatch.DP_COMPUTE_PROTO)\n"
            "    def generate_sequences(self, prompts: DataProto):\n"
            "        # Support all hardwares\n")
P30C_NEW = ("    @register(dispatch_mode=Dispatch.ONE_TO_ALL)\n"
            "    def rollout_session_begin(self):\n"
            "        # Patch 30c: wake the engine and load this step's weights ONCE for a whole multi-turn\n"
            "        # collection. The weights do not change while consultations are collected; until\n"
            "        # rollout_session_end, generate_sequences finds the session open and neither wakes nor\n"
            "        # releases the engine.\n"
            "        assert self._is_rollout\n"
            "        if not getattr(self, '_rollout_session_open', False):\n"
            "            self.rollout_sharding_manager.__enter__()\n"
            "            self._rollout_session_open = True\n"
            "        return True\n"
            "\n"
            "    @register(dispatch_mode=Dispatch.ONE_TO_ALL)\n"
            "    def rollout_session_end(self):\n"
            "        if getattr(self, '_rollout_session_open', False):\n"
            "            self._rollout_session_open = False\n"
            "            self.rollout_sharding_manager.__exit__(None, None, None)\n"
            "            get_torch_device().empty_cache()\n"
            "        return True\n"
            "\n" + P30C_OLD)
P30D_OLD = ("        with self.rollout_sharding_manager:\n"
            "            log_gpu_memory_usage(\"After entering rollout sharding manager\", logger=logger)\n")
P30D_NEW = ("        # Patch 30d: inside a rollout session the engine is awake with this step's weights already\n"
            "        from contextlib import nullcontext as _nullcontext\n"
            "        _session_open = bool(getattr(self, '_rollout_session_open', False))\n"
            "        with (_nullcontext() if _session_open else self.rollout_sharding_manager):\n"
            "            log_gpu_memory_usage(\"After entering rollout sharding manager\", logger=logger)\n")
P30E_OLD = ("        # clear kv cache\n"
            "        get_torch_device().empty_cache()\n"
            "        return output\n")
P30E_NEW = ("        # clear kv cache\n"
            "        # Patch 30e: not inside a rollout session, where the engine is still awake and holds its memory;\n"
            "        # rollout_session_end empties the cache once the engine is released\n"
            "        if not _session_open:\n"
            "            get_torch_device().empty_cache()\n"
            "        return output\n")

STEP_REWARD_LINE = "            batch.non_tensor_batch['rewards'] = torch_to_numpy(rewards, is_object=True)\n"
UNAVAILABLE_STEP_REWARD = STEP_REWARD_LINE + """            # Patch 31: acquisition costs enter the GiGPO step return after accumulating the episode score.
            for idx, info in enumerate(infos):
                if isinstance(info, dict) and 'unavailable_order_penalty' in info:
                    batch.non_tensor_batch['rewards'][idx] += info['unavailable_order_penalty']
"""

EDITS += [
    Edit("P30a collector module import", "agent_system/multi_turn_rollout/rollout_loop.py", "Patch 30a", P30A_OLD, P30A_NEW),
    Edit("P30b collection hand-over", "agent_system/multi_turn_rollout/rollout_loop.py", "Patch 30b", P30B_OLD, P30B_NEW),
    Edit("P30c rollout session methods", "verl/workers/fsdp_workers.py", "Patch 30c", P30C_OLD, P30C_NEW),
    Edit("P30d generate inside a session", "verl/workers/fsdp_workers.py", "Patch 30d", P30D_OLD, P30D_NEW),
    Edit("P30e no cache emptying inside a session", "verl/workers/fsdp_workers.py", "Patch 30e", P30E_OLD, P30E_NEW),
    Edit("P31 unavailable order step reward", "agent_system/multi_turn_rollout/rollout_loop.py",
         "Patch 31: acquisition costs", STEP_REWARD_LINE, UNAVAILABLE_STEP_REWARD),
]


def p8_status(fork: Path) -> tuple[str, int]:
    txt = (fork / "verl/trainer/ppo/ray_trainer.py").read_text(encoding="utf-8")
    if P8_MARKER in txt:
        return "already", 0
    n = txt.count(P8_START)
    if n != 1:
        return "pending", n
    start = txt.find(P8_START)
    end = txt.find(P8_END, start)
    return "pending", (1 if end > start else 0)


def apply_p8(fork: Path) -> None:
    p = fork / "verl/trainer/ppo/ray_trainer.py"
    txt = p.read_text(encoding="utf-8")
    start = txt.find(P8_START)
    end = txt.find(P8_END, start) + len(P8_END)
    p.write_text(txt[:start] + P8_NEW + txt[end:], encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fork", required=True, type=Path)
    ap.add_argument("--check", action="store_true", help="report anchor counts, write nothing")
    a = ap.parse_args()
    fork = a.fork.resolve()
    if not (fork / "gigpo/core_gigpo.py").exists():
        raise SystemExit(f"not a verl-agent clone: {fork}")

    # 1. every anchor must be unique before anything is written
    plan = []
    bad = []
    for e in EDITS:
        st, n = e.status(fork)
        plan.append((e, st, n))
        print(f"  {e.name:32s} {e.rel:52s} {st}{'' if st == 'already' else f' (anchor x{n})'}")
        if st == "pending" and n != 1:
            bad.append(e.name)
    st8, n8 = p8_status(fork)
    print(f"  {'P8fix per-value serializer':32s} {'verl/trainer/ppo/ray_trainer.py':52s} {st8}{'' if st8 == 'already' else f' (anchor x{n8})'}")
    if st8 == "pending" and n8 != 1:
        bad.append("P8fix")
    if bad:
        raise SystemExit(f"  ! anchor count != 1 for {bad} -- fork rev drift? nothing written")
    if a.check:
        print("  check only: nothing written")
        return 0

    # 2. apply, in file order, re-reading each time (two edits share files)
    touched = set()
    for e, st, _ in plan:
        if st in ("already", "skip"):
            continue
        p = fork / e.rel
        txt = p.read_text(encoding="utf-8")
        assert txt.count(e.find) == 1, e.name
        p.write_text(txt.replace(e.find, e.repl, 1), encoding="utf-8")
        touched.add(p)
        print(f"  + patched: {e.name}")
    if st8 == "pending":
        apply_p8(fork)
        touched.add(fork / "verl/trainer/ppo/ray_trainer.py")
        print("  + patched: P8fix per-value serializer")

    # 3. syntax gate
    for p in sorted(touched):
        ast.parse(p.read_text(encoding="utf-8"))
        print(f"  ast ok: {p.relative_to(fork)}")
    print("== extra patches done ==" if touched else "== nothing to do (all already applied) ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
