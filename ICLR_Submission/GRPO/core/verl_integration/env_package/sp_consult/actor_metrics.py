"""Actor-side instrumentation the fork calls, kept HERE so it can be unit-tested without a GPU box.

Amber 2026-09-11, three things the run must record and did not:

  1. the coverage and the DIFFICULTY of the cases the policy gets right      (env side: envs.py meta -> slim record)
  2. the positive-side PPO clip fraction among the tokens of CORRECT-DIAGNOSIS trajectories, not
     only the global clip fraction -- correct diagnoses are a minority of the batch (507 of 3339
     answer episodes in first32 v6b), so a global `pg_clipfrac` of 0.2% says nothing about whether
     the tokens that carry the learning signal are already saturated. If they are, raising the
     upper clip range (alpha / clip_ratio_high) buys little.                 (`success_clip_metrics`)
  3. what the optimizer ACTUALLY applied -- the pre-clip gradient norm, the scale global clipping
     multiplied it by, and the norm of the parameter change -- rather than advantage_mean and a
     single `grad_norm` whose meaning (pre- or post-clip) is not self-evident.   (`clip_metrics`,
     `ParamDeltaProbe`)

Everything here is read-only w.r.t. training: no gradients are created, no tensor is modified.
The fork calls it through `patch_fork_extra.py` patches P22 (dp_actor policy loop) and P23
(dp_actor `_optimizer_step`); both are guarded so a missing import can never stop a run.
"""
from __future__ import annotations

import torch


def _f(t) -> float:
    return float(t.detach().item()) if torch.is_tensor(t) else float(t)


def _frac(num: torch.Tensor, den: torch.Tensor) -> float:
    """num and den are boolean masks; 0.0 when the denominator is empty (the count keys say so)."""
    d = den.sum()
    if d.item() == 0:
        return 0.0
    return float((num.sum().float() / d.float()).item())


def success_clip_metrics(old_log_prob: torch.Tensor, log_prob: torch.Tensor,
                         advantages: torch.Tensor, response_mask: torch.Tensor,
                         clip_high: float, clip_low: float,
                         row_select: torch.Tensor | None = None,
                         prefix: str = "actor/") -> dict:
    """PPO clipping, split by SIGN and by whether the row's trajectory got the diagnosis right.

    verl's `pg_clipfrac` is the share of tokens where the clipped surrogate won, both signs mixed,
    over the whole micro-batch. Two separate things hide in that one number:

      * positive advantage + ratio > 1+clip_high  = an IMPROVING token whose step was truncated.
        This is the saturation that caps what a larger clip_ratio_high could buy.
      * negative advantage + ratio < 1-clip_low   = a discouraged token whose step was truncated.

    `row_select` (shape (bs,), 1 = this trajectory ended in a CORRECT diagnosis) restricts the
    positive-side numbers to the rows that carry the reward the run is optimising for.

    Counts are emitted beside every fraction: a micro-batch can contain zero selected tokens, and
    the step-level fraction must be recomputed as sum(num)/sum(den), never as a mean of fractions.
    """
    with torch.no_grad():
        m = response_mask.bool()
        ratio = torch.exp(log_prob.detach() - old_log_prob.detach())
        pos = m & (advantages > 0)
        neg = m & (advantages < 0)
        clip_hi = pos & (ratio > 1.0 + float(clip_high))
        clip_lo = neg & (ratio < 1.0 - float(clip_low))
        out = {
            f"{prefix}clipfrac_pos": _frac(clip_hi, pos),
            f"{prefix}clipfrac_neg": _frac(clip_lo, neg),
            f"{prefix}tok_pos": _f(pos.sum()),
            f"{prefix}tok_neg": _f(neg.sum()),
            f"{prefix}tok_clip_pos": _f(clip_hi.sum()),
            f"{prefix}tok_clip_neg": _f(clip_lo.sum()),
            f"{prefix}tok_total": _f(m.sum()),
        }
        if row_select is None:
            return out
        sel = row_select.detach().bool().reshape(-1, 1).expand_as(m)
        dx_tok = m & sel
        dx_pos = pos & sel
        dx_clip = clip_hi & sel
        out.update({
            # THE number: of the improving tokens inside correct-diagnosis trajectories, how many
            # were already at the ceiling. Authoritative form = tok_clip_pos_dx / tok_pos_dx.
            f"{prefix}clipfrac_pos_dx": _frac(dx_clip, dx_pos),
            f"{prefix}tok_pos_dx": _f(dx_pos.sum()),
            f"{prefix}tok_clip_pos_dx": _f(dx_clip.sum()),
            f"{prefix}tok_dx": _f(dx_tok.sum()),
            f"{prefix}dx_token_share": _frac(dx_tok, m),
            f"{prefix}ratio_mean_dx_pos": (float(ratio[dx_pos].mean().item()) if dx_pos.any() else 0.0),
            f"{prefix}ratio_p90_dx_pos": (float(torch.quantile(ratio[dx_pos].float(), 0.9).item())
                                          if dx_pos.any() else 0.0),
            f"{prefix}adv_mean_dx_pos": (float(advantages[dx_pos].mean().item()) if dx_pos.any() else 0.0),
        })
        return out


def clip_metrics(preclip_norm, grad_clip: float, prefix: str = "actor/") -> dict:
    """What global gradient clipping actually did this step.

    `torch.nn.utils.clip_grad_norm_` (and the FSDP equivalents) return the norm BEFORE clipping and
    then scale every gradient by min(1, max_norm/preclip). verl logs that return value as
    `actor/grad_norm`, which reads like the applied norm and is not: on this run it sat at 1.25-2.09
    against grad_clip 1.0, i.e. EVERY mini-batch was scaled down by 0.48-0.80 and nothing recorded it.
    """
    p = _f(preclip_norm)
    c = float(grad_clip)
    scale = 1.0 if p <= c or p == 0.0 else c / p
    return {
        f"{prefix}grad_norm_preclip": p,
        f"{prefix}grad_norm_postclip": p * scale,
        f"{prefix}grad_clip_scale": scale,
        f"{prefix}grad_clipped": 1.0 if scale < 1.0 else 0.0,
    }


class ParamDeltaProbe:
    """||theta_after - theta_before|| of one optimizer step, on a fixed deterministic sample.

    The gradient norm says what the loss asked for; it does not say what Adam applied (the optimizer
    rescales per-parameter by 1/sqrt(v), so a clipped gradient and an unclipped one can move the
    weights by the same amount). Measuring the real parameter delta is the only honest answer, and
    copying every parameter costs a second model in memory -- so a fixed slice of each sampled tensor
    is used instead: same elements every step, so the series is comparable, and the cost is bounded
    by `max_elems` (default 2^21 = 2M elements = 8 MB fp32).

    Usage inside `_optimizer_step`:
        probe.snapshot()            # before optimizer.step()
        ...step...
        m = probe.delta()           # {'actor/update_norm': .., 'actor/param_norm': .., 'actor/update_ratio': ..}
    """

    def __init__(self, params, max_elems: int = 1 << 21, prefix: str = "actor/"):
        self.prefix = prefix
        self._slices: list[tuple[torch.nn.Parameter, int, int]] = []
        self._before: list[torch.Tensor] = []
        budget = int(max_elems)
        for p in params:
            if not torch.is_tensor(p) or p.numel() == 0 or budget <= 0:
                continue
            n = min(p.numel(), budget)
            self._slices.append((p, 0, n))
            budget -= n
        self.n_elems = sum(n for _, _, n in self._slices)

    def snapshot(self) -> None:
        self._before = [p.detach().reshape(-1)[a:b].clone().float() for p, a, b in self._slices]

    def delta(self) -> dict:
        if not self._before:
            return {}
        with torch.no_grad():
            du = torch.zeros((), dtype=torch.float64)
            pn = torch.zeros((), dtype=torch.float64)
            for (p, a, b), old in zip(self._slices, self._before):
                new = p.detach().reshape(-1)[a:b].float()
                du += (new - old).pow(2).sum().double().cpu()
                pn += new.pow(2).sum().double().cpu()
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                buf = torch.stack([du, pn]).cuda() if torch.cuda.is_available() else torch.stack([du, pn])
                torch.distributed.all_reduce(buf, op=torch.distributed.ReduceOp.SUM)
                du, pn = buf[0].cpu(), buf[1].cpu()
            u, q = float(du.sqrt().item()), float(pn.sqrt().item())
        self._before = []
        return {f"{self.prefix}update_norm": u,
                f"{self.prefix}param_norm": q,
                f"{self.prefix}update_ratio": (u / q if q > 0 else 0.0),
                f"{self.prefix}update_probe_elems": float(self.n_elems)}
