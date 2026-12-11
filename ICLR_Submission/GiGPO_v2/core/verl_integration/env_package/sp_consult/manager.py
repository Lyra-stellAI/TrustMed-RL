"""EnvironmentManager for sp_consult (verl-agent fork side).

Bridges SpConsultMultiThreadEnv (list-of-per-env dicts) to the collector's
dict-of-lists obs contract. Lives here in the staging package and is copied to
`agent_system/environments/env_package/sp_consult/` in the fork; `make_envs`
constructs it (PATCHES.md Patch 1).

Contract the fork's TrajectoryCollector.preprocess_single_sample consumes:
    obs = {"text": [str]*n, "image": [imgs|None]*n, "anchor": [anchor|None]*n}

Key corrections folded in (consolidation):
- F1: the collector already repeated gen_batch env.rollout.n times, so the
  kwargs list this manager receives is ALREADY length n = env_num*group_n; it is
  forwarded UNCHANGED (no re-repeat).
- F11 / GRPO: `anchor` is forwarded verbatim from the env (version-agnostic — the
  manager does not care whether anchor_key is v5/v6/v7). GRPO ignores it entirely
  (compute_grpo_outcome_advantage uses only token rewards + uid); only GiGPO's
  step term reads it, so a None anchor at reset is harmless for GRPO.
- success_evaluator: inherited from EnvironmentManagerBase (env-major), which the
  raw env's own method now also matches.
"""
from __future__ import annotations

import base64
import io
from typing import Any, Dict, List, Tuple

try:                                    # fork context
    from agent_system.environments.base import EnvironmentManagerBase
except Exception:                       # pragma: no cover - importable check only
    EnvironmentManagerBase = object     # type: ignore


def _decode_parts(multi_modal) -> list:
    """OpenAI image_url parts (the env's chat format) -> raw PIL images (the
    fork's processor input). The env base64's each served crop into a data URI;
    here we decode them back so verl's image_processor can consume them."""
    if not multi_modal:
        return []
    from PIL import Image
    imgs = []
    for part in multi_modal:
        if not isinstance(part, dict):
            continue
        url = (part.get("image_url") or {}).get("url", "")
        if url.startswith("data:") and "," in url:
            try:
                raw = base64.b64decode(url.split(",", 1)[1])
                imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
            except Exception:           # noqa: BLE001 - a bad crop drops, never crashes the batch
                continue
    return imgs


class SpConsultEnvironmentManager(EnvironmentManagerBase):
    def __init__(self, envs, projection_f, config):
        super().__init__(envs, projection_f, config)

    # -- obs transpose -------------------------------------------------------
    @staticmethod
    def _pack(obs_list: List[dict], infos: List[dict] | None = None) -> Dict[str, Any]:
        """per-env [{"text","multi_modal"}] -> {"text":[...],"image":[...],"anchor":[...]}.

        Decodes the env's image_url parts to raw PIL images and prepends one
        `<image>` marker per image to that env's text (images-before-text, the
        SFT contract), so the collector's placeholder replacement aligns the N
        vision spans with the N images. `image[i]` is a LIST of PIL images (or
        None); the fork's preprocess (Patch 6) consumes the list.
        """
        texts: list[str] = []
        images: list = []
        for o in obs_list:
            txt = o.get("text", "") if isinstance(o, dict) else ""
            imgs = _decode_parts(o.get("multi_modal") if isinstance(o, dict) else None)
            if imgs:
                texts.append("<image>" * len(imgs) + txt)
                images.append(imgs)
            else:
                texts.append(txt)
                images.append(None)
        if infos is not None:
            # GiGPO hashes EVERY step anchor (to_hashable raises on None). The
            # shared "reset" fallback is semantically right for step 0: all
            # group members sit in the same opening state, so they cluster.
            anchors = [(inf.get("anchor_obs") or "reset") if isinstance(inf, dict)
                       else "reset" for inf in infos]
        else:
            anchors = ["reset"] * len(obs_list)
        has_image = any(im for im in images)
        return {"text": texts, "image": images if has_image else None, "anchor": anchors}

    def reset(self, kwargs) -> Tuple[Dict[str, Any], List[Dict]]:
        # F1: kwargs is already n = env_num*group_n (collector repeated it); forward as-is
        obs_list, infos = self.envs.reset(kwargs=kwargs)
        # forward reset infos: a real opening anchor if the env stamps one,
        # else _pack's shared "reset" sentinel (GiGPO must never see None)
        return self._pack(obs_list, infos=infos), infos

    def step(self, text_actions: List[str]):
        actions, _valids = self.projection_f(text_actions)
        next_obs, rewards, dones, infos = self.envs.step(actions)
        return self._pack(next_obs, infos=infos), rewards, dones, infos

    def abort_one(self, i: int, reason: str = "prompt_overflow") -> dict:
        """Patch 28 (2026-09-12): the collector could not build env i's prompt (over
        data.max_prompt_length, truncation=error); end that episode without an action.
        Forwards to SpConsultMultiThreadEnv.abort_one; every later step() pads env i as done."""
        fn = getattr(self.envs, "abort_one", None)
        return fn(i, reason) if fn is not None else {}
