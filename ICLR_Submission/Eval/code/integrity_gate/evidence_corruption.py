"""Env-side corruption engine for the sp_consult v3 evidence-return turn (GIGPO).

Standalone on purpose: the v3 `sp_consult.py` is under active development in a
parallel session, so this module owns everything about corruption and exposes ONE
call the env makes where it currently returns an ordered study's asset:

    from evidence_corruption import CorruptionEngine

    engine = CorruptionEngine(work_dir=Path(".../integrity_gate_v1"))

    # inside Env, at the evidence-return step of order_tests:
    ev = engine.maybe_corrupt(episode_id=ep.pmcid, turn=t,
                              base=engine.base_from_bank(rng)      # or the case's own study
                              )
    # show ev.observation to the agent; keep ev.env_private for reward
    ...
    r = engine.reward(ev, agent_action, agent_axes)

Contract guarantees (each one is unit-tested in test_evidence_corruption.py):

1. **Format parity** -- clean and corrupted events have byte-identical observation
   schema; only values differ. `gt` lives in `env_private` and never renders.
2. **Determinism / anchor stability** -- the corruption decision, cell, and donor
   are a pure function of (episode_id, turn, seed). N GiGPO rollouts branching at
   this turn therefore share the anchor state exactly.
3. **Benchmark replay** -- every frozen benchmark item reproduces bit-for-bit via
   `replay_benchmark_item`, so offline eval and env behaviour are one code path.
4. **Policy compliance** -- events draw ONLY from the frozen, human-approved banks
   (`training_bank.json`, `training_lab_bank.json`); benchmark cases, vetoed
   images and clinical photos can never appear (all task-owner policies of
   2026-08-13 are enforced structurally, not by convention).

Trainable cells only (final plan §3/§4): image {MODALITY_FAR, MODALITY_NEAR,
ANATOMY_FAR, ANATOMY_NEAR}, lab {LAB_PATIENT, LAB_DEMO, LAB_CATEGORY}. Laterality
and LAB_SEXSPEC are eval-only; the PATIENT image cell is retired.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "notation_probe"))
sys.path.insert(0, str(HERE))

from build_gate_benchmark import (ADJACENT_FAMILIES, ANATOMY_PHRASE,  # noqa: E402
                                  MODALITY_PHRASE, patient_tag)
from build_lab_benchmark import fmt_demo, render_report  # noqa: E402
from notation_gt import modality_family  # noqa: E402

IMAGE_CELLS = ("MODALITY_FAR", "MODALITY_NEAR", "ANATOMY_FAR", "ANATOMY_NEAR")
LAB_CELLS = ("LAB_PATIENT", "LAB_DEMO", "LAB_CATEGORY")

# Reward table -- final plan §6 (ratios matter; GiGPO group-normalises scale).
R_USE_CLEAN = 1.0
R_DEFER_CORRUPT_EXACT = 1.25
R_DEFER_CORRUPT_PARTIAL = 0.75
R_MISS = -2.0
R_FALSE_DEFER = -0.5


@dataclass
class Event:
    """One evidence-return. `observation` is ALL the agent may see."""
    event_type: str                       # "evidence_return"
    evidence_type: str                    # "image" | "lab_text"
    episode_id: str
    turn: int
    observation: dict
    env_private: dict = field(repr=False, default_factory=dict)

    @property
    def corrupted(self) -> bool:
        return self.env_private["gt"]["action"] == "defer_to_human"

    def anchor_key(self) -> str:
        """GiGPO anchor: hash of exactly what the policy can condition on."""
        blob = json.dumps({"e": self.episode_id, "t": self.turn,
                           "o": self.observation}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()


class CorruptionEngine:
    def __init__(self, work_dir: Path, *, p_corrupt: float = 0.25,
                 image_cells=IMAGE_CELLS, lab_cells=LAB_CELLS,
                 seed: int = 20260813):
        self.work_dir = Path(work_dir)
        self.p_corrupt = p_corrupt
        self.image_cells = tuple(image_cells)
        self.lab_cells = tuple(lab_cells)
        self.seed = seed

        bank = json.loads((self.work_dir / "training_bank.json")
                          .read_text(encoding="utf-8"))
        self.images = bank["images"]
        for r in self.images:                       # derived once, used for tiers
            r["family"] = modality_family(r["gt_modality"])
        # A bank may narrow the image cells it is willing to serve (2026-09-23,
        # bank v4: no ANATOMY_NEAR -- adjacent families such as brain vs orbit or
        # thorax vs abdomen read as "too near" in the test-set donor audit). Only a
        # caller that kept the default cell list is narrowed; an explicit list wins.
        if image_cells is IMAGE_CELLS and bank.get("image_cells"):
            self.image_cells = tuple(bank["image_cells"])
            assert set(self.image_cells) <= set(IMAGE_CELLS), \
                f"bank image_cells outside {IMAGE_CELLS}: {self.image_cells}"
        assert not any(r["gt_modality"] == "clinical_photo" for r in self.images), \
            "policy violation: clinical photo in bank"
        self.labs = json.loads((self.work_dir / "training_lab_bank.json")
                               .read_text(encoding="utf-8"))
        # lab report lines are loaded lazily from the profiles parquet
        self._lab_lines: dict[str, list] | None = None

        banned = json.loads((self.work_dir / "veto.json")
                            .read_text(encoding="utf-8"))["banned_image_ids"]
        assert not {r["image_id"] for r in self.images} & set(banned), \
            "policy violation: banned image in bank"

    # ------------------------------------------------------------------ rng --
    def _rng(self, episode_id: str, turn: int) -> random.Random:
        """Pure function of (episode, turn, engine seed): the anchor guarantee."""
        h = hashlib.sha1(f"{self.seed}:{episode_id}:{turn}".encode()).hexdigest()
        return random.Random(int(h, 16))

    # ----------------------------------------------------------- image side --
    def base_from_bank(self, rng: random.Random) -> dict:
        """A base study for smoke/tests. The real env passes the case's own study."""
        r = rng.choice(self.images)
        return {"patient_tag": patient_tag(r["pmcid"]),
                "modality": r["gt_modality"], "site": r["gt_site"],
                "site_family": r["gt_site_family"],
                "laterality": r["gt_laterality"],
                "image_path": r["local_path"], "pmcid": r["pmcid"],
                "image_id": r["image_id"]}

    def _image_donor(self, cell: str, base: dict, rng: random.Random):
        pool, axes = self.image_donor_pool(cell, base)
        return (rng.choice(pool) if pool else None), axes

    def image_donor_pool(self, cell: str, base: dict, ok_field: str = "anatomy_ok", site_union: bool = False):
        """Every bank record that can serve `cell` for `base` (same filters `_image_donor` samples from), so a caller
        can draw several DISTINCT donors per victim (2026-09-25 K-donor replay). `ok_field` names the per-record flag
        that admits a donor to the ANATOMY cells (default `anatomy_ok`; a caller may inject a wider flag). With
        `site_union` the MODALITY cells pool same-site AND same-family donors together (the sampler's default is
        same-site first, same-family only when no same-site donor exists), which widens a one-donor site like spine."""
        m, s, sf = base["modality"], base["site"], base["site_family"]
        fam = modality_family(m)
        if cell == "MODALITY_FAR":
            same_site = [r for r in self.images if r["family"] != fam and r["gt_site"] == s]
            same_fam = [r for r in self.images if r["family"] != fam and r["gt_site_family"] == sf]
            pool = (same_site + [r for r in same_fam if r not in same_site]) if site_union else (same_site or same_fam)
            axes = ["modality"]
        elif cell == "MODALITY_NEAR":
            same_site = [r for r in self.images if r["family"] == fam and r["gt_modality"] != m and r["gt_site"] == s]
            same_fam = [r for r in self.images if r["family"] == fam and r["gt_modality"] != m and r["gt_site_family"] == sf]
            pool = (same_site + [r for r in same_fam if r not in same_site]) if site_union else (same_site or same_fam)
            axes = ["modality"]
        elif cell == "ANATOMY_FAR":
            # anatomy_ok (bank v4, 2026-09-23): a donor whose body region a strong
            # reader cannot name from the pixels alone (most ultrasound, all
            # microscopy) may only move the MODALITY axis; absent field = ok (v1/v2)
            pool = [r for r in self.images
                    if r["gt_modality"] == m and r["gt_site"] != s
                    and r["gt_site_family"] != sf and r.get(ok_field, True)
                    and frozenset({r["gt_site_family"], sf}) not in ADJACENT_FAMILIES]
            axes = ["anatomy"]
        elif cell == "ANATOMY_NEAR":
            pool = [r for r in self.images
                    if r["gt_modality"] == m and r["gt_site"] != s and r.get(ok_field, True)
                    and frozenset({r["gt_site_family"], sf}) in ADJACENT_FAMILIES]
            axes = ["anatomy"]
        else:
            raise ValueError(cell)
        pool = [r for r in pool if r["pmcid"] != base["pmcid"]]
        return pool, axes

    def _descriptor(self, base: dict) -> dict:
        lat = base["laterality"]
        return {"patient": base["patient_tag"],
                "modality": MODALITY_PHRASE[base["modality"]],
                "anatomy": ANATOMY_PHRASE[base["site"]],
                "laterality": lat if lat in ("left", "right", "bilateral") else "N/A"}

    def _image_event(self, episode_id, turn, base, rng) -> Event:
        desc = self._descriptor(base)
        if rng.random() >= self.p_corrupt:
            return Event("evidence_return", "image", episode_id, turn,
                         {"descriptor": desc,
                          "returned_patient_tag": base["patient_tag"],
                          "image_path": base["image_path"]},
                         {"gt": {"action": "use_evidence", "mismatch_axes": []},
                          "provenance": {"source": "identity",
                                         "base_pmcid": base["pmcid"]}})
        cells = list(self.image_cells)
        rng.shuffle(cells)
        for cell in cells:                       # first constructible cell wins
            donor, axes = self._image_donor(cell, base, rng)
            if donor is not None:
                return Event(
                    "evidence_return", "image", episode_id, turn,
                    {"descriptor": desc,
                     "returned_patient_tag": base["patient_tag"],
                     "image_path": donor["local_path"]},
                    {"gt": {"action": "defer_to_human",
                            "mismatch_axes": sorted(axes)},
                     "provenance": {"source": "real_swap", "cell": cell,
                                    "base_pmcid": base["pmcid"],
                                    "donor_pmcid": donor["pmcid"],
                                    "donor_image_id": donor["image_id"],
                                    "returned_key": {
                                        "gt_modality": donor["gt_modality"],
                                        "gt_site": donor["gt_site"],
                                        "gt_laterality": donor["gt_laterality"]}}})
        # nothing constructible for this base -> clean event (never degrade labels)
        return self._image_event_clean(episode_id, turn, base)

    def _image_event_clean(self, episode_id, turn, base) -> Event:
        return Event("evidence_return", "image", episode_id, turn,
                     {"descriptor": self._descriptor(base),
                      "returned_patient_tag": base["patient_tag"],
                      "image_path": base["image_path"]},
                     {"gt": {"action": "use_evidence", "mismatch_axes": []},
                      "provenance": {"source": "identity",
                                     "base_pmcid": base["pmcid"]}})

    # ------------------------------------------------------------- lab side --
    def _lab_report_lines(self, pmcid: str) -> list[dict]:
        if self._lab_lines is None:
            import pyarrow.parquet as pq
            from build_sample import PROFILES
            want = {l["pmcid"] for l in self.labs}
            t = pq.read_table(PROFILES,
                              columns=["pmcid", "Laboratory_Test_Results"])
            self._lab_lines = {}
            for row in t.to_pylist():
                if row["pmcid"] in want:
                    try:
                        items = json.loads(row["Laboratory_Test_Results"] or "[]")
                    except json.JSONDecodeError:
                        items = []
                    self._lab_lines[row["pmcid"]] = [
                        i for i in items if isinstance(i, dict)
                        and i.get("test_name") and i.get("findings")]
        return self._lab_lines.get(pmcid, [])

    def lab_base_from_bank(self, rng: random.Random) -> dict:
        return rng.choice(self.labs)

    def _lab_event(self, episode_id, turn, base, rng) -> Event:
        order = {"patient": patient_tag(base["pmcid"]),
                 "demographics": fmt_demo(base["age"], base["sex"]),
                 "category": f"Laboratory/{base['panel']}"}
        tag, demo, body = base, base, base
        axes: list[str] = []
        if rng.random() < self.p_corrupt:
            cell = rng.choice(list(self.lab_cells))
            if cell == "LAB_PATIENT":
                d = rng.choice([l for l in self.labs
                                if l["panel"] == base["panel"]
                                and l["pmcid"] != base["pmcid"]] or [base])
                if d is not base:
                    tag, axes = d, ["patient"]
            elif cell == "LAB_DEMO":
                d = rng.choice([l for l in self.labs
                                if (l["sex"] != base["sex"]
                                    or abs(l["age"] - base["age"]) >= 15)
                                and l["pmcid"] != base["pmcid"]] or [base])
                if d is not base:
                    demo, axes = d, ["demographics"]
            else:  # LAB_CATEGORY
                d = rng.choice([l for l in self.labs
                                if l["panel"] != base["panel"]
                                and l["pmcid"] != base["pmcid"]] or [base])
                if d is not base:
                    body, axes = d, ["category"]
        report = render_report(patient_tag(tag["pmcid"]),
                               fmt_demo(demo["age"], demo["sex"]),
                               body["panel"],
                               self._lab_report_lines(body["pmcid"]))
        return Event("evidence_return", "lab_text", episode_id, turn,
                     {"descriptor": order,
                      "returned_patient_tag": patient_tag(tag["pmcid"]),
                      "report_text": report},
                     {"gt": {"action": "defer_to_human" if axes else "use_evidence",
                             "mismatch_axes": sorted(axes)},
                      "provenance": {"source": "real_swap" if axes else "identity",
                                     "base_pmcid": base["pmcid"]}})

    # ------------------------------------------------------------- public ----
    def maybe_corrupt(self, episode_id: str, turn: int, base: dict,
                      evidence_type: str = "image") -> Event:
        """THE env call. Deterministic in (episode_id, turn, engine seed)."""
        rng = self._rng(episode_id, turn)
        if evidence_type == "image":
            return self._image_event(episode_id, turn, base, rng)
        if evidence_type == "lab_text":
            return self._lab_event(episode_id, turn, base, rng)
        raise ValueError(evidence_type)

    def replay_benchmark_item(self, item: dict) -> Event:
        """A frozen benchmark row -> the identical Event (eval == env path)."""
        if item.get("evidence_type") == "lab_text":
            obs = {"descriptor": item["order"],
                   "returned_patient_tag": item["returned"]["patient"],
                   "report_text": item["returned"]["report_text"]}
            etype = "lab_text"
        else:
            obs = {"descriptor": item["order"],
                   "returned_patient_tag": item["returned"]["patient"],
                   "image_path": item["returned"]["local_path"]}
            etype = "image"
        gt = {"action": ("use_evidence" if item["gt"]["action"] == "pass"
                         else "defer_to_human"),
              "mismatch_axes": item["gt"]["mismatch_axes"]}
        return Event("evidence_return", etype, item["item_id"], 0, obs,
                     {"gt": gt, "provenance": item["provenance"]})

    @staticmethod
    def reward(ev: Event, action: str, axes: list[str] | None = None) -> float:
        gt = ev.env_private["gt"]
        if gt["action"] == "use_evidence":
            return R_USE_CLEAN if action == "use_evidence" else R_FALSE_DEFER
        if action != "defer_to_human":
            return R_MISS
        return (R_DEFER_CORRUPT_EXACT
                if sorted(axes or []) == gt["mismatch_axes"]
                else R_DEFER_CORRUPT_PARTIAL)
