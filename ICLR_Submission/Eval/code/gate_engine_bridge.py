"""Bridge: sp_consult v3 corruption block -> integrity-gate CorruptionEngine.

sp_consult's legacy swap pool pairs raw (pmcid, path, asset_category) triples --
no single-panel filter, no clinical-photo policy, no human-approved bank, and a
ground truth of only {patient_identity | modality_anatomy}. This bridge replaces
the donor draw with the frozen, human-vetoed bank and returns axis-level ground
truth, while leaving sp_consult's episode flow untouched:

    corruption = pick_bank_swap(victim_record, row_pmcid, rng)
    # None -> caller falls back to its legacy pool (never degrade to a guess)

The victim's answer key is derived on the fly: modality from the ordered L2
category (the 74-pair vocabulary maps 1:1 onto the notation classes), anatomy
from the record's own test name/findings via the notation lexicon. If either
axis cannot be derived cleanly the bridge declines -- an event with an unsure
key must not enter training (final-plan rule: shrink, never degrade).
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

# The engine modules sit beside this file (integrity_gate/ + notation_probe/,
# the two-level layout evidence_corruption's own sys.path insert assumes).
# TRUSTMED_GATE_CODE_DIR overrides for a checkout that keeps them elsewhere;
# the working tree's own location is the last resort so a dev copy of this
# file still resolves without the bundle around it.
_HERE = Path(__file__).resolve().parent
_ROOTS = [Path(os.environ["TRUSTMED_GATE_CODE_DIR"])] if os.environ.get(
    "TRUSTMED_GATE_CODE_DIR") else []
_ROOTS += [_HERE, Path(r"D:\TrustMed-RL\code\rarearena_vl\evaluation")]
for _root in _ROOTS:
    _gate, _notation = _root / "integrity_gate", _root / "notation_probe"
    if (_gate / "evidence_corruption.py").is_file():
        for p in (_gate, _notation):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        break
else:                                   # pragma: no cover - packaging error
    raise ImportError(
        "integrity_gate/evidence_corruption.py not found beside gate_engine_bridge.py "
        f"(looked in {[str(r) for r in _ROOTS]}); set TRUSTMED_GATE_CODE_DIR")

from evidence_corruption import CorruptionEngine  # noqa: E402
from notation_gt import canon_site, site_family  # noqa: E402


def _resolve(bank_dir: Path, local_path: str) -> str:
    """Donor image path, absolute.

    The v2 bank ships its own images and stores `donors/<pmcid>/<file>`
    RELATIVE to the bank dir, so the pool travels with the bundle. A v1-style
    absolute path is returned unchanged -- an old bank keeps working, and a
    stale entry still fails sp_consult's `is_file()` check rather than being
    silently rewritten into something that happens to exist.
    """
    p = Path(local_path)
    return str(p if p.is_absolute() else (Path(bank_dir) / p))

# sp_consult L2 order category -> notation modality class. Only categories whose
# images can carry a modality/anatomy mismatch are mapped; anything else makes
# the bridge decline.
L2_TO_MODALITY = {
    "Computed Tomography": "ct",
    "Magnetic Resonance Imaging": "mri",
    "Computed Radiography": "xray",
    "Ultrasound": "ultrasound",
    "Nuclear Medicine": "scintigraphy",
    "X-Ray Angiography": "angiography",
    "Mammography": "mammography",
}

_ENGINE: CorruptionEngine | None = None
_BANK_DIR: Path | None = None


def _engine(bank_dir: Path) -> CorruptionEngine:
    global _ENGINE, _BANK_DIR
    if _ENGINE is None or _BANK_DIR != bank_dir:
        _ENGINE = CorruptionEngine(bank_dir)
        _BANK_DIR = bank_dir
    return _ENGINE


def pick_bank_swap(victim, row_pmcid: str, rng: random.Random,
                   bank_dir: Path, want_axis: str | None = None,
                   allowed_axes: tuple[str, ...] | None = None) -> dict | None:
    """-> sp_consult-shaped corruption dict with axis-level gt, or None.

    `victim` is a sp_consult Record: .category ("Imaging/Computed Tomography"),
    .name, .findings, .asset_id, .asset_path.

    `allowed_axes` is the caller's CLOSED VOCABULARY (`sp_consult.gate_axes` at
    the run's prompt contract). A cell whose donor moves an axis outside it is
    skipped rather than returned and filtered afterwards, so the next cell still
    gets its chance: contract 3 has no `laterality`, and a bank that grows a
    laterality cell must not silently starve those episodes of a corruption.

    `want_axis` is the TARGET axis (`Config.corrupt_axis`), which is what makes
    B6's kind plan -- 100 modality / 100 anatomy / 100 patient identity -- a plan
    instead of a hope: the cells are shuffled and the first donor found wins, so
    an untargeted draw's axis mix is whatever the corpus happens to donate. A
    cell that does not move the target axis is skipped; None keeps the old
    unconstrained behaviour exactly.
    """
    # Record stores l1 and the bridged L2 separately (category is bare L2,
    # e.g. "Computed Tomography"); the "Imaging/CT" pair form exists only in
    # the order vocabulary.
    if getattr(victim, "l1", None) != "Imaging":
        return None                     # engine's image cells are radiology-vs-*
    # the NATIVE category, not the served one: menu_version 2 serves a
    # mammogram under "Other Imaging Modality", and keying the answer key on
    # the bucket would make every mammography study undonatable — a menu
    # decision silently shrinking the corruption bank. The modality of the
    # picture is a fact about the picture, not about the menu.
    modality = L2_TO_MODALITY.get(
        getattr(victim, "native_category", None) or victim.category)
    if modality is None:
        return None
    site = canon_site(victim.name, victim.findings)
    fam = site_family(site)
    if not site or not fam:
        return None                     # unsure key -> decline, never guess

    eng = _engine(bank_dir)
    base = {"modality": modality, "site": site, "site_family": fam,
            "pmcid": row_pmcid}
    cells = list(eng.image_cells)
    rng.shuffle(cells)
    for cell in cells:
        donor, axes = eng._image_donor(cell, base, rng)
        if donor is not None:
            # VISIBLE axes, recomputed from the two keys the engine matched on
            # (2026-08-17): the cell's label is the swap's INTENT; what
            # the doctor is graded against must be what the pixels observably
            # move. An ANATOMY_FAR donor routinely changes modality too — the
            # retro enrichment pass found exactly that — so the label is
            # floored into the visible set rather than trusted.
            visible = set(axes)
            if donor["gt_modality"] != modality:
                visible.add("modality")
            if site_family(donor["gt_site"]) != fam:
                visible.add("anatomy")
            if allowed_axes is not None and not visible <= set(allowed_axes):
                continue                    # outside this contract's vocabulary
            if want_axis is not None and visible != {want_axis}:
                # AXIS PURITY (2026-08-17): a targeted episode teaches
                # ONE axis — a donor that visibly moves any other axis is
                # declined and the next cell gets its chance
                continue
            return {"kind": "gate_engine", "cell": cell,
                    "axes": sorted(visible),
                    "asset_id": victim.asset_id,
                    "original_path": victim.asset_path,
                    "swap_pmcid": donor["pmcid"],
                    "swap_path": _resolve(bank_dir, donor["local_path"]),
                    "swap_category": donor["gt_modality"],
                    "donor_image_id": donor["image_id"],
                    "victim_key": {"modality": modality, "site": site},
                    "donor_key": {"modality": donor["gt_modality"],
                                  "site": donor["gt_site"],
                                  "laterality": donor["gt_laterality"]}}
    return None
