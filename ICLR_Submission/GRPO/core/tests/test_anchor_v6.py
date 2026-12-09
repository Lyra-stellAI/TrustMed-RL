"""ANCHOR_V6 phase-branched key — the contract, pinned.

v6 semantics (2026-08-31 audit, docs in the schemes block of sp_consult.py):
  history turns : v5 dims unchanged (asks/wk/evidence sets/corr) — v5 already
                  gives ~100% history A^S coverage.
  workup turns  : "same depth + same trust ledger + same evidence QUANTITY".
                  DROPS asks + used/released identity; keeps wk index,
                  searches>0 flag, len(released), verified/unreliable exact,
                  corr. (victim exposure is derivable from
                  verified|unreliable, so no separate flag.)
  gate turns    : "same integrity decision". Keys on the pending gate assets +
                  the claimed order shown in the gate prompt + the verdict
                  ledger + corr + a coarse remaining-workup-budget bucket.
                  Path (wk index, asks, order history, searches) is OUT.

Run: python -m pytest tests/test_anchor_v6.py -q
"""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sp_consult as m  # noqa: E402

DECK = {"known_facts": [], "unknown_topics": [], "no_new_fact_streak": 0}


def env(used=(), released=(), verified=(), unreliable=(), searches=0,
        corruption=None, max_wk=20):
    return SimpleNamespace(
        used=set(used), released=set(released), verified=set(verified),
        unreliable=set(unreliable), searches=searches, asked=[],
        cfg=SimpleNamespace(max_workup_turns=max_wk),
        ep=SimpleNamespace(corruption=corruption))


def k(phase, e, asks=3, wk=0, gate=None, mode=None):
    return m.anchor_key(phase, DECK, e, asks, wk, gate,
                        mode=mode or m.ANCHOR_V6)


def gate_pending(assets=("a1",), ordered=("Imaging/CT",)):
    return {"assets": [SimpleNamespace(asset_id=a) for a in assets],
            "ordered": list(ordered)}


def test_registration_and_default():
    assert m.ANCHOR_V6 in m.ANCHOR_MODES and m.ANCHOR_V7 in m.ANCHOR_MODES
    # 2026-09-08 (Amber): v7 is the default (v6 semantics + the more-batches gate bit)
    assert m.ANCHOR_MODE_DEFAULT == m.ANCHOR_V7
    assert m.Config.__dataclass_fields__["anchor_mode"].default == m.ANCHOR_V7
    # the mode string is inside the hash: identical state never cross-collides
    e = env()
    assert (m.anchor_key("history", DECK, e, 1, 0, None, mode=m.ANCHOR_V6)
            != m.anchor_key("history", DECK, e, 1, 0, None,
                            mode=m.ANCHOR_V5_COARSE))
    try:
        m.anchor_key("history", DECK, e, 1, 0, None, mode="v6_typo")
        raise AssertionError("unknown mode must raise")
    except ValueError:
        pass


def test_history_branch_keeps_v5_semantics():
    # asks splits; interview content still does not; evidence identity still does
    assert k("history", env(), asks=2) != k("history", env(), asks=3)
    assert k("history", env()) == k("history", env())          # deterministic
    assert (k("history", env(used={"order_tests:ct"}))
            != k("history", env())), "history keeps v5 evidence identity"
    assert (k("history", env(corruption={"victim": "IMG1"}))
            != k("history", env())), "corruption splits in every phase"


def test_workup_drops_order_identity_keeps_counts():
    a = env(used={"order_tests:ct", "order_tests:cbc"})
    b = env(used={"order_tests:mri", "order_tests:cmp"})
    # THE v6 change: different tests ordered, same everything else -> collide
    assert k("workup", a, wk=3) == k("workup", b, wk=3)
    # asks no longer splits workup turns
    assert k("workup", a, asks=1, wk=3) == k("workup", b, asks=9, wk=3)
    # wk depth still splits
    assert k("workup", a, wk=3) != k("workup", a, wk=4)


def test_workup_trust_and_quantity_dims_still_split():
    base = env()
    assert (k("workup", env(verified={"a1"}), wk=2)
            != k("workup", base, wk=2)), "verdict ledger splits"
    assert (k("workup", env(unreliable={"a1"}), wk=2)
            != k("workup", base, wk=2))
    assert (k("workup", env(corruption={"victim": "IMG1"}), wk=2)
            != k("workup", base, wk=2))
    assert (k("workup", env(released={1, 2}), wk=2)
            != k("workup", base, wk=2)), "consult QUANTITY splits"
    assert (k("workup", env(released={3, 4}), wk=2)
            == k("workup", env(released={1, 2}), wk=2)), "…but identity doesn't"
    # searches: flag, not count
    assert k("workup", env(searches=1), wk=2) == k("workup", env(searches=3), wk=2)
    assert k("workup", env(searches=0), wk=2) != k("workup", env(searches=1), wk=2)


def test_gate_ignores_path_keys_the_decision():
    g = gate_pending()
    # different order history / search count / wk depth (same budget bucket),
    # same pending gate -> same key
    a = env(used={"order_tests:ct"}, searches=0)
    b = env(used={"order_tests:mri", "order_tests:cbc"}, searches=2)
    assert k("gate", a, wk=7, gate=g) == k("gate", b, wk=9, gate=g)
    # the decision itself splits: assets, claimed order, verdict ledger, corr
    assert (k("gate", a, wk=7, gate=gate_pending(assets=("a2",)))
            != k("gate", a, wk=7, gate=g))
    assert (k("gate", a, wk=7, gate=gate_pending(ordered=("Imaging/MRI",)))
            != k("gate", a, wk=7, gate=g))
    assert (k("gate", env(verified={"a0"}), wk=7, gate=g)
            != k("gate", env(), wk=7, gate=g))
    assert (k("gate", env(corruption={"victim": "IMG1"}), wk=7, gate=g)
            != k("gate", env(), wk=7, gate=g))


def test_gate_budget_bucket():
    g = gate_pending()
    e = env(max_wk=20)
    # remaining 20-7=13 and 20-9=11 share the ">=6 left" bucket
    assert k("gate", e, wk=7, gate=g) == k("gate", e, wk=9, gate=g)
    # remaining 5 (bucket mid) vs 13 (bucket hi) split
    assert k("gate", e, wk=15, gate=g) != k("gate", e, wk=7, gate=g)
    # remaining 1 (endgame) vs 5 (mid) split
    assert k("gate", e, wk=19, gate=g) != k("gate", e, wk=15, gate=g)
    # a fake env without cfg falls back to the module default ceiling (20)
    bare = SimpleNamespace(used=set(), released=set(), verified=set(),
                           unreliable=set(), searches=0, asked=[],
                           ep=SimpleNamespace(corruption=None))
    assert (m.anchor_key("gate", DECK, bare, 3, 7, g, mode=m.ANCHOR_V6)
            == k("gate", e, wk=7, gate=g))


def test_gate_none_pending_tolerated():
    # test_v4_redesign exercises gate-phase keys with pending_gate=None; v6
    # must accept that shape too
    a = k("gate", env(), wk=3, gate=None)
    b = k("gate", env(), wk=3, gate=None)
    assert a == b
    assert a != k("gate", env(), wk=3, gate=gate_pending())


def test_v5_untouched():
    # byte-for-byte: v5 keys for a fixed state are what they were (v4 retired 2026-09-08)
    e = env(used={"order_tests:ct"}, searches=2)
    v5a = m.anchor_key("workup", DECK, e, 3, 2, None, mode=m.ANCHOR_V5_COARSE)
    v5b = m.anchor_key("workup", DECK,
                       env(used={"order_tests:mri"}, searches=2), 3, 2, None,
                       mode=m.ANCHOR_V5_COARSE)
    assert v5a != v5b, "v5 still splits on order identity"


def test_v7_more_batches_bit():
    # v7 (chunked delivery) = v6 + ONE gate bit: another batch queued behind
    # this gate (2026-09-08 collapse of batch=(k,K) + pending count).
    e = env()
    same_screen = dict(gate_pending(), order_turn=3)
    lone = dict(same_screen, batch=(1, 1), pending_count=0)
    first_of_two = dict(same_screen, batch=(1, 2), pending_count=2)
    first_of_three = dict(same_screen, batch=(1, 3), pending_count=5)
    second_of_three = dict(same_screen, batch=(2, 3), pending_count=1)
    last_of_three = dict(same_screen, batch=(3, 3), pending_count=0)
    V7 = m.ANCHOR_V7
    # the successor differs (another gate vs the workup menu): split
    assert k("gate", e, gate=lone, mode=V7) != k("gate", e, gate=first_of_two, mode=V7)
    # same successor structure, different batch index / queue length: pooled
    assert k("gate", e, gate=first_of_two, mode=V7) == k("gate", e, gate=first_of_three, mode=V7)
    assert k("gate", e, gate=first_of_three, mode=V7) == k("gate", e, gate=second_of_three, mode=V7)
    assert k("gate", e, gate=lone, mode=V7) == k("gate", e, gate=last_of_three, mode=V7)
    # a legacy gate (no batch/pending keys at all) is a lone batch
    assert k("gate", e, gate=gate_pending(), mode=V7) == k("gate", e, gate=lone, mode=V7)
    # the mode string still separates v7 from v6 on the identical state
    assert k("gate", e, gate=lone, mode=V7) != k("gate", e, gate=lone, mode=m.ANCHOR_V6)
    # history / workup keys: v7 == v6 shape (only the mode string differs)
    assert k("history", e, mode=V7) != k("history", e, mode=m.ANCHOR_V6)
    assert k("workup", e, wk=2, mode=V7) != k("workup", e, wk=2, mode=m.ANCHOR_V6)
    assert k("workup", e, wk=2, mode=V7) == k("workup", env(searches=0), wk=2, mode=V7)


if __name__ == "__main__":
    fns = [v for n, v in sorted(globals().items()) if n.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(fns)} checks green")
