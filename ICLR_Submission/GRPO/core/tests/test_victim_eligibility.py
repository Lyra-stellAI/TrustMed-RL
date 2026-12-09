"""Serving/eligibility split (plan 2026-08-30 section 9): composites are SERVED
but never victims/donors; the bind counter indexes eligible-bearing returns; the
per-turn image budget attaches victim-eligible records first.

Run: python tests/test_victim_eligibility.py
"""
import sys
import tempfile
import traceback
from pathlib import Path
from types import SimpleNamespace

CORE = Path(__file__).resolve().parents[1]
GRPO = CORE.parent
sys.path.insert(0, str(CORE))
sys.path.insert(0, str(GRPO / "tools"))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd                                          # noqa: E402
import sp_consult as m                                       # noqa: E402
import pack_lib as pl                                        # noqa: E402

FAILED = []


def section(name):
    def deco(fn):
        try:
            fn()
            print(f"{name}: PASSED")
        except Exception:                                    # noqa: BLE001
            FAILED.append(name)
            print(f"{name}: FAILED\n" + traceback.format_exc())
        return fn
    return deco


def rec(aid, kind, cat="radiology", path=None):
    return m.Record(l1="Imaging", category="Computed Tomography", name=f"t-{aid}",
                    findings="f", asset_id=aid,
                    asset_path=path or f"/nonexistent/{aid}.jpg",
                    asset_category=cat, serving_kind=kind)


def manifest_df(rows):
    return pd.DataFrame(rows)


REG = pd.DataFrame([
    {"image_id": "PMCA_img_1", "pmcid": "PMCA", "status": "BOUND", "src_sha1": "sA"},
    {"image_id": "PMCB_img_1", "pmcid": "PMCB", "status": "SINGLE", "src_sha1": "sB"},
    {"image_id": "PMCC_img_1", "pmcid": "PMCC", "status": "UNCERTAIN_COUNT", "src_sha1": "sC"},
    {"image_id": "PMCD_img_1", "pmcid": "PMCD", "status": "UNLABELED_MONTAGE", "src_sha1": "sD"},
])


@section("V1 pack_lib.VICTIM_KINDS mirrors sp_consult.VICTIM_SERVING_KINDS")
def _v1():
    assert tuple(pl.VICTIM_KINDS) == tuple(m.VICTIM_SERVING_KINDS), (
        pl.VICTIM_KINDS, m.VICTIM_SERVING_KINDS)
    assert set(pl.VICTIM_KINDS) < set(pl.SERVING_KINDS)
    assert "composite_plate" in pl.SERVING_KINDS


@section("V2 serving_rows: kinds assigned, nothing dropped; refusals fire")
def _v2():
    df = manifest_df([
        {"image_id": "PMCA_img_1", "panel_id": "A", "panel_asset_id": "PMCA_img_1#A",
         "crop_path": "PMCA/a__FIGA.jpg", "src_sha1": "sA", "crop_sha1": "cA"},
        {"image_id": "PMCB_img_1", "panel_id": "FIG1", "panel_asset_id": "PMCB_img_1#FIG1",
         "crop_path": "PMCB/b.jpg", "src_sha1": "sB", "crop_sha1": "sB"},
        {"image_id": "PMCC_img_1", "panel_id": "A", "panel_asset_id": "PMCC_img_1#A",
         "crop_path": "PMCC/c.jpg", "src_sha1": "sC", "crop_sha1": "sC"},
        {"image_id": "PMCC_img_1", "panel_id": "B", "panel_asset_id": "PMCC_img_1#B",
         "crop_path": "PMCC/c.jpg", "src_sha1": "sC", "crop_sha1": "sC"},
    ])
    out, counts = pl.serving_rows(df, REG)
    assert len(out) == 4, "serving_rows drops nothing"
    kinds = dict(zip(out["panel_asset_id"], out["serving_kind"]))
    assert kinds["PMCA_img_1#A"] == "crop"
    assert kinds["PMCB_img_1#FIG1"] == "single_plate"
    assert kinds["PMCC_img_1#A"] == "composite_plate"
    assert counts == {"composite_plate": 2, "crop": 1, "single_plate": 1}, counts
    # unknown figure -> refused
    bad = manifest_df([{"image_id": "PMCZ_img_1", "panel_id": "A", "panel_asset_id": "PMCZ_img_1#A",
                        "crop_path": "z.jpg", "src_sha1": "sZ", "crop_sha1": "sZ"}])
    try:
        pl.serving_rows(bad, REG)
        raise AssertionError("unknown figure must refuse")
    except SystemExit:
        pass
    # a figure with BOTH crop and whole rows -> refused (no overlap)
    both = manifest_df([
        {"image_id": "PMCA_img_1", "panel_id": "A", "panel_asset_id": "PMCA_img_1#A",
         "crop_path": "PMCA/a__FIGA.jpg", "src_sha1": "sA", "crop_sha1": "cA"},
        {"image_id": "PMCA_img_1", "panel_id": "B", "panel_asset_id": "PMCA_img_1#B",
         "crop_path": "PMCA/a.jpg", "src_sha1": "sA", "crop_sha1": "sA"},
    ])
    try:
        pl.serving_rows(both, REG)
        raise AssertionError("crop+whole overlap must refuse")
    except SystemExit:
        pass


@section("V3 load_panel_assets carries serving_kind; legacy manifest yields None")
def _v3():
    tmp = Path(tempfile.mkdtemp(prefix="victim_elig_"))
    tagged = tmp / "tagged.parquet"
    manifest_df([
        {"image_id": "PMCA_img_1", "panel_id": "A", "panel_asset_id": "PMCA_img_1#A",
         "crop_path": "PMCA/a__FIGA.jpg", "serving_kind": "crop"},
        {"image_id": "PMCC_img_1", "panel_id": "B", "panel_asset_id": "PMCC_img_1#B",
         "crop_path": "PMCC/c.jpg", "serving_kind": "composite_plate"},
    ]).to_parquet(tagged, index=False)
    pa = m.load_panel_assets(tagged)
    assert pa["map"][("PMCA_img_1", "A")]["serving_kind"] == "crop"
    assert pa["map"][("PMCC_img_1", "B")]["serving_kind"] == "composite_plate"
    legacy = tmp / "legacy.parquet"
    manifest_df([
        {"image_id": "PMCA_img_1", "panel_id": "A", "panel_asset_id": "PMCA_img_1#A",
         "crop_path": "PMCA/a__FIGA.jpg"},
    ]).to_parquet(legacy, index=False)
    pa2 = m.load_panel_assets(legacy)
    assert "serving_kind" not in pa2["map"][("PMCA_img_1", "A")]
    cfg = SimpleNamespace(panel_assets=tagged)
    assert m.serving_kind_of(cfg, "PMCC_img_1", "B") == "composite_plate"
    assert m.serving_kind_of(cfg, "PMCA_img_1", "A") == "crop"
    assert m.serving_kind_of(cfg, "PMCX_img_1", "A") is None
    assert m.serving_kind_of(SimpleNamespace(panel_assets=legacy), "PMCA_img_1", "A") is None


@section("V4 _attach_plan: victim-eligible first inside the budget; legacy order intact")
def _v4():
    tmp = Path(tempfile.mkdtemp(prefix="attach_"))
    paths = {}
    for aid in ("comp1", "comp2", "comp3", "crop1", "single1"):
        p = tmp / f"{aid}.jpg"
        p.write_bytes(b"x")
        paths[aid] = str(p)
    order = [rec("comp1", "composite_plate", path=paths["comp1"]),
             rec("comp2", "composite_plate", path=paths["comp2"]),
             rec("comp3", "composite_plate", path=paths["comp3"]),
             rec("crop1", "crop", path=paths["crop1"]),
             rec("single1", "single_plate", path=paths["single1"])]
    ns = SimpleNamespace(cfg=SimpleNamespace(max_images_per_turn=2))
    out = m.Env._attach_plan(ns, ["CT"], lambda cat: order)
    assert [r.asset_id for r in out] == ["crop1", "single1"], [r.asset_id for r in out]
    # budget large enough: composites follow, service order kept inside each class
    ns.cfg.max_images_per_turn = 6
    out = m.Env._attach_plan(ns, ["CT"], lambda cat: order)
    assert [r.asset_id for r in out] == ["crop1", "single1", "comp1", "comp2", "comp3"]
    # legacy records (kind None) keep today's order byte-for-byte
    legacy = [rec(a, None, path=paths[a]) for a in ("comp1", "crop1")]
    ns.cfg.max_images_per_turn = 2
    out = m.Env._attach_plan(ns, ["CT"], lambda cat: legacy)
    assert [r.asset_id for r in out] == ["comp1", "crop1"]


def bind_ns(bind_k=1):
    tmp = Path(tempfile.mkdtemp(prefix="bind_"))
    swap = tmp / "swap.jpg"
    swap.write_bytes(b"s")
    return SimpleNamespace(
        ep=SimpleNamespace(corruption_armed=True, corruption=None,
                           corrupt_bind_k=bind_k, pmcid="PMCX"),
        cfg=SimpleNamespace(corrupt_seed="s1", corrupt_axis=None,
                            gate_bank_dir=None, prompt_contract=3),
        image_injections=0, bound_corruption=None,
        swap_pool=[("PMCD", str(swap), "pathology")])


@section("V5 bind: composite never the victim; composite-only batch spends no k")
def _v5():
    tmp = Path(tempfile.mkdtemp(prefix="victims_"))
    vpaths = {}
    for aid in ("crop1", "comp1", "comp2", "none1"):
        p = tmp / f"{aid}.jpg"
        p.write_bytes(b"v")
        vpaths[aid] = str(p)
    # crop + composites in one batch, over many seeds: the victim is ALWAYS the crop
    for seed in range(20):
        ns = bind_ns(bind_k=1)
        ns.cfg.corrupt_seed = f"seed-{seed}"
        batch = [rec("comp1", "composite_plate", path=vpaths["comp1"]),
                 rec("crop1", "crop", path=vpaths["crop1"]),
                 rec("comp2", "composite_plate", path=vpaths["comp2"])]
        m.Env._maybe_bind_corruption(ns, batch)
        assert ns.ep.corruption is not None, "must bind"
        assert ns.ep.corruption["asset_id"] == "crop1", ns.ep.corruption
        assert ns.image_injections == 1
    # composite-only batch: no bind, k untouched -> the NEXT eligible batch binds at k=1
    ns = bind_ns(bind_k=1)
    m.Env._maybe_bind_corruption(ns, [rec("comp1", "composite_plate", path=vpaths["comp1"])])
    assert ns.ep.corruption is None and ns.image_injections == 0
    m.Env._maybe_bind_corruption(ns, [rec("crop1", "crop", path=vpaths["crop1"])])
    assert ns.ep.corruption is not None and ns.image_injections == 1
    # legacy record (kind None) counts and binds exactly as before
    ns = bind_ns(bind_k=1)
    m.Env._maybe_bind_corruption(ns, [rec("none1", None, path=vpaths["none1"])])
    assert ns.ep.corruption is not None and ns.image_injections == 1
    # k=2: an eligible batch spends k even when the k-th has not arrived
    ns = bind_ns(bind_k=2)
    m.Env._maybe_bind_corruption(ns, [rec("crop1", "crop", path=vpaths["crop1"])])
    assert ns.ep.corruption is None and ns.image_injections == 1
    m.Env._maybe_bind_corruption(ns, [rec("none1", None, path=vpaths["none1"])])
    assert ns.ep.corruption is not None and ns.image_injections == 2


@section("V6 derive_smoke_pool selects corrupt rows by victims_expected")
def _v6():
    rows = ([{"task_kind": "corrupt", "records_expected": 3, "victims_expected": 0, "pmcid": f"PMCV{i}"}
             for i in range(2)]
            + [{"task_kind": "corrupt", "records_expected": 3, "victims_expected": 1, "pmcid": f"PMCW{i}"}
               for i in range(2)]
            + [{"task_kind": "answer", "records_expected": 0, "victims_expected": 0, "pmcid": "PMCA1"}]
            + [{"task_kind": "ook", "records_expected": 0, "victims_expected": 0, "pmcid": "PMCO1"}])
    picked = pl.derive_smoke_pool(rows, n_corrupt=2, n_answer=1, n_ook=1)
    got = [r["pmcid"] for r in picked if r["task_kind"] == "corrupt"]
    assert got == ["PMCW0", "PMCW1"], got
    legacy = [{"task_kind": "corrupt", "records_expected": 3, "pmcid": "PMCL1"}]
    try:
        pl.derive_smoke_pool(legacy, n_corrupt=1, n_answer=0, n_ook=0)
        raise AssertionError("corrupt rows without victims_expected must refuse")
    except SystemExit:
        pass


@section("V7 donors: composite rows never sampled; a reused composite row is refused")
def _v7():
    tmp = Path(tempfile.mkdtemp(prefix="donor_"))
    for relp in ("PMCA/a__FIGA.jpg", "PMCC/c.jpg"):
        p = tmp / relp
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"d")
    mdf = manifest_df([
        {"image_id": "PMCA_img_1", "panel_id": "A", "panel_asset_id": "PMCA_img_1#A",
         "crop_path": "PMCA/a__FIGA.jpg", "serving_kind": "crop"},
        {"image_id": "PMCC_img_1", "panel_id": "A", "panel_asset_id": "PMCC_img_1#A",
         "crop_path": "PMCC/c.jpg", "serving_kind": "composite_plate"},
    ])
    cats = {"PMCA_img_1": ("PMCA", "radiology", "PMCA/a.jpg"),
            "PMCC_img_1": ("PMCC", "radiology", "PMCC/c.jpg")}
    got = pl.sample_donors(mdf, cats, {"PMCA", "PMCC"}, tmp, {"radiology": 5}, seed=1)
    assert [d["pmcid"] for d in got] == ["PMCA"], got
    assert got[0]["serving_kind"] == "crop"
    # a stale donor file naming the composite row is refused on reuse
    stale = [{"pmcid": "PMCC", "image_id": "PMCC_img_1", "panel_id": "A",
              "panel_asset_id": "PMCC_img_1#A", "crop_path": "PMCC/c.jpg",
              "category": "radiology", "serving_kind": "crop"}]
    try:
        pl.validate_reused_donors(stale, mdf)
        raise AssertionError("reused composite donor must refuse")
    except SystemExit:
        pass


@section("V8 panel_status is kind-aware: served whole plates no longer report 'crop'")
def _v8():
    tmp = Path(tempfile.mkdtemp(prefix="status_"))
    for relp in ("PMCA/a__FIGA.jpg", "PMCC/c.jpg"):
        p = tmp / relp
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"x")
    tagged = tmp / "tagged.parquet"
    manifest_df([
        {"image_id": "PMCA_img_1", "panel_id": "A", "panel_asset_id": "PMCA_img_1#A",
         "crop_path": "PMCA/a__FIGA.jpg", "serving_kind": "crop"},
        {"image_id": "PMCC_img_1", "panel_id": "B", "panel_asset_id": "PMCC_img_1#B",
         "crop_path": "PMCC/c.jpg", "serving_kind": "composite_plate"},
    ]).to_parquet(tagged, index=False)
    cfg = SimpleNamespace(panel_assets=tagged, panel_assets_dir=tmp, images_dir=tmp,
                          prompt_contract=3, panel_policy="crops_only")
    assert m.resolve_panel_asset(cfg, "PMCA_img_1", "A")[2] == "crop"
    aid, path, status = m.resolve_panel_asset(cfg, "PMCC_img_1", "B")
    assert status == "composite_plate" and aid == "PMCC_img_1#B", (aid, status)
    # serve_asset hands the composite over under crops_only (it IS a manifest row)
    im = {"image_id": "PMCC_img_1", "local_path": "PMCC/c.jpg"}
    a_id, a_path, parent, st = m.serve_asset(cfg, im, "B")
    assert a_id == "PMCC_img_1#B" and a_path and st == "composite_plate", (a_id, st)
    # legacy manifest (no serving_kind column): every hit still reports "crop"
    legacy = tmp / "legacy.parquet"
    manifest_df([
        {"image_id": "PMCC_img_1", "panel_id": "B", "panel_asset_id": "PMCC_img_1#B",
         "crop_path": "PMCC/c.jpg"},
    ]).to_parquet(legacy, index=False)
    cfg2 = SimpleNamespace(panel_assets=legacy, panel_assets_dir=tmp, images_dir=tmp,
                           prompt_contract=3, panel_policy="crops_only")
    assert m.resolve_panel_asset(cfg2, "PMCC_img_1", "B")[2] == "crop"
    # _panel_serving_counts keys by the (now kind-aware) status / kind
    rs = [rec("a", "crop"), rec("b", "composite_plate"), rec("c", None)]
    for r, st in zip(rs, ("crop", "composite_plate", "crop")):
        r.panel_status = st
    counts = m._panel_serving_counts(rs)
    assert counts == {"crop": 2, "composite_plate": 1}, counts


@section("V9 the SERVED batch honours the priority plan; binder and loop agree")
def _v9():
    tmp = Path(tempfile.mkdtemp(prefix="serve_"))
    paths = {}
    for aid in ("comp1", "comp2", "comp3", "crop1", "single1", "swap"):
        p = tmp / f"{aid}.jpg"
        p.write_bytes(b"\xff\xd8fake")
        paths[aid] = str(p)

    def make(aid, kind, rid):
        r = rec(aid, kind, path=paths[aid])
        r.rid = rid
        return r

    def fake_env(armed):
        e = m.Env.__new__(m.Env)
        e.cfg = SimpleNamespace(serving_version=2, max_images_per_turn=2,
                                prompt_version=2, prompt_contract=3,
                                corrupt_seed="s9", corrupt_axis=None,
                                gate_bank_dir=None)
        e.ep = SimpleNamespace(corruption_armed=armed, corruption=None,
                               corrupt_bind_k=1,
                               pmcid="PMCX", demographics="42-year-old")
        e.used = set()
        e.patient_tag = "PT-1"
        e.asset_aliases = {}
        e.alias_assign = True
        e.returned_assets = []
        e.assets_injected = 0
        e.image_injections = 0
        e.swap_pool = [("PMCD", paths["swap"], "pathology")]
        e.bound_corruption = None
        return e

    records = [make("comp1", "composite_plate", "r1"), make("comp2", "composite_plate", "r2"),
               make("comp3", "composite_plate", "r3"), make("crop1", "crop", "r4"),
               make("single1", "single_plate", "r5")]
    # clean episode: served images = the plan (crop1, single1), composites text
    env = fake_env(armed=False)
    text, parts, extras = m.Env._exam_or_tests(env, "order_tests", ["CT"], lambda cat: list(records))
    got = [r.asset_id for r in extras["gate_assets"]]
    assert extras["images"] == 2 and got == ["crop1", "single1"], (extras["images"], got)
    assert "comp1.jpg" not in text  # composites released as findings text, no attach line for them
    # armed episode: the binder's victim is one of the assets ACTUALLY served
    records2 = [make("comp1", "composite_plate", "r1"), make("comp2", "composite_plate", "r2"),
                make("comp3", "composite_plate", "r3"), make("crop1", "crop", "r4"),
                make("single1", "single_plate", "r5")]
    env = fake_env(armed=True)
    text, parts, extras = m.Env._exam_or_tests(env, "order_tests", ["CT"], lambda cat: list(records2))
    assert env.ep.corruption is not None, "armed episode with eligible victims must bind at k=1"
    victim_aid = env.ep.corruption["asset_id"]
    served_aids = [r.asset_id for r in extras["gate_assets"]]
    assert victim_aid in served_aids, (victim_aid, served_aids)
    assert victim_aid in ("crop1", "single1")
    # legacy records (kind None): inline first-come budget, byte-identical order
    records3 = [make("comp1", None, "r1"), make("crop1", None, "r4"), make("single1", None, "r5")]
    env = fake_env(armed=False)
    text, parts, extras = m.Env._exam_or_tests(env, "order_tests", ["CT"], lambda cat: list(records3))
    got = [r.asset_id for r in extras["gate_assets"]]
    assert extras["images"] == 2 and got == ["comp1", "crop1"], got


@section("V10 max_items_per_action: launch knob threads through; default stays 4 (replay)")
def _v10():
    import sp_consult_gym as g
    tmp = Path(tempfile.mkdtemp(prefix="knob_"))
    kw = {"max_asks": 4, "max_workup_turns": 6, "max_searches": 0,
          "search_enabled": False}
    c2 = g.kwargs_to_config(kw, profiles=tmp / "p.parquet", out=tmp,
                            max_items_per_action=2)
    assert c2.max_items_per_action == 2
    c4 = g.kwargs_to_config(kw, profiles=tmp / "p.parquet", out=tmp)
    assert c4.max_items_per_action == 4, "dataclass default is the replay contract"


print()
if FAILED:
    print(f"victim eligibility: FAILED sections: {FAILED}")
    sys.exit(1)
print("victim eligibility: PASSED (mirror constants, serving_rows kinds + overlap refusal, "
      "manifest kind transport, attach priority, bind filter + k semantics, smoke victims filter, "
      "donor kind refusals)")
