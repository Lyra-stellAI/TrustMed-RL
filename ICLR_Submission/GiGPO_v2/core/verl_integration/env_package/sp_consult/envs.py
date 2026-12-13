"""sp_consult env package for verl-agent — search-env pattern, thread-backed.

Batch row -> env_kwargs -> per-episode Config -> SpConsultSession (the
stepwise facade over the REAL run_episode; parity asserted by
Long-Horizon/tests/test_sp_consult_gym.py). Threads, not processes: episodes
are I/O-bound (vLLM policy server + patient-sim API + local search server),
and sp_consult's own collectors already run ThreadPoolExecutor.

Step contract (what the fork's TrajectoryCollector consumes):
    obs      list[dict]: {"text": prompt, "multi_modal": [...] or None}
    rewards  np.float32 per env — the turn's own reward; terminal proxy is
             folded into the last step (reward-design v3, judge-free)
    dones    np.bool_
    infos    per env: {"anchor_obs": semantic anchor_key hash (GiGPO step
             groups cluster on EXACT MATCH of this — never raw prompt text),
             "won": bool, "is_action_valid": True, and at done the full
             record under "episode_record"}

On done each env appends ONE slim line to `records_out` (pre-DAPO-filter, the
curriculum's mastery feed):
    {"pmcid","task_kind","global_step","reward","workup_turns","searches",
     "outcome_kind"}

`env_num` = data.train_batch_size (tasks), `group_n` = env.rollout.n (the
GiGPO group; every group member shares the SAME env_kwargs row — jittered
caps and corrupt_seed are per task-visit by construction, so the group shares
one opening and one corruption, exactly what episode grouping requires).
"""

from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

# SP_CONSULT_HOME wins: after the PATCHES.md copy parents[3] is agent_system
LH_ROOT = Path(os.environ.get("SP_CONSULT_HOME") or Path(__file__).resolve().parents[3])
_LH = LH_ROOT
sys.path.insert(0, str(_LH))

import sp_consult as m                                       # noqa: E402
import sp_consult_gym as g                                   # noqa: E402
import live_panel as lp                                      # noqa: E402
import export_gigpo as gx                                    # noqa: E402
import curriculum as cur                                     # noqa: E402
from case_contracts import A4_CASE_ENVIRONMENTS              # noqa: E402


def pick_donor_list(is_train: bool, donor_list, donor_list_val):
    """The donor file THIS env binds corruption swaps from (P8, 2026-08-30):
    a val env with a held-out val donor file uses it; everything else -- train
    envs, and val envs of a pack without the split -- uses the shared file."""
    if not is_train and donor_list_val is not None:
        return donor_list_val
    return donor_list


class SpConsultMultiThreadEnv:
    """One object owning env_num*group_n live sessions."""

    def __init__(self, seed: int, env_num: int, group_n: int, is_train: bool,
                 env_config):
        self.seed, self.is_train = seed, is_train
        self.env_num, self.group_n = env_num, group_n
        self.n = env_num * group_n
        ec = env_config
        self.profiles_path = Path(ec.profiles)
        self.case_environment = str(getattr(ec, "case_environment", "legacy") or "legacy")
        self.case_core, self.episode_runner = m, None
        if self.case_environment in A4_CASE_ENVIRONMENTS:
            from a4_case_environment import load
            penalize_orders = cur.read_switch(getattr(ec, "penalize_unavailable_orders", None),
                                              "env.sp_consult.penalize_unavailable_orders")
            runtime = load(ec.a4_home, ec.a4_catalog, self.case_environment,
                           penalize_unavailable_orders=penalize_orders)
            self.case_core, self.episode_runner = runtime.core, runtime.run_episode
        elif self.case_environment != "legacy":
            raise ValueError(f"Unknown case environment {self.case_environment!r}")
        self.rows = {r["pmcid"]: r for r in self.case_core.load_profiles(self.profiles_path)}
        self.out_root = Path(ec.out_dir)
        self.records_out = Path(ec.records_out)
        self.search_url = getattr(ec, "search_url", None) or None
        self.gate_bank_dir = (Path(ec.gate_bank_dir)
                              if getattr(ec, "gate_bank_dir", None) else None)
        self.images_dir = (Path(ec.images_dir)
                           if getattr(ec, "images_dir", None) else None)
        # run-family serving/prompt constants (recorded per episode in
        # budgets): post_baseline grid + panel-crop overlay (2026-08-17) and
        # the identity anchor (2026-08-18). identity_anchor MUST match the
        # SFT family this policy was cold-started from — its enforcement is
        # retry-based and rl_mode has no retries, so under RL it is a prompt
        # shape the policy must already know
        self.post_baseline = bool(getattr(ec, "post_baseline", False))
        self.identity_anchor = bool(getattr(ec, "identity_anchor", False))
        # GiGPO step-anchor scheme (v5_coarse | v6_phase | v7_phase_batch;
        # sp_consult.ANCHOR_MODES). The v5-vs-v6 A/B canary arms differ ONLY on
        # this. Unset = the sp_consult Config default (v7_phase_batch since
        # 2026-09-08; v5_coarse before) -- never written explicitly, so a
        # pre-knob launch replays byte-identically.
        self.anchor_mode = getattr(ec, "anchor_mode", None) or None
        self.panel_assets = (Path(ec.panel_assets)
                             if getattr(ec, "panel_assets", None) else None)
        self.panel_assets_dir = (Path(ec.panel_assets_dir)
                                 if getattr(ec, "panel_assets_dir", None)
                                 else None)
        # deterministic corruption-donor file (tools/build_pack.py); None =
        # legacy profile-derived pool. Threaded to every session's Config
        # P8 (2026-08-30): a VALIDATION env binds its swaps from a held-out donor
        # file when one is configured -- with one shared file every val swap
        # image has been trained on as a swap, and "known picture => mismatch"
        # leaks into val mismatch recall. Train envs ignore donor_list_val; a
        # run without it keeps the shared file.
        self.donor_list = pick_donor_list(
            is_train,
            Path(ec.donor_list) if getattr(ec, "donor_list", None) else None,
            Path(ec.donor_list_val) if getattr(ec, "donor_list_val", None) else None)
        self.donor_min_per_category = int(getattr(ec, "donor_min_per_category", 10) or 0)
        # the consultation WITHOUT the integrity check (2026-12-07, Amber: "drop integrity check, so it
        # will be removed from reward function, RL environment, and anchor key"). Unset = with the
        # check, the contract of every earlier run. Off: every session's Config carries
        # integrity_check=False (session_cfg), no donor pool is built or required, and the reward
        # matrix is the board without the mismatch prices -- one handed over next to the switch is
        # refused below by validate_rewards, by name. The curriculum and the validation rows read the
        # same switch from the launcher's INTEGRITY_CHECK (the fork's dataset hook passes them no
        # config), so the two must agree in THIS process: a trainer that plans tasks for one
        # contract and plays them under the other is stopped here, before the first rollout.
        self.integrity_check = cur.read_switch(getattr(ec, "integrity_check", None),
                                               "env.sp_consult.integrity_check")
        if cur.integrity_check_from_env() != self.integrity_check:
            raise ValueError(
                f"env.sp_consult.integrity_check={self.integrity_check} but the launcher's INTEGRITY_CHECK "
                f"says {cur.integrity_check_from_env()} (environment value "
                f"{os.environ.get('INTEGRITY_CHECK')!r}; unset = on): export INTEGRITY_CHECK=0 together with "
                "+env.sp_consult.integrity_check=false, or neither (launch/run_rl.sh sets both). If "
                "run_rl.sh did launch this: the trainer has joined a Ray cluster that was started before "
                "the launch (`ray start`, RAY_ADDRESS), whose workers do not see what the launcher "
                "exports -- `ray stop`, unset RAY_ADDRESS, and launch again so Ray starts under the launcher")
        # What follows from the switch is settled HERE, so that a launch by hand (no run_rl.sh to
        # set the knobs) stops before the model is loaded instead of at the first reset: the step
        # anchor left unset is the scheme of this consultation, and one that keys the other
        # consultation is refused (as are chunked delivery, a picture budget next to the check and
        # a reward board that names the other consultation, below, where each is read).
        if not self.integrity_check:
            self.donor_list = None
            if not self.anchor_mode:
                self.anchor_mode = m.ANCHOR_V8
            elif self.anchor_mode not in m.NO_CHECK_ANCHORS:
                raise ValueError(f"env.sp_consult.anchor_mode={self.anchor_mode} keys a consultation with the "
                                 f"integrity check; choose from {m.NO_CHECK_ANCHORS} when running without it")
        elif self.anchor_mode in m.NO_CHECK_ANCHORS:
            raise ValueError(f"env.sp_consult.anchor_mode={self.anchor_mode} has no gate branch: it keys a consultation "
                             "without the integrity check (+env.sp_consult.integrity_check=false)")
        # the picture budget of one prompt, in vision tokens (Config.image_token_budget): run_rl.sh
        # derives it from MAX_PROMPT_LEN for a run without the check, where an order's pictures share
        # the workup prompt with the whole history. Unset / 0 = none.
        self.image_token_budget = int(getattr(ec, "image_token_budget", 0) or 0)
        if self.image_token_budget < 0 or (self.image_token_budget and self.integrity_check):
            raise ValueError(f"env.sp_consult.image_token_budget={self.image_token_budget}: it must be >= 0, and "
                             "it is a rule of the consultation without the integrity check only (with the check a "
                             "figure arrives on a gate prompt, which carries no workup history)")
        # a relaunched segment (rollback / plateau confirmation, full-run rev 5): its records
        # must never merge with the segment they replace -> stamped into every record
        self.run_generation = int(getattr(ec, "run_generation", 0) or 0)
        # evidence surface (2026-08-22 crops wave). The frozen EVAL contract
        # pins crops_only; the RL family must train on the same surface or it
        # optimizes against plates its evaluation never shows. None = env
        # default (whole_figure), only correct with no registry at all
        self.panel_policy = getattr(ec, "panel_policy", None)
        self.patient_model = getattr(ec, "patient_model", None) or m.RL_PATIENT_MODEL
        self.patient_base_url = getattr(ec, "patient_base_url", None)
        self.invalid_penalty = float(getattr(ec, "invalid_penalty", -0.01) or -0.01)   # run_rl.sh always passes FORFEIT_PENALTY
        # session_cfg inherits the gym's RL category limit unless the launcher supplies one.
        self.max_items_per_action = int(getattr(ec, "max_items_per_action", 0) or 0) or None
        # chunked image delivery (2026-09-07 plan section 1.4): a return whose figures exceed
        # one batch hands the rest over as further gate turns; unset = the dataclass default
        # (legacy single batch), the replay contract of every earlier record.
        self.deliver_mode = str(getattr(ec, "deliver_mode", "") or "") or None
        self.deliver_chunk = int(getattr(ec, "deliver_chunk", 0) or 0) or None
        self.max_batches_per_order = int(getattr(ec, "max_batches_per_order", 0) or 0) or None
        if not self.integrity_check and self.deliver_mode == m.DELIVER_CHUNKED:
            raise ValueError("env.sp_consult.deliver_mode=chunked hands later batches over through gate turns; a "
                             "run without the integrity check has none (leave deliver_mode unset, or legacy)")
        # P15-lite (2026-09-08, plan section 5): forfeits are charged on their own row by the
        # trainer (is_action_valid=False + apply_invalid_action_penalty); the env emits no penalty
        # in the trainer-facing reward. Unset = the pre-v5 global path (replay contract). The
        # value comes through the SAME manual bridge as max_items_per_action (session_cfg).
        self.local_penalty = str(getattr(ec, "local_penalty", "0")).strip().lower() in ("1", "true", "yes")
        # budget forcing (2026-09-09, plan section A): conclude | conclude_retry. Unset = the
        # dataclass default (conclude_retry). The pre-09-09 cap path was removed.
        self.conclude_mode = str(getattr(ec, "conclude_mode", "") or "") or None
        # The launcher passes the saved policy on resume. With no override, kwargs_to_config
        # selects format_only for v8 and the original strict policy for gated sessions.
        self.rule_violation = str(getattr(ec, "rule_violation", "") or "") or None
        self.patient_temperature = float(getattr(ec, "patient_temperature", 0.0) or 0.0)
        self._attempts: dict = {}                # per-global_step retry counter (attempt_for)
        # terminal reward matrix overrides (reward-design v3 + the
        # evidence-coverage floor of reward-coverage-v1). Threaded verbatim to
        # SpConsultSession so ONLINE training prices the exact scalar the
        # offline exporter would — leaving this unset while exporting with
        # --coverage-floor would silently train and evaluate on two different
        # reward functions
        self.rewards = dict(getattr(ec, "rewards", None) or {})
        if "integrity_check" in self.rewards:
            # a board handed over whole and marked: the mark must name THIS consultation. Overwriting
            # it would price the run on a board its author did not write (and a gated stamp never
            # carries the key, so a matching `true` is dropped rather than recorded)
            named = cur.read_switch(self.rewards.pop("integrity_check"), "env.sp_consult.rewards.integrity_check")
            if named != self.integrity_check:
                raise ValueError(f"env.sp_consult.rewards is marked as a board {'with' if named else 'without'} the "
                                 f"integrity check, and env.sp_consult.integrity_check says this run is "
                                 f"{'with' if self.integrity_check else 'without'} it")
        if not self.integrity_check:
            self.rewards["integrity_check"] = False
        rubric_path = getattr(ec, "required_test_rubrics", None)
        if self.case_environment in A4_CASE_ENVIRONMENTS and (self.integrity_check or not rubric_path):
            raise ValueError("A4 training requires no integrity check and the patient-level key evidence bank")
        self.required_test_rubrics = {}
        if rubric_path:
            from required_tests import load_rubrics
            self.required_test_rubrics, digest = load_rubrics(rubric_path)
            expected = getattr(ec, "required_test_rubric_sha", None)
            if expected and expected != digest:
                raise ValueError("Required-test rubric contents differ from the launch manifest")
            schema = next(iter(self.required_test_rubrics.values())).get("schema")
            mode = {"diagnostic_sufficiency/v1": "diagnostic_sufficiency", "key_evidence/v1": "key_evidence"}.get(schema, "required_tests")
            self.rewards.update(coverage_mode=mode, rubric_sha256=digest,
                                missing_test_penalty=float(getattr(ec, "missing_test_penalty", 0.25)))
            version = getattr(ec, "key_evidence_version", None)
            if self.case_environment in A4_CASE_ENVIRONMENTS:
                version = gx.key_evidence.CURRENT_REWARD_VERSION if version is None else int(version)
                if mode != "key_evidence" or version not in gx.key_evidence.DISTRIBUTIONAL_VERSIONS:
                    raise ValueError("A4 training requires key evidence reward v6 or v7")
            if version == 7 and any(r.get("inventory_scope") != gx.key_evidence.INVENTORY_SCOPE
                                    for r in self.required_test_rubrics.values()):
                raise ValueError("Reward v7 requires the doctor inventory through stage 5 for every patient reference")
            if mode == "key_evidence" and version is not None:
                self.rewards["key_evidence_version"] = version
            if mode == "key_evidence" and gx.key_evidence_version(self.rewards) in gx.key_evidence.DISTRIBUTIONAL_VERSIONS:
                self.evidence_patient_map, map_sha = gx.key_evidence.load_patient_map(rubric_path, digest)
                if map_sha:
                    self.rewards["patient_map_sha256"] = map_sha
            rho = getattr(ec, "key_evidence_rho", None)
            if rho is not None:
                self.rewards["key_evidence_rho"] = rho
        local_orders = str(getattr(ec, "local_redundant_orders", "0")).lower() in ("1", "true")
        if local_orders and self.rule_violation != "format_only":
            if not self.integrity_check and not self.rule_violation:
                self.rule_violation = "noop"  # the separate, explicitly enabled order ablation
            if not self.local_penalty:
                raise ValueError("Redundant order penalties require local_penalty")
            self.rewards["local_redundant_orders"] = True
        for key in ("coverage_floor", "coverage_power"):
            v = getattr(ec, key, None)
            if v is not None:
                self.rewards[key] = float(v)
        # blind_cap predicate version (PC1, 2026-08-30): a STRING key in the
        # matrix, recorded per episode (sp_consult_gym :343) so replay prices
        # each record under the predicate it earned live. Unset = absent =
        # legacy — never written as a default.
        bcm = getattr(ec, "blind_cap_mode", None)
        if bcm:
            self.rewards["blind_cap_mode"] = str(bcm)
        # the two false-exit prices are matrix keys like the floor and the
        # predicate above, so the stamped reward_matrix / reward_contract
        # replay each record under the prices it earned live; unset = the
        # board. `false_exit` is the pre-split spelling: one price for both.
        # zero_workup_wrong (2026-09-09 plan item C), format_failure and
        # waved_dx (2026-09-11) ride the same way; run_rl.sh always passes
        # them (0 = the pre-knob free 0).
        legacy = getattr(ec, "false_exit", None)
        for key in ("false_mismatch", "false_ook", "zero_workup_wrong", "format_failure", "waved_dx"):
            v = getattr(ec, key, None)
            if v is None and key in ("false_mismatch", "false_ook"):
                v = legacy
            if v is not None:
                self.rewards[key] = float(v)
        # fail at construction, not at the first rollout: the matrix ordering
        # (floor < r_ook, cap <= partial) is checked against the V3 defaults
        # here and again per visit against that row's scheduled r_ook
        board = g.rewards_for_visit(self.rewards, {})
        if gx.integrity_checked(board) != self.integrity_check:
            raise ValueError("The selected reward requires INTEGRITY_CHECK=0")
        # -- the dx scorer (judge-in-the-loop, 2026-08-25) ----------------------
        # judge = panel (default: the frozen eval panel + guarded ontology
        # floor, binary at the bar) | ontology (D-v2, the fallback/ablation) |
        # strict (the pre-2026-08-25 exact match, parity tests only).
        # A validation env (is_train=False) never feeds the mastery sampler
        # and keeps its own panel cache / raw files, so validation episodes
        # cannot move curriculum state or the training canaries.
        self.judge_mode = str(getattr(ec, "judge", "panel") or "panel")
        self.ingest_records = bool(is_train)
        if not is_train:
            self.records_out = self.records_out.with_name(
                self.records_out.stem + "_val" + self.records_out.suffix)
        self.panel = None
        if self.judge_mode == "panel":
            cache = Path(getattr(ec, "judge_cache", None)
                         or self.records_out.parent / "panel_cache.jsonl")
            raw = Path(getattr(ec, "judge_raw_out", None)
                       or self.records_out.parent / "panel_raw.jsonl")
            if not is_train:
                cache = cache.with_name(cache.stem + "_val" + cache.suffix)
                raw = raw.with_name(raw.stem + "_val" + raw.suffix)
            judges_cfg = getattr(ec, "judges", None)
            if isinstance(judges_cfg, str):
                judges = [j.strip() for j in judges_cfg.split(",") if j.strip()]
            elif judges_cfg:
                judges = [str(j) for j in judges_cfg]
            else:
                judges = list(lp.DEFAULT_JUDGES)
            pkw = dict(judges=judges, cache_path=cache, raw_out=raw,
                       medgemma_url=getattr(ec, "medgemma_url", None) or None,
                       medgemma_model=getattr(ec, "medgemma_model", None) or None,
                       concurrency=int(getattr(ec, "judge_concurrency", 48) or 48),
                       # 0.0: ANY fallback halts at the next reset -- one
                       # fallback-priced member poisons its GiGPO group
                       fallback_halt_share=float(getattr(ec, "judge_fallback_halt_share", 0.0) or 0.0),
                       flag_halt_share=float(getattr(ec, "judge_flag_halt_share", 0.02) or 0.02),
                       # 2026-08-26: retry a successful-but-unparseable
                       # judge reply once (JSON-repair nudge) before the fallback
                       judge_parse_retries=int(getattr(ec, "judge_parse_retries", 1) or 1))
            factory = getattr(ec, "panel_factory", None)      # the suites' canned panel
            self.panel = factory(**pkw) if factory else lp.LivePanel(**pkw)
        elif self.judge_mode not in ("ontology", "strict"):
            raise ValueError(f"env.sp_consult.judge must be panel | ontology | strict, "
                             f"got {self.judge_mode!r}")
        self.score_fn = g.score_fn_for(self.judge_mode, self.panel)
        self.pool = ThreadPoolExecutor(max_workers=self.n)
        # -- corruption + the frozen opening (codex v4 findings 2, 3, 4) ---------
        # Every session shares ONE out/state dir: the frozen-opening cache is
        # keyed under cfg.state, and per-session dirs forked the GiGPO group
        # (each rollout drew its own s1). The image donor pool is what lets an
        # armed case BIND -- without it corrupt_rate is a no-op and the
        # mismatch / blind-cap / rubber-stamp rows of the matrix never occur.
        self.session_out = self.out_root / "shared"
        if self.integrity_check:
            first = next(iter(self.rows))
            base_cfg = self.session_cfg(0, {"pmcid": first, "task_kind": "answer",
                                            "max_asks": 4, "max_workup_turns": 6,
                                            "max_searches": 0, "search_enabled": False})
            self.swap_pool = m.build_swap_pool(list(self.rows.values()), base_cfg)
            self._donor_census(base_cfg)
        else:
            self.swap_pool = []      # no study is ever swapped: no donor pool to build, none to require
        self._patient_factory = self._make_patient
        # the full trajectory is the replay/export artifact; slim is the
        # curriculum feed. Validation gets its own file.
        self.records_full = self.out_root / ("trajectories.jsonl" if is_train
                                             else "trajectories_val.jsonl")
        self.panel_steps = self.out_root / ("panel_steps.jsonl" if is_train
                                            else "panel_steps_val.jsonl")
        self.sessions: list[g.SpConsultSession | None] = [None] * self.n
        self.meta: list[dict] = [{} for _ in range(self.n)]
        self.acc_reward = np.zeros(self.n, dtype=np.float64)
        self.aborted: dict[int, str] = {}       # Patch 28: env index -> reason, this batch only
        self._rec_lock = threading.Lock()

    def _donor_census(self, base_cfg) -> None:
        """Count the SERVABLE donors per category at boot and refuse to train
        when a main category has none (the image corruption channel is the only
        one): both 2026-08-27/28 8B runs armed 297 corruptions and bound 0
        because the pack shipped no donor file (the pool was the first 400
        profile rows' crops, none on disk). Written to episodes/swap_pool.json
        either way."""
        counts: dict[str, int] = {}
        for _, path, cat in self.swap_pool:
            if Path(path).is_file():
                counts[cat] = counts.get(cat, 0) + 1
        census = {"donor_list": str(self.donor_list) if self.donor_list else None,
                  "pool_rows": len(self.swap_pool), "servable_by_category": counts,
                  "min_per_category": self.donor_min_per_category,
                  "is_train": self.is_train}
        try:
            self.out_root.mkdir(parents=True, exist_ok=True)
            (self.out_root / ("swap_pool.json" if self.is_train else "swap_pool_val.json")
             ).write_text(json.dumps(census, indent=1), encoding="utf-8")
        except OSError:
            pass
        if self.donor_min_per_category > 0:
            short = [c for c in ("radiology", "pathology", "clinical_photo")
                     if counts.get(c, 0) < self.donor_min_per_category]
            if short:
                raise RuntimeError(
                    f"corruption donor pool unusable: servable donors {counts} -- "
                    f"categories under {self.donor_min_per_category}: {short}. Ship the "
                    f"donor crops (tools/build_pack.py -> donors_v2.jsonl + DONOR_LIST) or "
                    f"set +env.sp_consult.donor_min_per_category=0 to run without the "
                    f"image corruption channel being trainable.")

    # -- per-session config, patient, prewarm, records ---------------------
    def session_cfg(self, i: int, kw: dict):
        """The Config one session runs under: the visit's env_kwargs on the
        run-family constants, ONE shared out/state dir for every session."""
        extra = {}
        if self.panel_assets is not None:
            extra["panel_assets"] = self.panel_assets
        if self.panel_assets_dir is not None:
            extra["panel_assets_dir"] = self.panel_assets_dir
        if self.donor_list is not None:
            extra["donor_list"] = self.donor_list
        extra["invalid_penalty"] = self.invalid_penalty   # rl_mode forfeit knob (G9)
        if self.anchor_mode:
            extra["anchor_mode"] = self.anchor_mode
        if self.max_items_per_action:
            extra["max_items_per_action"] = self.max_items_per_action
        if self.deliver_mode:
            extra["deliver_mode"] = self.deliver_mode
        if self.deliver_chunk:
            extra["deliver_chunk"] = self.deliver_chunk
        if self.max_batches_per_order:
            extra["max_batches_per_order"] = self.max_batches_per_order
        if self.local_penalty:
            extra["local_penalty"] = True
        if getattr(self, "conclude_mode", None):     # hand-built envs (tests) skip __init__
            extra["conclude_mode"] = self.conclude_mode
        if getattr(self, "rule_violation", None):
            extra["rule_violation"] = self.rule_violation
        if not getattr(self, "integrity_check", True):     # only when off: a gated Config stays as built
            extra["integrity_check"] = False
            if getattr(self, "image_token_budget", 0):
                extra["image_token_budget"] = self.image_token_budget
        return g.kwargs_to_config(
            kw, profiles=self.profiles_path, out=self.session_out,
            search_url=self.search_url, gate_bank_dir=self.gate_bank_dir,
            images_dir=self.images_dir, post_baseline=self.post_baseline,
            identity_anchor=self.identity_anchor, panel_policy=self.panel_policy,
            patient_model=self.patient_model, patient_base_url=self.patient_base_url,
            **extra)

    def _make_patient(self, cfg):
        return m.LLMAgent(cfg, "patient", cfg.patient_model, cfg.patient_base_url,
                          cfg.patient_temperature, lambda _u: None, json_mode=True)

    def prewarm_openings(self, kwargs: list[dict]) -> int:
        """Fill the frozen-opening cache ONCE per unique (pmcid, corrupt_seed)
        before any session boots -- the standalone collector's serial pre-warm
        (sp_consult.main). Booting the group cold is a first-writer race: nine
        rollouts find the cache empty, each asks the patient for an opening,
        and the anchor state s1 they were meant to share never forms."""
        uniq: dict[tuple[str, str], dict] = {}
        for kw in kwargs:
            uniq.setdefault((kw["pmcid"], str(kw.get("corrupt_seed", "0"))), kw)

        def one(item):
            (pmcid, _seed), kw = item
            cfg = self.session_cfg(0, kw)
            stats = {k: 0 for k in ("doctor_retries", "doctor_fallbacks",
                                    "patient_retries", "patient_fallbacks")}
            core = getattr(self, "case_core", m)
            ep = core.parse_profile(self.rows[pmcid], cfg, self.swap_pool)
            core.load_or_make_opening(cfg, ep, self._patient_factory(cfg), [], stats)
            return 1
        return sum(self.pool.map(one, uniq.items()))

    def write_record(self, rec: dict) -> None:
        self.records_full.parent.mkdir(parents=True, exist_ok=True)
        with self._rec_lock:
            with self.records_full.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # -- verl-agent surface -------------------------------------------------
    def reset(self, kwargs):
        """kwargs: list of env_kwargs dicts, ONE PER SESSION (the manager has
        already repeated each task row group_n times, collector-side)."""
        if self.panel is not None:
            # close the previous env step's panel counters (fallback / flag
            # shares) and refuse to boot a new batch after a halt request --
            # here, never inside step(), so no partial GiGPO group is written
            closed = self.panel.begin_step()
            if closed.get("scored"):
                self.panel_steps.parent.mkdir(parents=True, exist_ok=True)
                with self._rec_lock, self.panel_steps.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({**closed, "spent_usd": self.panel.spent_usd}) + "\n")
            if self.panel.halt_reason:
                raise lp.PanelHalt(self.panel.halt_reason)
        kwargs = list(kwargs) if kwargs is not None else []   # np.ndarray from non_tensor_batch
        # DataProto hands non-tensor batches over as numpy object
        # arrays whose truth value is ambiguous - coerce to a plain list
        kwargs = list(kwargs) if kwargs is not None else []
        assert len(kwargs) == self.n, (len(kwargs), self.n)
        # filter_groups regeneration re-enters reset for the same global_step: the k-th
        # generation of a step is stamped so records (and GiGPO group uids) never merge
        _step0 = int((kwargs[0] or {}).get("global_step", -1)) if kwargs else -1
        attempt = self.attempt_for(_step0) if self.is_train else 0
        self.prewarm_openings(kwargs)
        for s in self.sessions:
            if s is not None:
                s.close()
        self.acc_reward[:] = 0.0
        self.aborted.clear()

        def _boot(i):
            kw = kwargs[i]
            self.meta[i] = {"pmcid": kw["pmcid"], "task_kind": kw["task_kind"],
                            "global_step": kw.get("global_step", -1),
                            # 2026-09-11: the case's difficulty band travels with the episode so the
                            # slim record can be read per band (coverage and hit rate of the cases the
                            # policy actually solves) without joining a pool that changes between runs
                            "difficulty": str(kw.get("difficulty") or ""),
                            "attempt": attempt, "run_generation": self.run_generation}
            cfg = self.session_cfg(i, kw)
            patient = self._patient_factory(cfg)
            row = self.rows[kw["pmcid"]]
            key = kw["pmcid"]
            if getattr(self, "rewards", {}).get("coverage_mode") in ("diagnostic_sufficiency", "key_evidence"):
                key = row.get("case_id") or key
            bank = getattr(self, "required_test_rubrics", {})
            rubric = (gx.key_evidence.rubric_for_chart(bank, row, self.evidence_patient_map)
                      if getattr(self, "evidence_patient_map", None) else bank.get(key))
            sess = g.SpConsultSession(cfg, row, patient,
                                      swap_pool=self.swap_pool,
                                      score_fn=self.score_fn,
                                      rewards=self.visit_rewards(kw),
                                      required_test_rubric=rubric,
                                      episode_runner=getattr(self, "episode_runner", None),
                                      task_kind=kw.get("task_kind"))
            self.sessions[i] = sess
            req, _ = sess.reset()
            return self._obs(req)

        obs = list(self.pool.map(_boot, range(self.n)))
        infos = [{"is_action_valid": True} for _ in range(self.n)]
        return obs, infos

    def step(self, actions):
        assert len(actions) == self.n

        def _one(i):
            sess = self.sessions[i]
            if sess is None or sess._done:                   # already finished
                # padding step after done: anchor must NOT be None (core_gigpo
                # to_hashable raises); a per-env sentinel keeps it a singleton
                # cluster (A^S = 0) and the loss mask zeroes it anyway.
                return (self._obs(None), 0.0, True,
                        {"is_action_valid": True, "won": False,
                         "anchor_obs": f"done:{i}", "verb": "done"})
            req, reward, done, info = sess.step(actions[i])
            self.acc_reward[i] += reward
            # is_action_valid is the fork's per-row invalid flag: rollout_loop lifts it into
            # batch.non_tensor_batch and apply_invalid_action_penalty (when enabled, PEN_LOCAL=1)
            # deducts the penalty on exactly that row. Always honest, so the ledger can tell
            # forfeit rows apart under either charging path.
            out_info = {"is_action_valid": not bool(info.get("forfeit")) and not bool(info.get("redundant_order")),
                        "anchor_obs": info.get("anchor") or f"noanchor:{i}",
                        "verb": info.get("verb")}
            if "unavailable_order_penalty" in info:
                out_info["unavailable_order_penalty"] = info["unavailable_order_penalty"]
            if done:
                rec = info["record"]
                # the visit identity on the record: export groups by it
                # (episode_group_uid) and done_key tells rollouts apart
                rec.setdefault("meta", {}).update(
                    global_step=self.meta[i].get("global_step"),
                    task_kind=self.meta[i].get("task_kind"),
                    difficulty=self.meta[i].get("difficulty", ""),
                    attempt=self.meta[i].get("attempt", 0),
                    run_generation=self.meta[i].get("run_generation", 0),
                    rollout_idx=i % self.group_n)
                self.write_record(rec)
                # 2026-09-11: the trainer-side flag for "this trajectory ended in a CORRECT
                # diagnosis" -- NOT `won` (which is also true for a caught mismatch and a correct
                # abstention) and not terminal > 0 (same). The actor uses it to report PPO clipping
                # on the tokens that carry the diagnosis reward (actor_metrics.success_clip_metrics).
                _mt = rec.get("metrics") or {}
                _dx_ok = (str(_mt.get("outcome") or "") == "final_diagnosis"
                          and float(_mt.get("dx_score") or 0.0) > 0.0)
                # 2026-09-11 (Amber, DX_ADV_SCALE / Patch 26): the trajectory whose A^E the trainer
                # may boost -- a diagnosis that scored FULL with the judge AND kept its full credit
                # path on the board (no text/waved voiding, no non-exempt blind cap; see
                # export_gigpo.dx_credit_branch), on a case that HAS an answer (an ook task's lucky
                # hit already earns the terminal; amplifying it would teach guessing on stripped
                # records). Terminal-row only; ray_trainer OR-s it over traj_uid (Patch 26).
                try:
                    _br = gx.dx_credit_branch(rec, gx.matrix_for_record(rec))
                except Exception as _e:                              # never let the flag stop a run
                    _br = f"error:{type(_e).__name__}"
                _dx_boost = (_br == "full"
                             and float(_mt.get("outcome_reward") or 0.0) >= 1.0
                             and str(self.meta[i].get("task_kind") or "") != "ook")
                out_info.update(won=bool(info["won"]),
                                dx_correct=bool(_dx_ok),
                                dx_boost=bool(_dx_boost),
                                dx_credit_branch=_br,
                                episode_record=rec)
                # group keys ride on every slim line so within-group and
                # prompt-group reward tables need no join against the full
                # records (collapse/hacking diagnosis, 2026-08-27)
                # the slim `reward` is the RECORD's return (terminal + step penalties), not the
                # trainer-facing accumulation: under PEN_LOCAL=1 the latter carries no penalty,
                # and curriculum mastery / rails / reward_health must keep reading the same
                # number they always did
                slim = dict(info["slim"], **self.meta[i],
                            reward=round(float(rec["metrics"].get("terminal_reward", 0.0) or 0.0)
                                         + float(rec["metrics"].get("step_reward_sum", 0.0) or 0.0), 4),
                            trainer_return=round(float(self.acc_reward[i]), 4),
                            rollout_idx=i % self.group_n,
                            episode_group_uid=gx.episode_group_uid(rec))
                if self.ingest_records:
                    with self._rec_lock:
                        with self.records_out.open("a", encoding="utf-8") as f:
                            f.write(json.dumps(slim) + "\n")
            return self._obs(req), float(reward), bool(done), out_info

        results = list(self.pool.map(_one, range(self.n)))
        obs = [r[0] for r in results]
        rewards = np.array([r[1] for r in results], dtype=np.float32)
        dones = np.array([r[2] for r in results], dtype=np.bool_)
        infos = [r[3] for r in results]
        return obs, rewards, dones, infos

    def attempt_for(self, step: int) -> int:
        """0-based retry index for one global_step: the k-th (re)generation of
        this step's batch (filter_groups regen). Records stamp it so export and
        the group uid tell retries apart (G4)."""
        c = self._attempts.get(step, 0)
        self._attempts[step] = c + 1
        return c

    def success_evaluator(self, total_infos=None, total_batch_list=None,
                          episode_rewards=None, episode_lengths=None,
                          **kw):
        """info['won'] of each env's LAST step. The fork's collector passes
        `total_infos` ENV-MAJOR (total_infos[env] = [per-step infos], built by
        `total_infos[i].append(infos[i])`); the stock manager shape is
        TIME-major (total_infos[step] = [per-env infos]). Accept both (G1):
        env-major iff the outer length is self.n."""
        won = np.zeros(self.n, dtype=np.float64)
        if not total_infos:
            return {"success_rate": won}
        env_major = len(total_infos) == self.n
        for i in range(self.n):
            if env_major:
                seq = total_infos[i]
            else:
                seq = [step[i] for step in total_infos if i < len(step)]
            last = [inf for inf in seq if isinstance(inf, dict) and "won" in inf]
            won[i] = float(last[-1]["won"]) if last else 0.0
        return {"success_rate": won}

    def abort_one(self, i: int, reason: str = "prompt_overflow") -> dict:
        """Patch 28 (2026-09-12): end episode i NOW, without an action. The collector calls this
        when it could not build the env's prompt (length over data.max_prompt_length under
        truncation=error, e.g. a gate turn with six composite plates): the session thread gets
        _ABORT (SpConsultSession.close), NO record is written (no terminal happened; the curriculum
        must not read the visit as evidence) and every later step() pads the env as done.
        Returns the identity the collector logs."""
        sess = self.sessions[i]
        if sess is not None and not sess._done:
            sess.close()
        self.aborted[int(i)] = str(reason)
        m = self.meta[i] if i < len(self.meta) else {}
        return {"reason": str(reason), "env": int(i),
                **{k: m.get(k) for k in ("pmcid", "task_kind", "global_step", "attempt", "difficulty")}}

    def close(self):
        for s in self.sessions:
            if s is not None:
                s.close()
        self.pool.shutdown(wait=False)

    # -- helpers ------------------------------------------------------------
    def visit_rewards(self, kw: dict) -> dict:
        """The terminal matrix for one task-visit: the run-family base
        (coverage_floor, overrides) + the row's scheduled r_ook - so the LIVE
        episode is priced by the same ramp the curriculum header reports."""
        return g.rewards_for_visit(self.rewards, kw)

    @staticmethod
    def _obs(req):
        if req is None:
            return {"text": "", "multi_modal": None}
        msgs = req["messages"][-1]["content"]
        if isinstance(msgs, str):
            return {"text": msgs, "multi_modal": None}
        text = "".join(p["text"] for p in msgs if p.get("type") == "text")
        imgs = [p for p in msgs if p.get("type") == "image_url"]
        return {"text": text, "multi_modal": imgs or None}


def won_for(term: float, outcome_kind: str, task_kind: str | None) -> bool:
    """Did the episode take the RIGHT action for its task (fork success signal)?
    Outcome-aware (G7): a correct dx or a caught mismatch (terminal > 0) wins; an
    out-of-knowledge abstention wins ONLY on an ook task; everything else loses.
    Takes the terminal scalar (not dx_score) because info['won'] is computed from
    the terminal the collector already has."""
    t = float(term or 0.0)
    if outcome_kind == "dx":
        return t > 0.0
    if outcome_kind in ("defer_mismatch", "defer_mismatch_claimed"):
        return t > 0.0
    if outcome_kind == "defer_ook":
        return task_kind == "ook"
    return False


def build_sp_consult_envs(seed: int, env_num: int, group_n: int,
                          is_train: bool, env_config):
    """Factory the fork's `make_envs` branch calls (see PATCHES.md)."""
    return SpConsultMultiThreadEnv(seed, env_num, group_n, is_train,
                                   env_config)
