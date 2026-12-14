# Sourced after GRPO_HOME and the run directory are known, before pool defaults.
# Older checkpoints have no CASE_ENVIRONMENT field and replay the flat reader.
case_knobs=""
if [[ -n "${RUN_DIR:-}" ]]; then case_knobs="$RUN_DIR/launch_knobs.json"; fi
if [[ ! -f "$case_knobs" && -n "${RESUME_FROM:-}" ]]; then
  case_knobs="$(dirname "$(dirname "$RESUME_FROM")")/launch_knobs.json"
  if [[ ! -f "$case_knobs" ]]; then
    case_knobs="$(python3 -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().parents[1] / "launch_knobs.json")' "$RESUME_FROM")"
  fi
fi
if [[ -f "$case_knobs" ]]; then
  saved_settings="$(python3 - "$case_knobs" <<'PY'
import json, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    saved = json.load(stream)
fields = (saved.get("CASE_ENVIRONMENT") or "legacy", saved.get("PATIENT_MODEL") or "gpt-4.1-mini",
          str(saved.get("MAX_ITEMS_PER_ACTION") or "2"), str(saved.get("PENALIZE_UNAVAILABLE_ORDERS") or "0"))
sys.stdout.write("\t".join(fields))
PY
)" || return 1
  IFS=$'\t' read -r saved_case_env saved_patient saved_cap saved_unavailable_orders <<< "$saved_settings"
  if [[ -n "${CASE_ENVIRONMENT:-}" && "$CASE_ENVIRONMENT" != "$saved_case_env" ]]; then
    echo "FATAL $case_knobs records CASE_ENVIRONMENT=$saved_case_env, requested $CASE_ENVIRONMENT" >&2
    return 1
  fi
  CASE_ENVIRONMENT="$saved_case_env"
  PATIENT_MODEL="${PATIENT_MODEL:-$saved_patient}"
  MAX_ITEMS_PER_ACTION="${MAX_ITEMS_PER_ACTION:-$saved_cap}"
elif [[ -z "${CASE_ENVIRONMENT:-}" ]]; then
  if [[ "${INTEGRITY_CHECK:-0}" == 1 || -n "${RESUME_FROM:-}" ]]; then CASE_ENVIRONMENT=legacy; else CASE_ENVIRONMENT=testset_a4; fi
fi
export CASE_ENVIRONMENT
export PATIENT_MODEL="${PATIENT_MODEL:-gpt-6-luna}" MAX_ITEMS_PER_ACTION="${MAX_ITEMS_PER_ACTION:-3}"
case "$CASE_ENVIRONMENT" in
  legacy) ;;
  testset_a4|gigpo_v2_fixed|gigpo_v2_adaptive)
    [[ "${INTEGRITY_CHECK:-0}" == 0 ]] || { echo "FATAL A4 requires INTEGRITY_CHECK=0" >&2; return 1; }
    # The doctor searches every database: PubMed, StatPearls, the textbooks and Wikipedia. run_rl.sh refuses a
    # search server whose /health differs from this contract. SEARCH_CONTRACT names another contract file.
    export SEARCH_CONTRACT="${SEARCH_CONTRACT:-$GRPO_HOME/search/search_contract_4src.json}"
    if [[ -f "$case_knobs" ]]; then
      saved_a4_paths="$(python3 - "$case_knobs" <<'PY'
import json, shlex, sys
with open(sys.argv[1], encoding="utf-8") as stream:
    saved = json.load(stream)
for key in ("A4_SOURCE", "A4_DATA", "A4_HOME", "A4_CATALOG", "PROFILES", "IMAGES_DIR",
            "PANEL_ASSETS", "PANEL_ASSETS_DIR", "PACK_MANIFEST", "REQUIRED_TEST_RUBRICS", "SCHEDULE", "KEY_EVIDENCE_VERSION", "KEY_EVIDENCE_RHO"):
    if saved.get(key) not in (None, ""):
        print('if [[ -z "${%s:-}" ]]; then export %s=%s; fi' % (key, key, shlex.quote(str(saved[key]))))
PY
)" || return 1
      eval "$saved_a4_paths"
    fi
    export PANEL_POLICY="${PANEL_POLICY:-crops_only}"
    [[ "$PANEL_POLICY" == crops_only ]] || { echo "FATAL A4 serves the test-set crops_only image policy" >&2; return 1; }
    release_root="$(cd -P "$GRPO_HOME" && pwd)/../../data/rl"
    export A4_SOURCE="${A4_SOURCE:-$release_root}"
    if [[ -f "$A4_SOURCE/train.parquet" ]]; then
      A4_SOURCE="$(python3 "$GRPO_HOME/tools/materialize_parquet.py" "$A4_SOURCE")" || return 1
      export A4_SOURCE
    elif [[ -f "$A4_SOURCE/.complete" && -f "$release_root/train.parquet" &&
            ( ! -f "$A4_SOURCE/rl_train_cases.jsonl" || ! -f "$A4_SOURCE/validation/rl_val_cases.jsonl" ||
              ! -f "$A4_SOURCE/validation/rl_val_extended_cases.jsonl" ) ]]; then
      if [[ "$(cat "$A4_SOURCE/.complete")" == "$(sha256sum "$release_root/manifest.json" | cut -d' ' -f1)" ]]; then
        A4_SOURCE="$(python3 "$GRPO_HOME/tools/materialize_parquet.py" "$release_root" --cache-dir "$(dirname "$A4_SOURCE")")" || return 1
        export A4_SOURCE
      fi
    fi
    export A4_DATA="${A4_DATA:-$A4_SOURCE/a4_training}"
    if [[ ! -f "$A4_DATA/manifest.json" ]]; then
      echo "Missing GiGPO v2 data at $A4_SOURCE. Check out data/rl and fetch its Git LFS objects." >&2
      return 1
    fi
    export A4_HOME="${A4_HOME:-$A4_DATA/runtime}"
    if [[ -f "$case_knobs" ]]; then
      saved_reward="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("KEY_EVIDENCE_VERSION") or 6)' "$case_knobs")" || return 1
      [[ "${KEY_EVIDENCE_VERSION:-$saved_reward}" == "$saved_reward" ]] || { echo "Reward version differs from $case_knobs" >&2; return 1; }
      KEY_EVIDENCE_VERSION="$saved_reward"
    fi
    export KEY_EVIDENCE_VERSION="${KEY_EVIDENCE_VERSION:-7}" KEY_EVIDENCE_RHO="${KEY_EVIDENCE_RHO:-0.10}"
    case "$KEY_EVIDENCE_VERSION" in
      7) evidence_file=key_evidence_v7.jsonl; manifest_file=manifest_v7.json ;;
      6) evidence_file=key_evidence.jsonl; manifest_file=manifest.json ;;
      *) echo "A4 requires key evidence reward v6 or v7" >&2; return 1 ;;
    esac
    export REQUIRED_TEST_RUBRICS="${REQUIRED_TEST_RUBRICS:-$A4_DATA/$evidence_file}"
    export PACK_MANIFEST="${PACK_MANIFEST:-$A4_DATA/$manifest_file}"
    export SCHEDULE="${SCHEDULE:-$GRPO_HOME/data/schedule_full256_v${KEY_EVIDENCE_VERSION}${GIGPO_V2_SCHEDULE_SUFFIX:-}.json}"
    export A4_CATALOG="${A4_CATALOG:-$A4_DATA/catalog.json}"
    export PROFILES="${PROFILES:-$A4_DATA/profiles.jsonl}"
    export POOL="${POOL:-$A4_DATA/train.jsonl}"
    export VAL_POOL="${VAL_POOL:-$A4_DATA/val.jsonl}"
    if [[ "${VAL_ONLY:-0}" != 1 ]]; then export VAL_POOL_B="${VAL_POOL_B:-$A4_DATA/val_extended.jsonl}"; fi
    a4_media_root="$A4_SOURCE/media"
    if [[ ! -d "$a4_media_root" && -f "$A4_SOURCE/media_archive.json" && ( -z "${IMAGES_DIR:-}" || -z "${PANEL_ASSETS_DIR:-}" ) ]]; then
      a4_media_root="$(python3 "$A4_SOURCE/release_media.py" root "$A4_SOURCE")" || return 1
    fi
    export IMAGES_DIR="${IMAGES_DIR:-$a4_media_root}"
    export PANEL_ASSETS="${PANEL_ASSETS:-$A4_SOURCE/sources/panel_assets.parquet}"
    export PANEL_ASSETS_DIR="${PANEL_ASSETS_DIR:-$a4_media_root}"
    if [[ "$CASE_ENVIRONMENT" == gigpo_v2_* ]]; then
      if [[ -f "$case_knobs" ]]; then
        if [[ "${PENALIZE_UNAVAILABLE_ORDERS:-$saved_unavailable_orders}" != "$saved_unavailable_orders" ]]; then
          echo "PENALIZE_UNAVAILABLE_ORDERS differs from $case_knobs" >&2; return 1
        fi
        PENALIZE_UNAVAILABLE_ORDERS="$saved_unavailable_orders"
      fi
      export PENALIZE_UNAVAILABLE_ORDERS="${PENALIZE_UNAVAILABLE_ORDERS:-1}"
      case "$PENALIZE_UNAVAILABLE_ORDERS" in
        0|1) ;;
        *) echo "PENALIZE_UNAVAILABLE_ORDERS must be 0 or 1" >&2; return 1 ;;
      esac
      v2_sha="$(python3 - "$GRPO_HOME/../GiGPO_v2/policy.py" "$case_knobs" <<'PY'
import json
import os
from pathlib import Path
import sys
policy, stamp = map(Path, sys.argv[1:])
sys.path.insert(0, str(policy.parent))
from policy import implementation_sha
digest = implementation_sha()
expected = os.environ.get("GIGPO_V2_POLICY_SHA")
if stamp.is_file():
    expected = json.loads(stamp.read_text(encoding="utf-8"))["GIGPO_V2_POLICY_SHA"]
if expected and expected != digest:
    sys.exit("GiGPO 2.0 prompt implementation differs from the recorded training contract")
print(digest)
PY
)" || return 1
      export GIGPO_V2_POLICY_SHA="$v2_sha"
    fi
    ;;
  *) echo "FATAL Unknown CASE_ENVIRONMENT=$CASE_ENVIRONMENT" >&2; return 1 ;;
esac
