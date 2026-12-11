# Source after setting SEED_IDX. These are the original TrustMed-RL pipeline seeds.
case "${SEED_IDX:=1}" in
  1) export MASTER_SEED=20260814 ;;
  2) export MASTER_SEED=20260815 ;;
  3) export MASTER_SEED=20260816 ;;
  *) echo "SEED_IDX must be 1, 2 or 3" >&2; return 2 ;;
esac
export SEED_IDX
