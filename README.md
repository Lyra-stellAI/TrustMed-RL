# TrustMed-RL

<div align="center">

<a href="https://huggingface.co/datasets/Trustmed-RL/TrustMed-RL-Images"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Trustmed--RL%20Images-ffd21e?logo=huggingface&logoColor=black" alt="Trustmed-RL Images on Hugging Face"></a>

85,581 medical images (7.5 GB), including 49,791 annotated medical images from the 8,453 case reports used for train, val, and test

<a href="https://huggingface.co/datasets/Trustmed-RL/trustmed-medical-retrieval"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Trustmed--RL%20Medical%20Retrieval%20Corpus-ffd21e?logo=huggingface&logoColor=black" alt="Trustmed-RL Medical Retrieval Corpus on Hugging Face"></a>

29.2M-record PubMed + medical Wikipedia retrieval corpus with prebuilt BM25 and FAISS indexes

<sub>2,500-case test set, 23,161 SFT pairs and 4,438 RL training cases</sub>

</div>

Code and data for TrustMed-RL. The original environment in `src/` turns an open-access case report into a multi-turn
consultation: the doctor model takes a history from a simulated patient, orders tests, reads the figures
that come back, flags evidence that does not match what was ordered, searches the literature, and commits
to a diagnosis or abstains. Policies are trained with GiGPO / GRPO on Qwen3-VL-8B through verl-agent.

## GiGPO 2.0 training

The history × workup ablation runs four GiGPO policies sequentially on one Linux node with four NVIDIA B300 GPUs. Each starts from the same merged TrustMed seed-2 SFT checkpoint. The environment and curriculum use seed `20260815`. Each arm is configured for 256 updates with the same schedule, fixed doctor prompt, and v6 defining/major evidence reward. [Four-arm launcher and study design](ICLR_Submission/GiGPO_v2/README.md)

| Arm | History matching | Workup matching |
| --- | --- | --- |
| A | Exact fact set | v8 result counts |
| B | Exact, then ≥2/3 overlap | v8 result counts |
| C | Exact fact set | v9 ordered result IDs and remaining turns |
| D | Exact, then ≥2/3 overlap | v9 ordered result IDs and remaining turns |

On a fresh training host, set `SEED_IDX=2` when running the box setup. It selects `andyjoecn/TrustMed-SFT-seed2-Qwen3VL-8B` at revision `80ca62b2e5470baaa7d911710c36989424e5003d` and applies the trainer patches. The matrix also needs the prepared A4 patient pack at `A4_SOURCE` (including `a4_training/runtime`, `media` and `sources`), the local ontology database, a running retrieval service at `SEARCH_URL`, and credentials for the patient and judge services. Set `BOX_USD_PER_H` to the node's hourly price and `MAX_USD` to the per-arm budget. [Box setup](ICLR_Submission/GRPO/launch/bootstrap_box.sh) · [Seed-2 model files](https://huggingface.co/andyjoecn/TrustMed-SFT-seed2-Qwen3VL-8B/tree/80ca62b2e5470baaa7d911710c36989424e5003d)

From the patched verl-agent checkout, check the four configurations and then start the matrix with the same settings.

```bash
export PROJECT=/workspace/TrustMed-RL/ICLR_Submission
export SEED_IDX=2 NGPU=4 SFT_CKPT=/workspace/ckpts/sft8b_seed2
cd "${FORK_DIR:-/workspace/verl-agent}"
bash "$PROJECT/GiGPO_v2/anchor_ablation.sh" --check
bash "$PROJECT/GiGPO_v2/anchor_ablation.sh"
```

## Layout

```
data/
  sft/     SFT trajectories, 8 parquet shards, images embedded
  rl/      train.parquet, val.parquet, profiles.parquet
  test/    test.parquet, 2,500 cases
src/
  environment.py    consultation environment and rollout runner
  session.py        reset()/step() facade used by the trainer
  prompts.py        all prompt text
  rewards.py        scored trajectories -> GiGPO step records
  outcomes.py       outcome reward backfill
  curriculum.py     2D ScalingInter curriculum controller
  sft_export.py     trajectories -> SFT pairs
  judge/            LLM judge panel, ontology check, verdict fusion
  trainer/          verl-agent patches, curriculum sampler, env package
  tools/            offline advantage simulator, rollout probe
  taxonomy/         action-space taxonomy build
```

## Images

Figures, panel crops and panel groups for every case report in the corpus are on Hugging Face
(badge above); the 8,453 cases in `data/` are flagged `in_release`.
`image.parquet` has one row per image: the panel annotations, the PMC caption, and the id of the parent
figure. `materialize.py` from that repo recreates the directory trees the environment reads:

```bash
python materialize.py --repo . --out images
export TRUSTMED_IMAGES_DIR=images/figures TRUSTMED_PANEL_DIR=images/panels
```

## Retrieval corpus

Search runs against a local index, given the live NCBI API rate limiting issue. The corpus (PubMed title and abstract records,
NLM 2026 baseline with daily updates through 2026-07-30, plus medical Wikipedia) and its BM25 and FAISS
indexes are stored on Hugging Face (badge above). StatPearls and the MedQA textbooks are used under research-only
terms and are not included; the dataset card provides instruction on how to rebuild them.
