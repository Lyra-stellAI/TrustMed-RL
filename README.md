# TrustMed-RL GiGPO v2

Train the Qwen3-VL-8B doctor with GiGPO on the six-stage Sol/Terra clinical case collection. The matched seed-2 experiment crosses two history anchors with two workup anchors. The four arms use the same SFT checkpoint, cases, prompts, reward and training budget. [Training guide](ICLR_Submission/GiGPO_v2/README.md)

## Data

| Parquet split | Patients | Source articles | GPT-6.2 Sol | GPT-6.1 Terra | Evidence-scoring references |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training | 4,529 | 4,438 | 2,501 | 2,028 | 4,515 |
| Validation | 122 | 120 | 0 | 122 | 122 |
| Extended validation | 315 | 311 | 0 | 315 | 315 |

Each patient belongs to one split. All patients from a source article stay together. The split Parquets contain a patient ID, source PMCID, extractor model and extraction run, task kind, six-stage chart, and the prepared inputs used by the trainer. Each of the six fields inside `profile.Case_Profile` contains JSON text so that its original clinical fields and evidence IDs survive the conversion. Gold answers and the separate scoring references support evaluation. [Data and checksums](data/rl)

```python
import json
import pyarrow.parquet as pq

columns = ["case_id", "source_pmcid", "model", "profile"]
row = next(pq.ParquetFile("data/rl/train.parquet").iter_batches(batch_size=1, columns=columns)).to_pylist()[0]
history = json.loads(row["profile"]["Case_Profile"]["OSCE_Examination"])
```

`key_evidence.parquet` contains a patient-matched `reference_v7` column for fresh training and the original `reference` column for v6 replay. The v7 bank binds evidence to the doctor’s inventory through every substage of `5_Etiology_Dx`. Coverage uses defining and major evidence first, then verified supportive evidence, then the original image-report measure. Fourteen training patients have no matched reference. `panel_assets.parquet` maps image panels. The media Parquets contain the bytes, source paths and SHA-256 checksums of 26,103 clinical assets. Only the media shards use Git LFS.

The A4 inventory audit found 1,329 training patients with both defining and major findings, 69 with defining only, and 637 with major only. Coverage is `0.75 D + 0.25 √M`, `D`, and `√M` respectively. A tier is missing only if the doctor has no way to obtain it. Of the remaining patients, 494 use supportive coverage, 1,851 use image reports and 149 retain the diagnosis grade. To check the coverage routes across all three splits after setup, run `python "$GRPO_HOME/tools/audit_evidence_coverage.py" /workspace/TrustMed-RL/data/rl`.

## Prepare and run

```bash
git lfs install
git clone https://github.com/Lyra-stellAI/TrustMed-RL.git /workspace/TrustMed-RL
cd /workspace/TrustMed-RL
git lfs pull
export GRPO_HOME="$PWD/ICLR_Submission/GiGPO_v2"
SEED_IDX=2 bash "$GRPO_HOME/launch/bootstrap_box.sh"
```

The Linux bootstrap prepares the pinned verl-agent fork, seed-2 SFT weights, diagnosis ontology and four-source retrieval service dependencies. Configure access to the model and retrieval services, start the search service, and set the machine rate and per-arm budget as described in the training guide. The first preflight reconstructs the trainer inputs in a checksum-verified cache. Set `GIGPO_V2_CACHE_DIR` to choose its location. The same cache serves all four arms.

```bash
cd /workspace/verl-agent
bash "$GRPO_HOME/anchor_ablation.sh" --check
bash "$GRPO_HOME/anchor_ablation.sh"
```

The matrix uses 4 GPUs, seed-2 SFT, master seed `20260815`, learning rate `1e-6`, and 16 tasks with 9 rollouts per task. The simulated patient uses `gpt-6-luna`. The workup menu contains 82 test categories and 21 physical-examination categories, with up to three categories per action. [Matched launch configuration](ICLR_Submission/GiGPO_v2/anchor_ablation.sh)

All four arms use self-adaptive prompts during training and validation. Check that each arm prints `environment=gigpo_v2_adaptive`. After two consecutive workup orders return only `Tool unavailable.` and no images, the next workup prompt reminds the doctor to review the information collected so far. The three-category limit stays the same. New matrix runs use the prefix `gigpo_v2_anchor_2x2_adaptive_`.

Each arm sets `DX_ADV_SCALE=1.2` for eligible positive episode advantages on full-credit diagnoses. The step-advantage weight stays at `STEP_ADV_W=1.0`. The scale is applied after normalization and leaves the terminal reward unchanged.
