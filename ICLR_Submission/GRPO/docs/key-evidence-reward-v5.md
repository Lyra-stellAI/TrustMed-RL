# TrustMed-RL reward system (v5)

Historical GRPO and GiGPO runs using v5 share the terminal reward below. On a case with obtainable key evidence, a fully correct diagnosis earns **0.90** if the model misses every defining and major finding. Evidence can raise that score to **1.00**. When both tiers are available, majors alone can add at most **0.025**, leaving at least **0.075 of the 0.10 evidence bonus** tied to defining findings. Version 5 runs with `INTEGRITY_CHECK=0`. [Current reward](key-evidence-reward.md)

## Diagnosis reward

Let $S$ be the base score for the submitted diagnosis on either an answerable or an out-of-knowledge case. The default judge compares the diagnosis with the reference disease and awards full credit at a fused score of **0.85** or higher. If a scorer supplies partial credit, the same coverage multiplier applies to that positive score. [Diagnosis scorer](../core/live_panel.py)

Count the distinct, obtainable **defining** ($D$) and **major** ($M$) findings for this patient. Let $d$ and $m$ be the respective counts actually delivered to the model by the time it answers. A patient statement or returned test result can supply a finding. Ordering a test earns credit only when the finding is delivered. Multiple sources for one `evidence_id` count once, and one report can supply several distinct findings. Only these two tiers of prediagnostic evidence enter the calculation. [Evidence scorer](../core/key_evidence.py)

When $M>0$, the fraction of majors obtained is $p=m/M$. The major tier earns up to one unit of coverage credit on a normalized exponential curve. Each defining finding earns 15 units.

$$
G(p)=\frac{1-16^{-p}}{1-16^{-1}},\qquad
C=\frac{15d+G(p)}{15D+1},\qquad
R_{\mathrm{dx}}=S\left(0.90+0.10\sqrt{C}\right).
$$

| Evidence available for this patient | Scoring rule |
| --- | --- |
| Defining and major | Use the formula above. With every major and zero defining findings, $C=1/(15D+1)$. |
| Defining only | Use $C=d/D$. |
| Major only | Use $C=G(m/M)$. |
| Neither tier is obtainable, or the case has no reference | Use $R_{\mathrm{dx}}=S$. |

For $S=1$ on a case with obtainable evidence, the terminal reward is exactly 0.90 only when $d=m=0$. Any observed finding raises it above 0.90. In a mixed case, majors alone earn at most $0.10/\sqrt{16}=0.025$ above the floor. The bound is reached when the case has one obtainable defining finding.

## Worked example with 20 major findings

Assume one obtainable defining finding, 20 obtainable majors, and a fully correct diagnosis. The major curve depends on the fraction obtained, so 10 of 20 majors earn the same major credit as 5 of 10.

| Majors obtained | Major credit $G(p)$ | Terminal reward if defining missed | Terminal reward if defining obtained |
| --- | ---: | ---: | ---: |
| 0/20 (0%) | 0.0% | 0.90000 | 0.99682 |
| 4/20 (20%) | 45.4% | 0.91685 | 0.99828 |
| 10/20 (50%) | 80.0% | 0.92236 | 0.99937 |
| 16/20 (80%) | 95.1% | 0.92437 | 0.99985 |
| 18/20 (90%) | 97.9% | 0.92473 | 0.99993 |
| 20/20 (100%) | 100.0% | 0.92500 | 1.00000 |

Moving from **20% to 50%** adds **34.6 percentage points** of major credit. Moving from **80% to 90%** adds **2.8 points**. If the defining finding is already in hand, those gains add about **0.00109** and **0.00009** to the terminal reward, respectively.

## Other outcomes and action penalties

| Outcome | Default terminal reward |
| --- | ---: |
| Wrong diagnosis after at least one workup turn | 0.00 |
| Wrong diagnosis with zero workup turns | −0.05 |
| Out-of-knowledge abstention on a genuine out-of-knowledge case | Scheduled `r_ook` for that visit |
| Out-of-knowledge abstention on an answerable case | −0.05 |
| Format failure requiring the environment to supply the terminal action | −0.10 |

The standard 256-step schedule ramps `r_ook` from 0.15 to 0.45 over approximately the first third of training. With the default `PEN_LOCAL=1`, a forfeited action incurs a 0.01 deduction on that action’s training signal. The table gives terminal scores before action-local deductions. [Terminal scoring](../core/export_gigpo.py) · [256-step schedule](../data/schedule_full256_v6.json)

## Training and replay

To reproduce v5, load `data/key_evidence_rl_train.jsonl` and set `KEY_EVIDENCE_VERSION=5`. Each scored episode stores the observed and obtainable counts for both tiers in `metrics.key_evidence`. The reward matrix records the scoring version and the rubric’s SHA-256 digest. Replay recomputes coverage from the counts using the selected version. [Training launcher](../launch/run_rl.sh) · [Training configuration](../launch/train_config.env)
