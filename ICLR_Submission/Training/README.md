# Training

Training data for the TrustMed-RL agent (SFT cold-start + GiGPO RL), kept
outside the code repos. Layout mirrors the open-source release structure.

```
Training/
├── SFT/   cold-start candidate pool (cases.parquet catalog + inspectable
│          rows) and, later, the ~2,000 verified teacher episodes in
│          sp_consult/v3 format (75% answer / 25% abstain: mismatch
│          [anatomy, modality, laterality, patient-identity] + OOK)
└── RL/    the 8,000+ GiGPO task pool (pmcid-disjoint from SFT): hard
           sweet-spot (1<=a1_pass<=4), remaining solvable hard, medium,
           easy calibration slice, defer/OOK tasks, corruption-seeded
           variants — manifest lands after case selection + A1 rerun
```

Split discipline: eval holdout (499 cases, flagged in SFT/cases.parquet)
∩ SFT = ∅; SFT ∩ RL = ∅ by pmcid. Composition matrix, quotas, and
literature grounding (GiGPO 2505.10978, AgentGym-RL 2509.08755, ReTool
2504.11536, MedAgentGym 2506.04405, TruthRL 2509.25760): see SFT/README.md
and the approved plan.
