# Latest Logs — LEAP-VO Experiments

All training, validation, and evaluation data for our 4 configurations:
- **v1+BCE**: CoTracker v1 backbone, binary cross entropy (baseline), eval checkpoint step 36,200
- **v3+BCE**: CoTracker v3 backbone, binary cross entropy, eval checkpoint step 36,200
- **v1+GCE**: CoTracker v1 backbone, generalized cross entropy (q=0.7), eval checkpoint step 32,200
- **v1+TrGCE**: CoTracker v1 backbone, truncated GCE (q=0.7, trunc=0.7), eval checkpoint step 32,200

## Folder Structure

```
latest_logs/
├── training_csv/          # Per-step training loss (all 55k steps)
│   ├── bce_training_losses.csv
│   ├── gce_training_losses.csv
│   └── trunc_gce_training_losses.csv
│
├── validation_csv/        # Per-checkpoint validation loss (stride=5, ~55 points)
│   ├── val_losses_bce.csv
│   ├── val_losses_gce.csv
│   └── val_losses_trunc_gce.csv
│
├── eval_logs_v1_bce/      # Full VO evaluation logs (v1+BCE, 5 runs × 29 scenes)
│   ├── sintel/            # 14 scenes
│   ├── shibuya/           # 7 scenes
│   ├── replica/           # 8 scenes
│   └── run_all.log
│
├── eval_logs_v3_bce/      # Full VO evaluation logs (v3+BCE, 5 runs × 29 scenes)
│   ├── sintel/
│   ├── shibuya/
│   ├── replica/
│   └── run_all.log
│
├── eval_logs_v1_gce/      # Full VO evaluation logs (v1+GCE, 5 runs × 29 scenes)
│   ├── sintel/
│   ├── shibuya/
│   └── replica/
│
├── eval_logs_v1_trunc_gce/ # Full VO evaluation logs (v1+TrGCE, 5 runs × 29 scenes)
│   ├── sintel/
│   ├── shibuya/
│   └── replica/
│
├── plots/                 # All generated figures (paper + supplementary)
│   ├── paper_training_val.pdf     # Training + validation loss, 4 curves (paper Figure 1)
│   ├── paper_training_val.png
│   ├── paper_ate_bars.pdf         # Per-scene ATE, all 4 configs (paper Figure 2)
│   ├── paper_ate_bars.png
│   ├── paper_failure_rates.pdf    # SVD failure rates (paper Figure 3)
│   ├── paper_failure_rates.png
│   ├── training_losses_all.png    # Training loss curves (3 v1 variants)
│   ├── training_gnorm_lr.png      # Gradient norm & LR schedule
│   ├── val_comparison_all.png     # Validation loss comparison
│   ├── train_vs_val_bce.png       # Overfitting detection: BCE
│   ├── train_vs_val_gce.png       # Overfitting detection: GCE
│   ├── train_vs_val_trunc_gce.png # Overfitting detection: Trunc GCE
│   ├── eval_ate_all_datasets.png  # ATE bars (Sintel + Shibuya)
│   └── eval_ate_replica.png       # ATE bars (Replica)
│
└── slurm_logs/            # SLURM stdout from training jobs on Sol
    ├── train_0_52110497.out           # BCE initial
    ├── train_1_52113477.out           # GCE initial
    ├── train_bce_resume_52115159.out  # BCE resume to 55k
    ├── train_trunc_gce_573_52115158.out      # Trunc GCE initial
    └── train_trunc_gce_resume_52117673.out   # Trunc GCE resume
```

## Key Results Summary (mean ± std across scenes, 5 runs per scene)

| Config | Sintel ATE (m) | Shibuya ATE (m) | Replica ATE (m) | Coverage | Failures |
|--------|---------------|-----------------|-----------------|----------|----------|
| v1+BCE | 0.158 ± 0.214 | 1.088 ± 0.212 | 1.114 ± 0.194 | 13/14, 4/7, 6/8 | 16-71% |
| v3+BCE | 0.356 ± 0.462 | 1.929 ± 0.816 | 1.306 ± 0.202 | 13/14, 6/7, 7/8 | varies |
| v1+GCE | **0.151 ± 0.167** | 1.337 ± 0.668 | 0.930 ± 0.266 | **14/14, 7/7, 8/8** | **0%** |
| v1+TrGCE | 0.229 ± 0.360 | **1.319 ± 0.508** | **0.904 ± 0.259** | **14/14, 7/7, 8/8** | **0%** |

### Per-Run Variability (mean ATE per run, range across 5 runs)

| Config | Sintel Range | Shibuya Range | Replica Range |
|--------|-------------|---------------|---------------|
| v1+BCE | [0.108, 0.186] | [0.674, 1.399] | [0.904, 1.109] |
| v3+BCE | [0.304, 0.381] | [1.905, 2.381] | [1.292, 1.365] |
| v1+GCE | [0.141, 0.169] | [1.169, 1.461] | [0.870, 0.967] |
| v1+TrGCE | **[0.229, 0.229]** | **[1.295, 1.345]** | **[0.877, 0.925]** |

v1+TrGCE shows the narrowest per-run ranges (most deterministic), while v1+BCE has the widest (most sensitive to stochastic keypoint sampling).

### Released Checkpoint Baseline (original authors)

| Dataset | ATE (m) | Coverage |
|---------|---------|----------|
| MPI Sintel | 0.033 ± 0.075 | 14/14 |
| TartanAir-Shibuya | 0.030 ± 0.020 | 7/7 |
| Replica | 0.165 ± 0.193 | 7/8 |

## Checkpoint Steps Used for Evaluation
- **v1+BCE**: step 36,200 (last stable before validation loss regressed)
- **v1+GCE**: step 32,200 (best validation loss)
- **v1+TrGCE**: step 32,200 (best validation loss)
- **v3+BCE**: from provided V3_eval_logs

## Notes
- All 5 runs complete for all 4 configs across all 3 datasets (29 scenes × 5 runs = 145 evaluations per config)
- Training was done on 2k Kubric sequences, 55k steps, 1x A100 GPU
- Eval uses Sim(3) Umeyama alignment, 5 runs per scene with stochastic keypoint sampling
- All raw per-scene, per-run ATE values are in `plot_paper_figures.py` (lines 28-173)
- GCE and TrGCE eval logs (including Run 5 for room0/room1/room2) are in eval_logs_v1_gce/ and eval_logs_v1_trunc_gce/
