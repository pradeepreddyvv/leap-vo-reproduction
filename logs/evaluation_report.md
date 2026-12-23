# LEAP-VO Evaluation Report

**Generated**: 2026-04-01 14:50:38
**Cluster**: ASU Sol (NVIDIA A100)

**Scenes completed**: 29 / 29

---

## MPI Sintel (14/14 scenes)

| Scene | ATE (m) | RPE Trans (m) | RPE Rot (deg) |
|-------|---------|---------------|---------------|
| sintel-alley_2 | 0.00181 | 0.00110 | 0.04199 |
| sintel-ambush_4 | 0.01551 | 0.00762 | 0.09236 |
| sintel-ambush_5 | 0.00431 | 0.00290 | 0.23029 |
| sintel-ambush_6 | 0.05364 | 0.04317 | 1.01896 |
| sintel-cave_2 | 0.02344 | 0.01376 | 0.03411 |
| sintel-cave_4 | 0.05305 | 0.01758 | 0.12192 |
| sintel-market_2 | 0.00600 | 0.01197 | 0.01924 |
| sintel-market_5 | 0.01060 | 0.00713 | 0.02091 |
| sintel-market_6 | 0.01992 | 0.00801 | 0.04377 |
| sintel-shaman_3 | 0.00170 | 0.00047 | 0.03681 |
| sintel-sleeping_1 | 0.00097 | 0.00048 | 0.03482 |
| sintel-sleeping_2 | 0.00115 | 0.00115 | 0.02493 |
| sintel-temple_2 | 0.01017 | 0.00941 | 0.04234 |
| sintel-temple_3 | 0.29293 | 0.10354 | 0.09700 |
| **Average** | **0.03537** | **0.01631** | **0.13282** |


## Replica (8/8 scenes)

| Scene | ATE (m) | RPE Trans (m) | RPE Rot (deg) |
|-------|---------|---------------|---------------|
| replica-office0 | 0.83257 | 0.00928 | 0.40597 |
| replica-office1 | 0.41055 | 0.00591 | 0.31799 |
| replica-office2 | 1.17564 | 0.01164 | 0.44594 |
| replica-office3 | 1.13920 | 0.01488 | 0.33874 |
| replica-office4 | 1.24346 | 0.01270 | 0.40976 |
| replica-room0 | 0.90045 | 0.01436 | 0.30059 |
| replica-room1 | 0.90000 | 0.00878 | 0.50300 |
| replica-room2 | 0.89060 | 0.01420 | 0.56344 |
| **Average** | **0.93656** | **0.01147** | **0.41068** |


## TartanAir Shibuya (7/7 scenes)

| Scene | ATE (m) | RPE Trans (m) | RPE Rot (deg) |
|-------|---------|---------------|---------------|
| shibuya-Standing01 | 0.00787 | 0.00576 | 0.02850 |
| shibuya-Standing02 | 0.01864 | 0.01027 | 0.18856 |
| shibuya-RoadCrossing03 | 0.03998 | 0.01048 | 0.01675 |
| shibuya-RoadCrossing04 | 0.03163 | 0.00683 | 0.01780 |
| shibuya-RoadCrossing05 | 0.01123 | 0.00853 | 0.46260 |
| shibuya-RoadCrossing06 | 0.06951 | 0.01205 | 0.01965 |
| shibuya-RoadCrossing07 | 0.02482 | 0.00874 | 0.02202 |
| **Average** | **0.02910** | **0.00895** | **0.10798** |

---

## Summary

| Dataset | Scenes | Avg ATE (m) | Avg RPE Trans (m) | Avg RPE Rot (deg) |
|---------|--------|-------------|--------------------|--------------------|
| MPI Sintel | 14/14 | 0.03537 | 0.01631 | 0.13282 |
| Replica | 8/8 | 0.93656 | 0.01147 | 0.41068 |
| TartanAir Shibuya | 7/7 | 0.02910 | 0.00895 | 0.10798 |

---

## Output Files

Each scene produces:
- `leapvo_traj.txt` — Predicted trajectory (TUM format)
- `traj_plot.pdf` — Trajectory visualization
- `eval_metrics.txt` — Detailed metrics (APE, RPE with stats)
