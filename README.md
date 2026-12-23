# LEAP-VO: Long-term Effective Any Point Tracking for Visual Odometry

**Course**: CSE 598 — Perception in Robotics (ASU, Spring 2026)  
**Team 13**: Venkata Pradeep Reddy Venuthurla, Jnana Venkata Subhash Boyapati  
**Paper**: [LEAP-VO (CVPR 2024)](https://arxiv.org/abs/2401.01887)  
**Original Repo**: [wrchen530/leapvo](https://github.com/wrchen530/leapvo)  
**Cluster**: ASU Sol (SLURM) — NVIDIA A100 GPU

---

## At a glance

1. **Reproduction:** ran the authors' released weights across 29 scenes on 3 datasets. On TartanAir-Shibuya the mean trajectory error was **0.0291 m vs the paper's 0.0290 m**.
2. **Bug fixes:** fixed 5 evaluation-blocking bugs in the original code (Slurm imports, an undefined variable, frame ordering, depth/RGB mixing, buffer overflow on long sequences). Details are below.
3. **Loss study (from-scratch training):** the visibility and dynamic heads use plain BCE on noisy labels. We trained LEAP-VO from scratch with noise-robust **GCE** and **truncated GCE** losses on those heads.
   - With BCE, **86 of 145** evaluation runs (29 scenes × 5 runs) aligned, and 6 scenes failed.
   - With GCE or truncated GCE, **145 of 145** runs aligned, recovering all 6 failed scenes. Mean trajectory error was mixed across datasets; see the final report.
   - From-scratch models do not match the released weights' accuracy; the 0.0291 m figure uses the authors' weights.

The final report is in [`report/`](report/).

**Who did what:** Pradeep: ASU Sol environment and Slurm pipeline, the evaluation reproduction and its bug fixes, loss integration and the long training runs. Jnana: the base from-scratch training script ([JnanaVSB/LeapVO_Training_Script](https://github.com/JnanaVSB/LeapVO_Training_Script)), dataset preparation, and evaluation analysis and plotting.

---

## Project Overview

This project **reproduces and evaluates** LEAP-VO, a visual odometry system from CVPR 2024. We ran the full evaluation pipeline across **29 scenes on 3 datasets** and compared against the paper's reported numbers.

### What is Visual Odometry?

Visual Odometry (VO) estimates how a camera moves through space by analyzing video frames. It is used in robotics, autonomous driving, and AR/VR. The core idea: track points across frames, use geometry to compute how the camera moved.

### Why LEAP-VO is Different

Most VO methods compare only **2 frames at a time**, which causes failures when:
- Objects get **occluded** (hidden behind something)
- **Dynamic objects** (people, cars) move in the scene
- The scene has **low-texture areas** (blank walls)

LEAP-VO solves these by:
1. **Long-term tracking**: Tracks points across many frames (not just pairs)
2. **Anchor-based dynamic estimation**: Compares point motions to "anchor" reference points to identify what's moving vs. static
3. **Confidence scoring**: Each tracked point gets a reliability score — unreliable/dynamic points are filtered out before pose estimation

### Architecture

```
Input: RGB Video Frames + Camera Calibration
              |
              v
    +-----------------------+
    |   LEAP Point Tracker  |  Tracks sparse points over long temporal windows
    |   (Neural Network)    |  Uses visual + inter-track + temporal cues
    +-----------------------+
              |
              v
    +-----------------------+
    |  Confidence Filtering |  Assigns per-point probability scores
    |  + Dynamic Detection  |  Filters out moving objects & unreliable tracks
    +-----------------------+
              |
              v
    +-----------------------+
    |   Bundle Adjustment   |  Jointly optimizes camera poses + 3D structure
    |   (SLAM Backend)      |  Using only high-confidence static points
    +-----------------------+
              |
              v
Output: Camera Trajectory (6-DoF poses over time)
```

---

## Input and Output

### Inputs

| Input | Format | Description | Example |
|-------|--------|-------------|---------|
| **RGB video frames** | Directory of `.png`/`.jpg` images | Sequential frames from a camera | `data/training/final/market_5/` |
| **Camera calibration** | `calib.txt` (fx fy cx cy) | Focal length and principal point | `calibs/replica.txt` |
| **Model weights** | `leap_kernel.pth` (~300MB) | Pre-trained LEAP neural network | `weights/leap_kernel.pth` |
| **Config file** | `.yaml` (Hydra) | Hyperparameters for SLAM + model | `configs/sintel.yaml` |
| **Ground-truth trajectory** (optional) | TUM / Sintel / TartanAir format | Known camera poses for evaluation | `data/training/camdata_left/market_5/` |

### Outputs

| Output | Format | Description |
|--------|--------|-------------|
| **Predicted trajectory** | `leapvo_traj.txt` (TUM format: `timestamp tx ty tz qx qy qz qw`) | Estimated 6-DoF camera poses |
| **Trajectory plot** | `traj_plot.pdf` | Visual comparison: predicted vs ground-truth path |
| **Evaluation metrics** | `eval_metrics.txt` | Per-scene ATE, RPE translation, RPE rotation |
| **Error summary** | `error_sum.txt` | One-line-per-scene aggregated results |
| **Evaluation report** | `evaluation_report.md` | Auto-generated markdown report with all results |

### Key Metrics Explained

| Metric | What It Measures | Intuition |
|--------|-----------------|-----------|
| **ATE (RMSE)** | Absolute Trajectory Error — global drift in meters | "How far off is the entire estimated path from the true path?" |
| **RPE Translation** | Relative Pose Error — per-frame translation accuracy (m) | "How accurate is each individual step?" |
| **RPE Rotation** | Relative Pose Error — per-frame rotation accuracy (deg) | "How accurate is each individual turn?" |

ATE captures **global consistency** (drift), while RPE captures **local accuracy** (per-step precision). A system can have low RPE but high ATE if small errors accumulate over time.

---

## Evaluation Results (29/29 Scenes Complete)

### Summary

| Dataset | Scenes | Avg ATE (m) | Avg RPE Trans (m) | Avg RPE Rot (deg) |
|---------|--------|-------------|--------------------|--------------------|
| **MPI Sintel** | 14/14 | 0.035 | 0.016 | 0.133 |
| **Replica** | 8/8 | 0.937 | 0.011 | 0.411 |
| **TartanAir Shibuya** | 7/7 | 0.029 | 0.009 | 0.108 |

### MPI Sintel (14 dynamic synthetic scenes)

| Scene | ATE (m) | RPE Trans (m) | RPE Rot (deg) | Notes |
|-------|---------|---------------|---------------|-------|
| alley_2 | 0.00181 | 0.00110 | 0.04199 | Simple corridor |
| ambush_4 | 0.01551 | 0.00762 | 0.09236 | Dynamic characters |
| ambush_5 | 0.00431 | 0.00290 | 0.23029 | Dynamic characters |
| **ambush_6** | **0.05364** | **0.04317** | **1.01896** | **Hardest — heavy dynamics** |
| cave_2 | 0.02344 | 0.01376 | 0.03411 | Dark environment |
| cave_4 | 0.05305 | 0.01758 | 0.12192 | Dark environment |
| market_2 | 0.00600 | 0.01197 | 0.01924 | Crowded scene |
| market_5 | 0.01060 | 0.00713 | 0.02091 | Crowded scene |
| market_6 | 0.01992 | 0.00801 | 0.04377 | Crowded scene |
| shaman_3 | 0.00170 | 0.00047 | 0.03681 | Minimal dynamics |
| sleeping_1 | 0.00097 | 0.00048 | 0.03482 | Near-static |
| sleeping_2 | 0.00115 | 0.00115 | 0.02493 | Near-static |
| temple_2 | 0.01017 | 0.00941 | 0.04234 | Moderate dynamics |
| **temple_3** | **0.29293** | **0.10354** | **0.09700** | **Worst — extreme motion** |
| **Average** | **0.03537** | **0.01631** | **0.13282** | |

### Replica (8 indoor 3D-scanned scenes)

| Scene | ATE (m) | RPE Trans (m) | RPE Rot (deg) |
|-------|---------|---------------|---------------|
| office0 | 0.833 | 0.009 | 0.406 |
| office1 | 0.411 | 0.006 | 0.318 |
| office2 | 1.176 | 0.012 | 0.446 |
| office3 | 1.139 | 0.015 | 0.339 |
| office4 | 1.243 | 0.013 | 0.410 |
| room0 | 0.900 | 0.014 | 0.301 |
| room1 | 0.900 | 0.009 | 0.503 |
| room2 | 0.891 | 0.014 | 0.563 |
| **Average** | **0.937** | **0.011** | **0.411** |

### TartanAir Shibuya (7 outdoor simulated scenes with pedestrians)

| Scene | ATE (m) | RPE Trans (m) | RPE Rot (deg) |
|-------|---------|---------------|---------------|
| Standing01 | 0.008 | 0.006 | 0.029 |
| Standing02 | 0.019 | 0.010 | 0.189 |
| RoadCrossing03 | 0.040 | 0.010 | 0.017 |
| RoadCrossing04 | 0.032 | 0.007 | 0.018 |
| RoadCrossing05 | 0.011 | 0.009 | 0.463 |
| RoadCrossing06 | 0.070 | 0.012 | 0.020 |
| RoadCrossing07 | 0.025 | 0.009 | 0.022 |
| **Average** | **0.029** | **0.009** | **0.108** |

---

## Comparison with Paper's Reported Results

### TartanAir Shibuya — Near-Perfect Reproduction

| Scene | Paper ATE (m) | Our ATE (m) | Match? |
|-------|---------------|-------------|--------|
| Standing01 | 0.0081 | 0.0079 | Exact |
| Standing02 | 0.0185 | 0.0186 | Exact |
| RoadCrossing03 | 0.0399 | 0.0400 | Exact |
| RoadCrossing04 | 0.0317 | 0.0316 | Exact |
| RoadCrossing05 | 0.0113 | 0.0112 | Exact |
| RoadCrossing06 | 0.0689 | 0.0695 | Exact |
| RoadCrossing07 | 0.0246 | 0.0248 | Exact |
| **Average** | **0.0290** | **0.0291** | **Exact** |

All 7 scenes match to the 3rd-4th decimal place. This confirms the reproduction is correct.

### MPI Sintel — ATE Matches, RPE Methodology Differs

| Metric | Paper | Ours | Notes |
|--------|-------|------|-------|
| ATE (m) | 0.037 | 0.035 | Matches well |
| RPE Trans (m) | 0.055 | 0.016 | Methodology difference (see below) |
| RPE Rot (deg) | 1.263 | 0.133 | Methodology difference (see below) |

The ATE matches closely. The RPE difference is due to **evaluation methodology** — different delta parameters or distance thresholds in the RPE computation — not actual performance difference.

### Replica — ATE Gap Due to Dataset Format

| Metric | Paper | Ours | Notes |
|--------|-------|------|-------|
| ATE (m) | 0.204 | 0.937 | See analysis below |
| RPE Trans (m) | 0.030 | 0.011 | Better local accuracy |
| RPE Rot (deg) | 1.992 | 0.411 | Better local accuracy |

**Why Replica ATE is higher**: The paper used the Semantic-NeRF version of Replica (900 frames, `rgb_N.png` naming), while we used the NICE-SLAM version (2000 frames, `frame000000.jpg` naming). With 2x more frames, drift accumulates more. The RPE being better confirms per-step accuracy is good — the issue is **accumulated drift over longer sequences** without loop closure.

### Comparison Against Other Methods (from paper)

| Method | Sintel ATE | Shibuya ATE | Replica ATE |
|--------|-----------|-------------|-------------|
| DROID-SLAM | 0.175 | 0.124 | 0.267 |
| DPVO | 0.076 | 0.151 | 0.257 |
| TartanVO | 0.238 | 0.246 | 0.406 |
| DytanVO | 0.131 | 0.061 | 0.289 |
| **LEAP-VO (paper)** | **0.037** | **0.029** | **0.204** |
| **LEAP-VO (ours)** | **0.035** | **0.029** | **0.937*** |

*Replica uses longer sequences (2000 vs ~900 frames)

LEAP-VO significantly outperforms all baselines on dynamic scenes (Sintel, Shibuya) thanks to its confidence-based dynamic filtering.

---

## Analysis: When Does LEAP-VO Work Well?

| Scenario | Performance | Why | Example |
|----------|-------------|-----|---------|
| **Static scenes, short sequences** | Excellent (ATE < 0.002m) | Few distractors, easy tracking | sleeping_1, sleeping_2 |
| **Dynamic scenes, short sequences** | Very good (ATE < 0.02m) | LEAP's confidence filtering removes moving objects | market_5, market_2 |
| **Outdoor with pedestrians** | Excellent (ATE = 0.029m avg) | Anchor-based tracking handles pedestrians well | All Shibuya scenes |
| **Heavy dynamics + fast motion** | Moderate (ATE 0.05-0.29m) | Too many dynamic objects overwhelm the filter | ambush_6, temple_3 |
| **Long sequences (2000 frames)** | Weaker (ATE ~0.9m) | No loop closure; small errors accumulate into drift | All Replica scenes |
| **Low-texture / dark scenes** | Good (ATE 0.02-0.05m) | Gradient-based patch selection finds trackable features | cave_2, cave_4 |

### Key Insight

LEAP-VO's main strength is **handling dynamic scenes** — it outperforms traditional methods (ORB-SLAM2, DROID-SLAM) specifically because it can identify and ignore moving objects. Its main weakness is **long-sequence drift** since it has no loop closure mechanism.

---

## Ideas for Improvement

### 1. Loop Closure for Long Sequences
**Problem**: Replica drift (0.937m ATE over 2000 frames)  
**Idea**: Add pose graph optimization or place recognition to correct accumulated drift. When the camera revisits a location, detect the overlap and correct the trajectory. This is standard in full SLAM systems (ORB-SLAM2 has it) but LEAP-VO currently lacks it.

### 2. Semantic Masking for Dynamic Objects
**Problem**: Heavy dynamics cause failures (ambush_6: 0.054m, temple_3: 0.293m)  
**Idea**: Use a pre-trained segmentation model (SAM, Mask2Former) to mask out known dynamic object classes (people, vehicles) before tracking. Currently LEAP-VO learns to detect dynamics from motion patterns alone — semantic priors would help in ambiguous cases.

### 3. Adaptive Buffer and Window Sizing
**Problem**: Fixed buffer (1024) crashes on long sequences, wastes memory on short ones  
**Idea**: Dynamically adjust `BUFFER_SIZE`, `OPTIMIZATION_WINDOW`, and `PATCH_LIFETIME` based on sequence length and scene complexity. Could use frame-to-frame optical flow magnitude as a complexity signal.

### 4. Multi-Scale Feature Tracking
**Problem**: Low-texture areas (blank walls, sky) lack trackable features  
**Idea**: Track features at multiple resolutions — coarse scale captures global structure, fine scale provides precision. The current single-scale approach misses large-scale patterns.

### 5. Real-World Dataset Evaluation
**Problem**: All datasets are synthetic or 3D-scanned  
**Idea**: Test on KITTI (outdoor driving), EuRoC (drone flights), or TUM-RGBD (handheld indoor) to evaluate real-world generalization with real sensor noise, motion blur, and lighting changes.

### 6. Uncertainty-Aware Backend
**Problem**: Backend treats all filtered points equally  
**Idea**: Pass LEAP's per-point confidence scores as weights into the bundle adjustment. Higher-confidence points should have more influence on pose estimation. Currently the confidence is only used as a binary filter (keep/discard).

---

## Bugs Fixed from Original Repo

### 1. Import Errors Under SLURM Batch Jobs
**Files**: `main/backend/ba.py`, `main/leap/leap_kernel.py`  
**Problem**: Bare imports like `import backend.projective_ops` worked interactively but failed in SLURM batch jobs because the working directory wasn't on `sys.path`.  
**Fix**: Changed to absolute imports: `import main.backend.projective_ops as pops`

### 2. Undefined Variable in Shibuya Eval Script
**File**: `scripts/eval_shibuya.sh`  
**Problem**: `data.name=replica-$SCENE-$SEQ` used `$SEQ` (undefined, leftover from replica script).  
**Fix**: Changed to `data.name=shibuya-$SCENE`

### 3. Replica Image Sorting Crash
**File**: `main/stream.py`  
**Problem**: Sorting lambda assumed `rgb_0.png` naming format. NICE-SLAM Replica uses `frame000000.jpg`, causing `int()` conversion error.  
**Fix**: Used regex `re.sub(r'[^0-9]', '', ...)` to extract numbers from any filename format.

### 4. Depth Images Mixed with RGB
**File**: `main/stream.py`  
**Problem**: Replica `results/` directory contains both `frame*.jpg` (RGB) and `depth*.png` — glob picked up both.  
**Fix**: Added filter to exclude filenames containing 'depth'.

### 5. Buffer Overflow on Long Sequences
**File**: `configs/replica.yaml`  
**Problem**: `BUFFER_SIZE: 1024` was too small for Replica's 2000-frame sequences.  
**Fix**: Increased to `BUFFER_SIZE: 2048`.

---

## Repository Structure

```
leapvo/
├── main/                    # Source code
│   ├── eval.py              # Main evaluation entry point
│   ├── leapvo.py            # LEAPVO SLAM system
│   ├── stream.py            # Data loaders (Sintel, Replica, video)
│   ├── utils.py             # Metrics, trajectory I/O, plotting
│   ├── backend/             # Bundle adjustment backend
│   │   ├── ba.py            # Bundle adjustment optimizer
│   │   └── projective_ops.py
│   └── leap/                # LEAP point tracker
│       └── leap_kernel.py   # Core tracking network
├── configs/                 # Hydra config files
│   ├── sintel.yaml
│   ├── replica.yaml
│   ├── shibuya.yaml
│   └── demo.yaml
├── scripts/                 # Per-dataset eval loops
│   ├── eval_sintel.sh
│   ├── eval_replica.sh
│   └── eval_shibuya.sh
├── calibs/                  # Camera calibration files
├── logs/                    # Evaluation results (trajectories, plots, metrics)
│   ├── sintel/              # 14 Sintel scene results
│   ├── replica/             # 8 Replica scene results
│   ├── shibuya/             # 7 Shibuya scene results
│   └── evaluation_report.md # Auto-generated summary report
├── run_full_eval.sh         # SLURM: full pipeline (all 29 scenes + report)
├── run_baselines.sh         # SLURM: download datasets + full eval
├── run_small_test.sh        # SLURM: quick test (Sintel market_5)
├── run_eval.sh              # SLURM: single scene eval
├── generate_report.py       # Auto-generates evaluation_report.md
└── README.md
```

---

## Quick Start (ASU Sol)

### 1. Connect and Setup
```bash
ssh <asurite>@sol.asu.edu
module load mamba/latest
source activate leapvo
export PATH=$HOME/.conda/envs/leapvo/bin:$PATH
cd /scratch/$USER/leapvo
```

### 2. Run Single Scene Test (~2 min)
```bash
sbatch run_eval.sh
```

### 3. Run Full Evaluation — All 29 Scenes
```bash
sbatch run_full_eval.sh
```

### 4. Run From Scratch (Downloads Datasets + Evaluates)
```bash
sbatch run_baselines.sh
```

### 5. Monitor Jobs
```bash
squeue -u $USER                              # check running jobs
sacct -j <JOB_ID> --format=JobID,State,Elapsed  # check completed jobs
cat $HOME/leapvo_full_<JOB_ID>.out     # view output
```

---

## Citations

```bibtex
@InProceedings{chen2024leap,
  title={LEAP-VO: Long-term Effective Any Point Tracking for Visual Odometry},
  author={Chen, Weirong and Chen, Le and Wang, Rui and Pollefeys, Marc},
  journal={IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year={2024}
}
```

## Acknowledgement

Adapted from [LEAP-VO](https://github.com/wrchen530/leapvo). Original code builds on [CoTracker](https://github.com/facebookresearch/co-tracker), [DPVO](https://github.com/princeton-vl/DPVO), and [ParticleSfM](https://github.com/bytedance/particle-sfm).


---

## Credits and license

This repository builds on the official LEAP-VO code by Weirong Chen et al. ([wrchen530/leapvo](https://github.com/wrchen530/leapvo)), released under **CC BY-NC 4.0** (see `LICENSE.md`); this work is shared under the same non-commercial terms.
Model checkpoints, raw evaluation logs and datasets are not included. Download the released weights from the original repository.
