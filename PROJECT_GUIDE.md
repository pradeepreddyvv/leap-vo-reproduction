# LEAP-VO Project Guide

## Project Overview

This project reproduces and evaluates **LEAP-VO (Long-term Effective Any Point Tracking for Visual Odometry)** from CVPR 2024 as part of the **Perception in Robotics** course (CSE 575, ASU).

- **Paper**: [LEAP-VO (arXiv 2401.01887)](https://arxiv.org/abs/2401.01887)
- **Original Repo**: https://github.com/wrchen530/leapvo
- **Our Repo**: https://github.com/pradeepreddyvv/visual-odometry-LEAP-VO.git
- **Cluster**: ASU Sol (SLURM)
- **GPU**: NVIDIA A100

### Datasets Evaluated
| Dataset | Scenes |
|---------|--------|
| MPI Sintel | alley_2, ambush_4, ambush_5, ambush_6, cave_2, cave_4, market_2, market_5, market_6, shaman_3, sleeping_1, sleeping_2, temple_2, temple_3 |
| Replica | office_0 through office_4, room_0 through room_2 (Sequence_1) |
| TartanAir Shibuya | Standing01, Standing02, RoadCrossing03-07 |

### Latest Results

#### Sintel market_5 (Job 49613576, 2026-03-30)
**Script**: `run_eval.sh` | **Runtime**: 1m 48s | **Status**: COMPLETED

| Metric | Statistic | Value |
|--------|-----------|-------|
| **APE (translation, m)** | max | 0.042367 |
| | mean | 0.007977 |
| | median | 0.005485 |
| | min | 0.001988 |
| | **rmse** | **0.010596** |
| | std | 0.006974 |
| **RPE rotation (deg)** | max | 0.092093 |
| | mean | 0.016074 |
| | median | 0.013894 |
| | min | 0.003940 |
| | **rmse** | **0.020909** |
| | std | 0.013372 |
| **RPE translation (m)** | max | 0.045760 |
| | mean | 0.003273 |
| | median | 0.001902 |
| | min | 0.000395 |
| | **rmse** | **0.007129** |
| | std | 0.006334 |

**Summary line**: `sintel-market_5 | ATE: 0.01060, RPE trans: 0.00713, RPE rot: 0.02091`

**Alignment**: Sim(3) Umeyama alignment used for all metrics.

**Output files on Sol**:
- Trajectory: `logs/sintel_test/sintel-market_5/leapvo_traj.txt`
- Plot: `logs/sintel_test/sintel-market_5/traj_plot.pdf`
- Metrics: `logs/sintel_test/sintel-market_5/eval_metrics.txt`
- Job stdout: `$HOME/leapvo_test_49613576.out`
- Job stderr: `$HOME/leapvo_test_49613576.err`

---

## How to Use ASU Sol (SLURM Cluster)

### 1. Connect to Sol
```bash
ssh <asurite>@sol.asu.edu
# or
ssh <asurite>@sol-login02.asu.edu
```

### 2. Directory Structure on Sol
```
$HOME/                    # Home dir (limited space, stores output logs)
/scratch/$USER/leapvo/          # Working directory (code, data, weights)
  main/                            # LEAP-VO source code
  configs/                         # Hydra config files (sintel.yaml, replica.yaml, etc.)
  data/                            # Datasets (Sintel, Replica, TartanAir)
  logs/                            # Evaluation output (trajectories, plots, metrics)
  weights/                         # Pretrained model weights
  calibs/                          # Camera calibration files
  scripts/                         # Per-dataset eval scripts
  run_eval.sh                      # Single-scene test script
  run_full_eval.sh                 # Full evaluation (all datasets)
  run_small_test.sh                # Quick test (downloads Sintel + runs market_5)
  run_baselines.sh                 # Downloads all datasets + runs all evals
```

### 3. Activate the Environment
```bash
module load mamba/latest
source activate leapvo
export PATH=$HOME/.conda/envs/leapvo/bin:$PATH
```

### 4. Submit a Batch Job
```bash
cd /scratch/$USER/leapvo
sbatch run_eval.sh          # Single scene test
sbatch run_full_eval.sh     # Full evaluation (all datasets, ~8 hrs)
sbatch run_small_test.sh    # Quick test (~2 hrs, includes download)
```

### 5. Monitor Jobs
```bash
# Check job status
squeue -u $USER

# Check a specific job
squeue -j <JOB_ID>

# If job already finished (not in queue)
sacct -j <JOB_ID> --format=JobID,State,Elapsed,ExitCode

# View available GPUs/partitions
sinfo -p public
```

### 6. View Job Output
Output logs go to the home directory (set via `#SBATCH -o` and `#SBATCH -e` in the script):
```bash
# stdout
cat $HOME/leapvo_test_<JOB_ID>.out
cat $HOME/leapvo_full_<JOB_ID>.out

# stderr
cat $HOME/leapvo_test_<JOB_ID>.err
cat $HOME/leapvo_full_<JOB_ID>.err
```

### 7. Key SBATCH Options (in script headers)
```bash
#SBATCH -p public          # Partition
#SBATCH -G a100:1          # 1x A100 GPU
#SBATCH --mem=32G          # Memory
#SBATCH -c 8               # CPU cores
#SBATCH -t 8:00:00         # Max time (HH:MM:SS)
#SBATCH -o /home/%u/leapvo_%j.out   # stdout (%j = job ID)
#SBATCH -e /home/%u/leapvo_%j.err   # stderr
```

### 8. Run Interactively (for debugging)
```bash
salloc -p public -G a100:1 --mem=32G -c 8 -t 1:00:00
# Then run commands directly
module load mamba/latest
source activate leapvo
cd /scratch/$USER/leapvo
python main/eval.py ...
```

### 9. Copy Results to Local Machine
From your local machine:
```bash
scp -r <asurite>@sol.asu.edu:/scratch/$USER/leapvo/logs/ ./leapvo_results/logs/
```

---

## How to Push Code to GitHub

### 1. First-Time Setup (on Sol)
```bash
cd /scratch/$USER/leapvo
git remote add origin https://github.com/pradeepreddyvv/visual-odometry-LEAP-VO.git
# Verify
git remote -v
```

### 2. Generate a GitHub Personal Access Token (PAT)
GitHub no longer accepts passwords for HTTPS. You need a PAT:
1. Go to https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Select scopes: `repo` (full control)
4. Copy the token and use it as your password when pushing

### 3. Push Code
```bash
cd /scratch/$USER/leapvo

# Check what's changed
git status

# Stage files
git add -A

# Check if any large files (>100MB) would block the push
find . -size +100M -not -path './.git/*'

# If large files exist, add them to .gitignore
echo "data/*.zip" >> .gitignore
echo "*.zip" >> .gitignore

# Commit
git commit -m "Your commit message here"

# Push
git push -u origin main
# Username: pradeepreddyvv
# Password: <paste your PAT here>
```

### 4. Force-Add Ignored Files (if needed)
If results are in `.gitignore` but you want to push them:
```bash
git add -f logs/sintel_test/
git commit -m "Add evaluation results"
git push
```

### 5. Avoid Pushing Large Files
Add this to `.gitignore`:
```
# Large dataset files
data/*.zip
*.zip
MPI-Sintel-complete/
Replica_Dataset/
TartanAir_shibuya/
weights/*.pth
thirdparty/
build/
*.egg-info/
__pycache__/
```

---

## Project Status Summary

### Completed
- Cloned and set up LEAP-VO on Sol with conda env `leapvo`
- Built custom CUDA extensions (lietorch, cuda_corr) for A100
- Fixed import bugs in `main/backend/ba.py` and `main/leap/core/leap_kernel.py` (bare imports like `import backend.projective_ops` changed to `main.backend.projective_ops` so they work under SLURM batch jobs)
- Created batch scripts: `run_eval.sh`, `run_small_test.sh`, `run_full_eval.sh`, `run_baselines.sh`
- Successfully ran evaluation on Sintel market_5 scene (ATE: 0.01060m)
- Pushed code to GitHub: https://github.com/pradeepreddyvv/visual-odometry-LEAP-VO.git

### In Progress / Remaining
- Run full evaluation on all Sintel scenes (14 scenes)
- Run full evaluation on Replica dataset (8 scenes)
- Run full evaluation on TartanAir Shibuya dataset (7 scenes)
- Collect and push all result plots and metrics to GitHub
- Compare results against paper's reported numbers
- Prepare final presentation/report

### Past Job History
| Job ID | Script | Date | Status | Notes |
|--------|--------|------|--------|-------|
| 49613576 | `run_eval.sh` | 2026-03-30 | COMPLETED (1m48s) | Sintel market_5 single scene, results above |
| 49605212 | unknown | 2026-03-30 | COMPLETED | Output: `slurm-49605212.out` in working dir |
| (earlier) | `run_full_eval.sh` | ~2026-03-24 | Likely failed | `error_sum.txt` files contain only timestamps, no metrics — scenes did not complete |

### Known Issues
- SLURM output files go to `$HOME/` not the working directory (by design, set in SBATCH headers)
- Large files (dataset zips >100MB) must be excluded from git pushes — currently 3 zip files over 100MB: `data/MPI-Sintel-complete.zip`, `data/Replica.zip`, `MPI-Sintel-depth-training-20150305.zip`
- GitHub HTTPS auth requires a Personal Access Token, not a password
- The `torch.meshgrid` deprecation warning appears but is harmless — comes from PyTorch 1.12 internals
