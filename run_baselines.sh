#!/bin/bash
#SBATCH -p public
#SBATCH -G a100:1
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH -t 8:00:00
#SBATCH -o /home/%u/leapvo_eval_%j.out
#SBATCH -e /home/%u/leapvo_eval_%j.err

set -e
module load mamba/latest
source activate leapvo
export PATH=$HOME/.conda/envs/leapvo/bin:$PATH
WORKDIR=/scratch/$USER/leapvo
cd $WORKDIR

echo "============================================"
echo "LEAP-VO Baselines (Download + Evaluate)"
echo "Started: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "============================================"

# Verify imports
echo "=== VERIFYING IMPORTS ==="
python -c "
import torch
print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')
import cuda_corr
import lietorch_backends
from main.leapvo import LEAPVO
from main.stream import dataset_stream, sintel_stream
from main.utils import eval_metrics, load_traj
print('All imports OK')
"
echo "=== IMPORTS VERIFIED ==="

###########################
# DOWNLOAD + EVAL SINTEL
###########################
echo "=== DOWNLOADING SINTEL ==="
mkdir -p data && cd data
if [ ! -d "MPI-Sintel-complete" ]; then
    wget -q http://files.is.tue.mpg.de/sintel/MPI-Sintel-complete.zip
    unzip -q MPI-Sintel-complete.zip
    wget -q http://files.is.tue.mpg.de/sintel/MPI-Sintel-depth-training-20150305.zip
    unzip -q MPI-Sintel-depth-training-20150305.zip -d MPI-Sintel-complete/training/
    # Symlink for scripts that expect data/training/
    cd $WORKDIR
    ln -sf data/MPI-Sintel-complete/training data/training 2>/dev/null || true
else
    echo "Sintel already downloaded, skipping."
fi
cd $WORKDIR
echo "=== SINTEL DOWNLOADED ==="

echo "=== RUNNING SINTEL EVAL ==="
bash scripts/eval_sintel.sh
echo "=== SINTEL EVAL COMPLETE ==="

###########################
# DOWNLOAD + EVAL REPLICA
###########################
echo "=== DOWNLOADING REPLICA ==="
cd data
if [ ! -d "Replica_Dataset" ]; then
    wget -q https://cvg-data.inf.ethz.ch/nice-slam/data/Replica.zip
    unzip -q Replica.zip -d Replica_Dataset
else
    echo "Replica already downloaded, skipping."
fi
cd $WORKDIR
echo "=== REPLICA DOWNLOADED ==="

echo "=== RUNNING REPLICA EVAL ==="
bash scripts/eval_replica.sh
echo "=== REPLICA EVAL COMPLETE ==="

###########################
# DOWNLOAD + EVAL SHIBUYA
###########################
echo "=== DOWNLOADING TARTANAIR-SHIBUYA ==="
cd data
if [ ! -d "TartanAir_shibuya" ]; then
    git clone https://github.com/haleqiu/tartanair-shibuya.git TartanAir_shibuya_repo
    cd TartanAir_shibuya_repo
    python download.py --output_dir ../TartanAir_shibuya
fi
cd $WORKDIR
echo "=== SHIBUYA DOWNLOADED ==="

echo "=== RUNNING SHIBUYA EVAL ==="
bash scripts/eval_shibuya.sh
echo "=== SHIBUYA EVAL COMPLETE ==="

###########################
# GENERATE REPORT
###########################
echo "=== GENERATING REPORT ==="
python generate_report.py logs logs/evaluation_report.md

###########################
# SAVE RESULTS
###########################
mkdir -p $HOME/leapvo_full_results
cp -r logs/ $HOME/leapvo_full_results/

echo ""
echo "=== ALL DONE ==="
echo "=== SINTEL RESULTS ==="
cat logs/sintel/error_sum.txt
echo "=== REPLICA RESULTS ==="
cat logs/replica/error_sum.txt
echo "=== SHIBUYA RESULTS ==="
cat logs/shibuya/error_sum.txt
echo ""
echo "=== REPORT ==="
cat logs/evaluation_report.md
