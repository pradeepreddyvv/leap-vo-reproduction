#!/bin/bash
#SBATCH -p public
#SBATCH -G a100:1
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH -t 15:00:00
#SBATCH -o /scratch/%u/leapvo_training_fresh/logs/train_%a_%j.out
#SBATCH -e /scratch/%u/leapvo_training_fresh/logs/train_%a_%j.err
#SBATCH --job-name=leapvo_arr
#SBATCH --account=class_cse575fall2025
#SBATCH --array=0-2

module load mamba/latest
module load cuda-11.8.0-gcc-12.1.0
source activate /scratch/$USER/conda_envs/leapvo_pt201

set -e

WORKDIR=/scratch/$USER/leapvo_training_fresh/repo
cd $WORKDIR
export PYTHONPATH=$WORKDIR/main
export LD_LIBRARY_PATH=/scratch/$USER/conda_envs/leapvo_pt201/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

# Array task mapping
LOSS_TYPES=("bce" "gce" "trunc_gce")
RUN_NAMES=("bce_fresh" "gce_fresh" "trunc_gce_fresh")
CKPT_DIRS=("checkpoints_bce" "checkpoints_gce" "checkpoints_trunc_gce")

LOSS=${LOSS_TYPES[$SLURM_ARRAY_TASK_ID]}
RUN_NAME=${RUN_NAMES[$SLURM_ARRAY_TASK_ID]}
CKPT_DIR=${CKPT_DIRS[$SLURM_ARRAY_TASK_ID]}

# GCE params (only used for gce and trunc_gce)
GCE_ARGS=""
if [ "$LOSS" = "gce" ] || [ "$LOSS" = "trunc_gce" ]; then
    GCE_ARGS="--gce_q 0.7 --trunc_frac 0.7"
fi

echo "LEAP-VO Training — $LOSS (FRESH) | Job: $SLURM_JOB_ID | Array: $SLURM_ARRAY_TASK_ID | $(date)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
python -c "import cuda_corr; import lietorch_backends; print('Extensions OK')"
python -c "from losses import _cauchy_nll_single; import inspect; src=inspect.getsource(_cauchy_nll_single); print('5-tier Cholesky: OK' if 'eps_val' in src else 'WARNING: old losses.py!')"

echo "Starting fresh training: loss=$LOSS, run=$RUN_NAME, steps=55000"
python train.py \
    --dataset_root /scratch/$USER/leapvo_training_fresh/repo/training_dataset \
    --ckpt_path /scratch/$USER/leapvo_training_fresh/$CKPT_DIR \
    --run_name $RUN_NAME \
    --loss_vis $LOSS --loss_dyn $LOSS \
    $GCE_ARGS \
    --num_steps 55000 \
    --num_workers 4 \
    --num_anchors 64 --num_tracks 128 \
    --grad_accum_steps 1 \
    --log_every 50 \
    --save_every 200 \
    --pretrained_fnet weights/cotracker_stride_4_wind_8.pth

echo "Done: $LOSS | $(date)"
