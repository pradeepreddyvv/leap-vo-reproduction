#!/bin/bash
#SBATCH -p public
#SBATCH -G a100:1
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH -t 5:00:00
#SBATCH -o /scratch/%u/leapvo_training_fresh/logs/train_trunc_gce_573_%j.out
#SBATCH -e /scratch/%u/leapvo_training_fresh/logs/train_trunc_gce_573_%j.err
#SBATCH --job-name=leapvo_tgce
#SBATCH --account=class_cse573spring2026

module load mamba/latest
module load cuda-11.8.0-gcc-12.1.0
source activate /scratch/$USER/conda_envs/leapvo_pt201

set -e

WORKDIR=/scratch/$USER/leapvo_training_fresh/repo
cd $WORKDIR
export PYTHONPATH=$WORKDIR/main
export LD_LIBRARY_PATH=/scratch/$USER/conda_envs/leapvo_pt201/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

echo "LEAP-VO Training — trunc_gce (FRESH, cse573 account) | Job: $SLURM_JOB_ID | $(date)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
python -c "import cuda_corr; import lietorch_backends; print('Extensions OK')"
python -c "from losses import _cauchy_nll_single; import inspect; src=inspect.getsource(_cauchy_nll_single); print('5-tier Cholesky: OK' if 'eps_val' in src else 'WARNING: old losses.py!')"

echo "Starting fresh training: loss=trunc_gce, steps=55000"
python train.py \
    --dataset_root /scratch/$USER/leapvo_training_fresh/repo/training_dataset \
    --ckpt_path /scratch/$USER/leapvo_training_fresh/checkpoints_trunc_gce \
    --run_name trunc_gce_fresh \
    --loss_vis trunc_gce --loss_dyn trunc_gce \
    --gce_q 0.7 --trunc_frac 0.7 \
    --num_steps 55000 \
    --num_workers 4 \
    --num_anchors 64 --num_tracks 128 \
    --grad_accum_steps 1 \
    --log_every 50 \
    --save_every 200 \
    --pretrained_fnet weights/cotracker_stride_4_wind_8.pth

echo "Done: $(date)"
