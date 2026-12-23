#!/bin/bash
#SBATCH -p public
#SBATCH -G a100:1
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH -t 5:00:00
#SBATCH -o /scratch/%u/leapvo_training_fresh/logs/train_bce_resume_%j.out
#SBATCH -e /scratch/%u/leapvo_training_fresh/logs/train_bce_resume_%j.err
#SBATCH --job-name=leapvo_bce
#SBATCH --account=class_cse59818158spring2026

module load mamba/latest
module load cuda-11.8.0-gcc-12.1.0
source activate /scratch/$USER/conda_envs/leapvo_pt201

set -e

WORKDIR=/scratch/$USER/leapvo_training_fresh/repo
cd $WORKDIR
export PYTHONPATH=$WORKDIR/main
export LD_LIBRARY_PATH=/scratch/$USER/conda_envs/leapvo_pt201/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

echo "LEAP-VO Training — BCE (RESUME, cse598 account) | Job: $SLURM_JOB_ID | $(date)"
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')"
python -c "import cuda_corr; import lietorch_backends; print('Extensions OK')"
python -c "from losses import _cauchy_nll_single; import inspect; src=inspect.getsource(_cauchy_nll_single); print('5-tier Cholesky: OK' if 'eps_val' in src else 'WARNING: old losses.py!')"

echo "Resuming BCE training from checkpoint..."
python train.py \
    --dataset_root /scratch/$USER/leapvo_training_fresh/repo/training_dataset \
    --ckpt_path /scratch/$USER/leapvo_training_fresh/checkpoints_bce \
    --run_name bce_fresh \
    --loss_vis bce --loss_dyn bce \
    --num_steps 55000 \
    --num_workers 4 \
    --num_anchors 64 --num_tracks 128 \
    --grad_accum_steps 1 \
    --log_every 50 \
    --save_every 200 \
    --resume \
    --pretrained_fnet weights/cotracker_stride_4_wind_8.pth

echo "Done: $(date)"
