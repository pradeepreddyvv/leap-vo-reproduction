#!/bin/bash
#SBATCH -p public
#SBATCH -G a100:1
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH -t 12:00:00
#SBATCH -o /scratch/%u/leapvo_training_fresh/logs/train_gce_%j.out
#SBATCH -e /scratch/%u/leapvo_training_fresh/logs/train_gce_%j.err
#SBATCH --job-name=leapvo_gce

set -e
module load mamba/latest
source activate /scratch/$USER/conda_envs/leapvo_pt201
export PATH=$HOME/.conda/envs/leapvo/bin:$PATH

WORKDIR=/scratch/$USER/leapvo_training_fresh/repo
cd $WORKDIR
export PYTHONPATH=$WORKDIR/main

echo "LEAP-VO Training — GCE | Job: $SLURM_JOB_ID | $(date)"

python train.py \
    --dataset_root /scratch/$USER/leapvo_training_fresh/repo/training_dataset \
    --ckpt_path /scratch/$USER/leapvo_training_fresh/checkpoints \
    --run_name gce_both \
    --loss_vis gce --loss_dyn gce \
    --gce_q 0.7 \
    --num_steps 33000 \
    --num_workers 4 \
    --num_anchors 64 --num_tracks 128 \
    --grad_accum_steps 1 \
    --log_every 50 \
    --save_every 200 \
    --pretrained_fnet weights/cotracker_stride_4_wind_8.pth

echo "Done: $(date)"
