#!/bin/bash
#SBATCH -p public
#SBATCH -G a100:1
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH -t 04:00:00
#SBATCH -o /scratch/%u/leapvo_training_fresh/logs/validate_%a_%j.out
#SBATCH -e /scratch/%u/leapvo_training_fresh/logs/validate_%a_%j.err
#SBATCH --job-name=leapvo_val
#SBATCH --account=class_cse573spring2026
#SBATCH --array=0-2

set -e
module load mamba/latest
module load cuda-11.8.0-gcc-12.1.0
source activate /scratch/$USER/conda_envs/leapvo_pt201

WORKDIR=/scratch/$USER/leapvo_training_fresh/repo
cd $WORKDIR
export PYTHONPATH=$WORKDIR/main
export LD_LIBRARY_PATH=/scratch/$USER/conda_envs/leapvo_pt201/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH

VAL_DATA=$WORKDIR/validation_dataset
VAL_OUT=/scratch/$USER/leapvo_training_fresh/val_results
mkdir -p $VAL_OUT

LOSS_TYPES=("bce" "gce" "trunc_gce")
CKPT_DIRS=(
    "/scratch/$USER/leapvo_training_fresh/checkpoints_bce/bce_fresh"
    "/scratch/$USER/leapvo_training_fresh/checkpoints_gce/gce_fresh"
    "/scratch/$USER/leapvo_training_fresh/checkpoints_trunc_gce/trunc_gce_fresh"
)
CSV_NAMES=("val_losses_bce.csv" "val_losses_gce.csv" "val_losses_trunc_gce.csv")

LOSS=${LOSS_TYPES[$SLURM_ARRAY_TASK_ID]}
CKPT_DIR=${CKPT_DIRS[$SLURM_ARRAY_TASK_ID]}
OUTPUT_CSV=$VAL_OUT/${CSV_NAMES[$SLURM_ARRAY_TASK_ID]}

echo "LEAP-VO Validation — $LOSS | Job: $SLURM_JOB_ID Task: $SLURM_ARRAY_TASK_ID | $(date)"
echo "Checkpoint dir: $CKPT_DIR"
echo "Output CSV: $OUTPUT_CSV"

python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import cuda_corr; import lietorch_backends; print('Extensions OK')"

GCE_ARGS=""
if [ "$LOSS" = "gce" ] || [ "$LOSS" = "trunc_gce" ]; then
    GCE_ARGS="--gce_q 0.7 --trunc_frac 0.7"
fi

echo "Starting validation (stride=5, 64 batches/checkpoint)..."
python validate_checkpoints.py \
    --checkpoint_dir $CKPT_DIR \
    --val_dataset_root $VAL_DATA \
    --output_csv $OUTPUT_CSV \
    --loss_vis $LOSS --loss_dyn $LOSS \
    $GCE_ARGS \
    --val_max_batches 64 \
    --num_tracks 128 \
    --num_anchors 64 \
    --checkpoint_stride 5 \
    --num_workers 4

echo "Done: $(date)"
