#!/bin/bash
#SBATCH -p public
#SBATCH -G a100:1
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH -t 8:00:00
#SBATCH -o /home/%u/leapvo_full_%j.out
#SBATCH -e /home/%u/leapvo_full_%j.err

set -e
module load mamba/latest
source activate leapvo
export PATH=$HOME/.conda/envs/leapvo/bin:$PATH
WORKDIR=/scratch/$USER/leapvo
cd $WORKDIR

echo "============================================"
echo "LEAP-VO Full Evaluation Pipeline"
echo "Started: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"
echo "============================================"

###########################
# VERIFY IMPORTS
###########################
echo ""
echo "=== VERIFYING IMPORTS ==="
python -c "
import torch
print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0)}')
import cuda_corr
import lietorch_backends
from main.leapvo import LEAPVO
from main.stream import dataset_stream, sintel_stream
from main.utils import eval_metrics, load_traj
print('All imports OK')
"
echo "=== IMPORTS VERIFIED ==="

###########################
# SINTEL EVALUATION (14 scenes)
###########################
echo ""
echo "=== SINTEL EVAL START (14 scenes) ==="
DATASET=./data/training
SAVEDIR=logs/sintel
mkdir -p $SAVEDIR
echo "$(date '+%Y-%m-%d %H:%M:%S') | Job $SLURM_JOB_ID" >> $SAVEDIR/error_sum.txt

SINTEL_PASS=0
SINTEL_FAIL=0
for SCENE in alley_2 ambush_4 ambush_5 ambush_6 cave_2 cave_4 market_2 market_5 market_6 shaman_3 sleeping_1 sleeping_2 temple_2 temple_3
do
    echo "[$(date '+%H:%M:%S')] Running Sintel: $SCENE"
    if python main/eval.py --config-path=../configs --config-name=sintel \
        data.imagedir=$DATASET/final/$SCENE \
        data.gt_traj=$DATASET/camdata_left/$SCENE \
        data.savedir=$SAVEDIR \
        data.calib=$DATASET/camdata_left/$SCENE \
        data.name=sintel-$SCENE \
        save_video=false; then
        echo "[$(date '+%H:%M:%S')] PASS: $SCENE"
        SINTEL_PASS=$((SINTEL_PASS + 1))
    else
        echo "[$(date '+%H:%M:%S')] FAIL: $SCENE"
        SINTEL_FAIL=$((SINTEL_FAIL + 1))
    fi
done
echo "=== SINTEL EVAL COMPLETE ($SINTEL_PASS passed, $SINTEL_FAIL failed) ==="

###########################
# REPLICA EVALUATION (8 scenes)
# Data: NICE-SLAM format at data/Replica_Dataset/Replica/
# Images: office0/results/frame*.jpg
# GT traj: office0/traj.txt
###########################
echo ""
echo "=== REPLICA EVAL START (8 scenes) ==="
DATASET=./data/Replica_Dataset/Replica
SAVEDIR=logs/replica
mkdir -p $SAVEDIR
echo "$(date '+%Y-%m-%d %H:%M:%S') | Job $SLURM_JOB_ID" >> $SAVEDIR/error_sum.txt

REPLICA_PASS=0
REPLICA_FAIL=0
if [ -d "$DATASET/office0" ]; then
    for SCENE in office0 office1 office2 office3 office4 room0 room1 room2
    do
        echo "[$(date '+%H:%M:%S')] Running Replica: $SCENE"
        if python main/eval.py --config-path=../configs --config-name=replica \
            data.imagedir=$DATASET/$SCENE/results \
            data.gt_traj=$DATASET/$SCENE/traj.txt \
            data.savedir=$SAVEDIR \
            data.calib=calibs/replica.txt \
            data.name=replica-$SCENE \
            save_video=false; then
            echo "[$(date '+%H:%M:%S')] PASS: $SCENE"
            REPLICA_PASS=$((REPLICA_PASS + 1))
        else
            echo "[$(date '+%H:%M:%S')] FAIL: $SCENE"
            REPLICA_FAIL=$((REPLICA_FAIL + 1))
        fi
    done
else
    echo "WARNING: Replica dataset not found at $DATASET, skipping."
fi
echo "=== REPLICA EVAL COMPLETE ($REPLICA_PASS passed, $REPLICA_FAIL failed) ==="

###########################
# TARTANAIR SHIBUYA EVALUATION (7 scenes)
###########################
echo ""
echo "=== SHIBUYA EVAL START (7 scenes) ==="
DATASET=./data/TartanAir_shibuya
SAVEDIR=logs/shibuya
mkdir -p $SAVEDIR
echo "$(date '+%Y-%m-%d %H:%M:%S') | Job $SLURM_JOB_ID" >> $SAVEDIR/error_sum.txt

SHIBUYA_PASS=0
SHIBUYA_FAIL=0
if [ -d "$DATASET/Standing01" ]; then
    for SCENE in Standing01 Standing02 RoadCrossing03 RoadCrossing04 RoadCrossing05 RoadCrossing06 RoadCrossing07
    do
        echo "[$(date '+%H:%M:%S')] Running Shibuya: $SCENE"
        if python main/eval.py --config-path=../configs --config-name=shibuya \
            data.imagedir=$DATASET/$SCENE/image_0 \
            data.gt_traj=$DATASET/$SCENE/gt_pose.txt \
            data.savedir=$SAVEDIR \
            data.calib=calibs/tartan_shibuya.txt \
            data.name=shibuya-$SCENE \
            save_video=false; then
            echo "[$(date '+%H:%M:%S')] PASS: $SCENE"
            SHIBUYA_PASS=$((SHIBUYA_PASS + 1))
        else
            echo "[$(date '+%H:%M:%S')] FAIL: $SCENE"
            SHIBUYA_FAIL=$((SHIBUYA_FAIL + 1))
        fi
    done
else
    echo "WARNING: TartanAir Shibuya dataset not found at $DATASET, skipping."
fi
echo "=== SHIBUYA EVAL COMPLETE ($SHIBUYA_PASS passed, $SHIBUYA_FAIL failed) ==="

###########################
# GENERATE REPORT
###########################
echo ""
echo "=== GENERATING REPORT ==="
python generate_report.py logs logs/evaluation_report.md

###########################
# SAVE RESULTS
###########################
mkdir -p $HOME/leapvo_full_results
cp -r logs/ $HOME/leapvo_full_results/

echo ""
echo "============================================"
echo "LEAP-VO Full Evaluation Complete"
echo "Finished: $(date)"
echo "============================================"
echo "Sintel:  $SINTEL_PASS/14 passed"
echo "Replica: $REPLICA_PASS/8 passed"
echo "Shibuya: $SHIBUYA_PASS/7 passed"
echo "Total:   $((SINTEL_PASS + REPLICA_PASS + SHIBUYA_PASS))/29 passed"
echo "============================================"
echo ""
echo "=== SINTEL RESULTS ==="
cat logs/sintel/error_sum.txt
echo ""
echo "=== REPLICA RESULTS ==="
cat logs/replica/error_sum.txt 2>/dev/null || echo "No results"
echo ""
echo "=== SHIBUYA RESULTS ==="
cat logs/shibuya/error_sum.txt 2>/dev/null || echo "No results"
echo ""
echo "=== REPORT ==="
cat logs/evaluation_report.md
echo "============================================"
