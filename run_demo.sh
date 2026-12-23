#!/bin/bash
#SBATCH -p public
#SBATCH -G a100:1
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH -t 00:30:00
#SBATCH -o /home/%u/leapvo_demo_%j.out
#SBATCH -e /home/%u/leapvo_demo_%j.err

set -e
module load mamba/latest
source activate leapvo
export PATH=$HOME/.conda/envs/leapvo/bin:$PATH
cd /scratch/$USER/leapvo
echo RUNNING_DEMO
python main/eval.py \
--config-path=../configs \
--config-name=demo \
data.imagedir=data/samples/sintel_market_5/frames \
data.calib=data/samples/sintel_market_5/calib.txt \
data.savedir=logs/demo \
data.name=sintel_market_5 \
save_trajectory=true \
save_video=false \
save_plot=true
echo DEMO_COMPLETE
ls -la logs/demo/sintel_market_5/
echo DONE
