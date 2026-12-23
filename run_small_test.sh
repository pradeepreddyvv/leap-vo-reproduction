#!/bin/bash
#SBATCH -p public
#SBATCH -G a100:1
#SBATCH --mem=32G
#SBATCH -c 8
#SBATCH -t 2:00:00
#SBATCH -o /home/%u/leapvo_test_%j.out
#SBATCH -e /home/%u/leapvo_test_%j.err

set -e
module load mamba/latest
source activate leapvo
export PATH=$HOME/.conda/envs/leapvo/bin:$PATH
WORKDIR=/scratch/$USER/leapvo
cd $WORKDIR
echo VERIFYING
python verify_imports.py
echo VERIFIED
echo DOWNLOADING
mkdir -p data && cd data
if [ ! -d MPI-Sintel-complete ]; then
wget -q http://files.is.tue.mpg.de/sintel/MPI-Sintel-complete.zip
unzip -qo MPI-Sintel-complete.zip
wget -q http://files.is.tue.mpg.de/sintel/MPI-Sintel-depth-training-20150305.zip
unzip -qo MPI-Sintel-depth-training-20150305.zip -d MPI-Sintel-complete/training/
fi
cd $WORKDIR
echo DOWNLOADED
DATASET=./data/MPI-Sintel-complete/training
SAVEDIR=logs/sintel_test
mkdir -p $SAVEDIR
echo RUNNING_EVAL
python main/eval.py --config-path=../configs --config-name=sintel \
data.imagedir=$DATASET/final/market_5 \
data.gt_traj=$DATASET/camdata_left/market_5 \
data.savedir=$SAVEDIR \
data.calib=$DATASET/camdata_left/market_5 \
data.name=sintel-market_5 save_video=false
echo EVAL_COMPLETE
cat $SAVEDIR/error_sum.txt
mkdir -p $HOME/leapvo_test_results
cp -r $SAVEDIR $HOME/leapvo_test_results/
echo DONE
