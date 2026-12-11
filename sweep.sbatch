#!/bin/bash -l
# 15 jobs = 5 configurations x 3 seeds. Submit from the repo root:
#   sbatch.tinygpu sweep.sbatch
#SBATCH --job-name=fast_sweep
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
set -e
module load python
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "NO USABLE GPU"; exit 1; }

DATA=${DATA:-$HOME/data/physionet_2012.pkl}
SEED=$(( SLURM_ARRAY_TASK_ID / 5 ))
CFG=$(( SLURM_ARRAY_TASK_ID % 5 ))

case $CFG in
  0) NAME=learned;        ARGS="--attention learned" ;;
  1) NAME=fixed4;         ARGS="--attention fixed --heads default4" ;;
  2) NAME=fixed8;         ARGS="--attention fixed --heads default8" ;;
  3) NAME=fixed4_rownorm; ARGS="--attention fixed --heads default4 --row_normalize 1" ;;
  4) NAME=fixed8_rownorm; ARGS="--attention fixed --heads default8 --row_normalize 1" ;;
esac

cd "$SLURM_SUBMIT_DIR/strats_fast"
python train.py --data "$DATA" $ARGS --epochs 100 --patience 15 --head_masking 1 \
  --seed "$SEED" --out_dir "outputs/sweep/${NAME}_s${SEED}"
