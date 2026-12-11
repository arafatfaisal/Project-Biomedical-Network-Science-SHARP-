#!/bin/bash -l
# Paper protocol: 50% of the labels, 10 runs (splits 1o10..10o10), two models = 20 jobs.
# Submit from the repo root:   sbatch.tinygpu paper.sbatch
#SBATCH --job-name=fast_paper
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-19
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
set -e
module load python
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "NO USABLE GPU"; exit 1; }

DATA=${DATA:-$HOME/data/physionet_2012.pkl}
K=$(( SLURM_ARRAY_TASK_ID / 2 + 1 ))      # 1..10
CFG=$(( SLURM_ARRAY_TASK_ID % 2 ))

if [ $CFG -eq 0 ]; then
  NAME=learned;         ARGS="--attention learned"
else
  NAME=fixed4_rownorm;  ARGS="--attention fixed --heads default4 --row_normalize 1"
fi

cd "$SLURM_SUBMIT_DIR/strats_fast"
python train.py --data "$DATA" $ARGS --train_frac 0.5 --run "${K}o10" \
  --epochs 100 --patience 15 --head_masking 1 \
  --seed "$K" --out_dir "outputs/paper/${NAME}_s${K}"
