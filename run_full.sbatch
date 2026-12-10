#!/bin/bash -l
#SBATCH --job-name=fast_full
#SBATCH --gres=gpu:1
#SBATCH --time=06:00:00
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
set -e
module load python

nvidia-smi || true
if ! python -c "import torch,sys; print('cuda available:', torch.cuda.is_available()); sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "NO USABLE GPU - stopping"; exit 1
fi

DATA=${DATA:-$HOME/data/physionet_2012.pkl}
SEED=${SEED:-0}
ATTN=(fixed learned)
A=${ATTN[$SLURM_ARRAY_TASK_ID]}

cd "$SLURM_SUBMIT_DIR/strats_fast"
python train.py --data "$DATA" --attention "$A" --heads default4 --head_masking 0 --seed "$SEED" --out_dir "outputs/${A}_s${SEED}"
