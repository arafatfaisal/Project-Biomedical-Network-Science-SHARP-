#!/bin/bash -l
# Control: 4 uniform heads (no similarity formula), same protocol as paper.sbatch. 10 jobs.
# Submit from the repo root:   sbatch.tinygpu control.sbatch
#SBATCH --job-name=fast_control
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=1-10
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
set -e
module load python
python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" || { echo "NO USABLE GPU"; exit 1; }

DATA=${DATA:-$HOME/data/physionet_2012.pkl}
K=$SLURM_ARRAY_TASK_ID

cd "$SLURM_SUBMIT_DIR/strats_fast"
python train.py --data "$DATA" --attention fixed --heads_file heads_uniform4.json --row_normalize 1 \
  --train_frac 0.5 --run "${K}o10" --epochs 100 --patience 15 --head_masking 0 \
  --seed "$K" --out_dir "outputs/paper/uniform4_rownorm_s${K}"
