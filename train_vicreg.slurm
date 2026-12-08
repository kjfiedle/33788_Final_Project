#!/bin/bash
#SBATCH -A desi_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -G 1
#SBATCH -c 32
#SBATCH -J vicreg
#SBATCH -o logs/%x-%j.out

# Submit from the project dir: sbatch train_vicreg.slurm [config] [script]
# script defaults to train.py (VICReg pretraining); use train_downstream.py for the inference net.
# Resubmitting the same config resumes from {out_root}/{run_name}/last.pt; to chain:
#   sbatch --dependency=afterany:<jobid> train_vicreg.slurm [config]
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
unset PYTHONPATH
PYTHON="$HOME/.conda/envs/phy33788/bin/python"
CONFIG="${1:-configs/vicreg_lognormal.json}"
SCRIPT="${2:-train.py}"

echo "job $SLURM_JOB_ID on $(hostname), config $CONFIG, script $SCRIPT"
srun -n 1 "$PYTHON" -u "$SCRIPT" --config "$CONFIG"
