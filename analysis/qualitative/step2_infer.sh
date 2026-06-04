#!/bin/bash
#SBATCH --job-name=thesis-qualitative
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=72
#SBATCH --time=12:00:00
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${CLUSTER_HOME}/thesis_qualitative/infer-%j.out
#SBATCH --error=${CLUSTER_HOME}/thesis_qualitative/infer-%j.err

# §4.2 – Qualitative inference launcher
# Runs step2_infer.py with 4 models (llama-base/mixed, lfm2-base/mixed)
# on the selected qualitative examples.
#
# Usage: sbatch step2_infer.sh [INDICES]
#   INDICES  comma-separated sample indices, default "0,1"

INDICES=${1:-"0,1"}

echo "=== Thesis qualitative inference ==="
echo "Indices : $INDICES"
echo "Date    : $(date)"
echo "Node    : $(hostname)"

srun --cpus-per-task 72 --jobid $SLURM_JOB_ID -A ${SLURM_ACCOUNT} \
    --environment ${EDF_FILE} bash -c "
    export PYTHONPATH=${LFM2_ENV_V4}:\$PYTHONPATH
    export HF_HOME=${CAPSTOR_HOME}/hf
    python3 ${CLUSTER_HOME}/thesis_qualitative/step2_infer.py --indices ${INDICES}
"

echo "=== Done: $(date) ==="
