#!/bin/bash
#SBATCH --job-name=campA-A3
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${CLUSTER_HOME}/meditron/experiments/campaign-A/logs/campA-A3-%j.out
#SBATCH --error=${CLUSTER_HOME}/meditron/experiments/campaign-A/logs/campA-A3-%j.err

# Campaign A — Run A3: LLaVA-Instruct[:61041], LR=1e-5 (control run)
# Produces the "llama-llava" single-corpus control in Table 3.3.
# Control: general-domain data, same sample count as A1/A2. Expected: no AI2D collapse.
# Resume: re-submit this script; it auto-detects and resumes from latest checkpoint.
# World size MUST stay at 4 nodes × 4 GPUs = 16 ranks (ZeRO-3 requirement).

export HF_HOME=${CAPSTOR_HOME}/hf
export PYTHONNOUSERSITE=1
export NCCL_NET_GDR_LEVEL=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1800
export WANDB_API_KEY=${WANDB_API_KEY}
export WANDB_NAME=A3-llava-lr1e5-seed42
export WANDB_RUN_GROUP=campaign-A

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500
OUTPUT_DIR="${SCRATCH_ROOT}/models/campaign-A/A3-llava-lr1e5"
CONFIG="${CLUSTER_HOME}/meditron/axolotl_config/campaign-A/A3.yaml"
WRAPPER="${CLUSTER_HOME}/meditron/experiments/campaign-A/train_wrapper_campaign_a.py"

LATEST_CKPT=$(ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)

echo "=========================================="
echo "Campaign A — A3: LLaVA-Instruct[:61041], LR=1e-5 (control run)"
echo "4 nodes × 4 GPUs | effective_batch=16 | max_steps=3815 (1 epoch, 61041 samples)"
echo "DeepSpeed ZeRO-3 | VariableSaveStepsCallback | NCCL_TIMEOUT=${NCCL_TIMEOUT}"
echo "Master: ${MASTER_ADDR}:${MASTER_PORT}"
if [ -n "${LATEST_CKPT}" ]; then
    echo "Resuming from: ${LATEST_CKPT}"
else
    echo "Starting from scratch"
fi
echo "Date: $(date)"
echo "=========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A ${SLURM_ACCOUNT} --environment ${EDF_NCCL_FILE}"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export NCCL_NET_GDR_LEVEL=0
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    export NCCL_TIMEOUT=1800
    export WANDB_API_KEY=${WANDB_API_KEY}
    export WANDB_NAME=${WANDB_NAME}
    export WANDB_RUN_GROUP=${WANDB_RUN_GROUP}
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}
    export HF_HOME=${CAPSTOR_HOME}/hf

    RESUME_ARG=''
    if [ -n '${LATEST_CKPT}' ]; then
        RESUME_ARG='--resume_from_checkpoint ${LATEST_CKPT}'
    fi

    torchrun \
        --nnodes=4 \
        --nproc_per_node=4 \
        --node_rank=\$SLURM_NODEID \
        --master_addr=${MASTER_ADDR} \
        --master_port=${MASTER_PORT} \
        ${WRAPPER} \
        ${CONFIG} \
        \$RESUME_ARG
"

echo "=========================================="
echo "campA-A3 complete/interrupted: $(date)"
echo "Checkpoints saved:"
ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V
echo "=========================================="
