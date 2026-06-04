#!/bin/bash
#SBATCH --job-name=B2-llama-aggressive
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${CLUSTER_HOME}/meditron/experiments/logs/campB-B2-%j.out
#SBATCH --error=${CLUSTER_HOME}/meditron/experiments/logs/campB-B2-%j.err

# §3.2 – B2-llama (llama-mixed-highLR): LLaMA 3.2-11B-Vision, LR=1e-4
# Campaign B aggressive cell — 2×2 matched-condition comparison (GMAI 35.52%)
# B2DivergenceCallback monitors for NaN/divergence and aborts with checkpoint save.

export HF_HOME=${CAPSTOR_HOME}/hf
export WANDB_PROJECT=meditron-campaign-B-matched-comparison
export WANDB_NAME=B2-llama-aggressive-seed42
export WANDB_RUN_GROUP=campaign-B
export WANDB_API_KEY=${WANDB_API_KEY}
export PYTHONNOUSERSITE=1
export NCCL_NET_GDR_LEVEL=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1800
export CAMPAIGN_B_MODE=b2

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29602

OUTPUT_DIR="${CAPSTOR_HOME}/models/campaign-B/B2-llama-aggressive"
CONFIG="${CLUSTER_HOME}/meditron/training/llama/llama_aggressive.yaml"
WRAPPER="${CLUSTER_HOME}/meditron/training/llama/train_wrapper.py"
LATEST_CKPT=$(ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)

echo "=========================================="
echo "Campaign B — B2: LLaMA 3.2-11B-Vision Aggressive"
echo "LR=1e-4 | seq=2048 | eff_batch=16 | max_steps=42831"
echo "B2DivergenceCallback active; DeepSpeed ZeRO-3"
echo "Master: ${MASTER_ADDR}:${MASTER_PORT}"
[ -n "${LATEST_CKPT}" ] && echo "Resuming: ${LATEST_CKPT}" || echo "Starting from scratch"
echo "Date: $(date)"
echo "=========================================="

srun --cpus-per-task 72 --jobid $SLURM_JOB_ID -A ${SLURM_ACCOUNT} \
    --environment ${EDF_NCCL_FILE} bash -c "
    export PYTHONNOUSERSITE=1
    export NCCL_NET_GDR_LEVEL=0
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    export NCCL_TIMEOUT=1800
    export HF_HOME=${HF_HOME}
    export WANDB_PROJECT=${WANDB_PROJECT}
    export WANDB_NAME=${WANDB_NAME}
    export WANDB_RUN_GROUP=${WANDB_RUN_GROUP}
    export WANDB_API_KEY=${WANDB_API_KEY}
    export CAMPAIGN_B_MODE=${CAMPAIGN_B_MODE}
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}

    RESUME_ARG=''
    [ -n '${LATEST_CKPT}' ] && RESUME_ARG='--resume_from_checkpoint ${LATEST_CKPT}'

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
echo "campB-B2 complete/interrupted: $(date)"
ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V
echo "To check divergence: grep 'B2Divergence.*ABORT' logs/campB-B2-*.out"
echo "=========================================="
