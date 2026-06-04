#!/bin/bash
#SBATCH --job-name=exp3-llama-mixed
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${CLUSTER_HOME}/meditron/experiments/logs/exp3-llama-mixed-%j.out
#SBATCH --error=${CLUSTER_HOME}/meditron/experiments/logs/exp3-llama-mixed-%j.err

# §3.2 – exp3-llama (llama-mixed): LLaMA 3.2-11B-Vision + full LLaVA-Instruct
# Auto-resumes from latest checkpoint; re-submit until max_steps=42831.

export HF_HOME=${CAPSTOR_HOME}/hf
export PYTHONNOUSERSITE=1
export NCCL_NET_GDR_LEVEL=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1800
export WANDB_API_KEY=${WANDB_API_KEY}

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500
OUTPUT_DIR="${CAPSTOR_HOME}/models/exp3-10pct-4nodes"
CONFIG="${CLUSTER_HOME}/meditron/training/llama/llama_conservative.yaml"
LATEST_CKPT=$(ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)

echo "=========================================="
echo "exp3-llama (llama-mixed): PMC-VQA + full LLaVA-Instruct"
echo "4 nodes x 4 GPUs | eff_batch=16 | max_steps=42831 (1 epoch)"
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
    export WANDB_API_KEY=${WANDB_API_KEY}
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}

    cat > /tmp/train_wrapper.py << 'WRAPPER_EOF'
import torch
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load
from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
WRAPPER_EOF

    RESUME_ARG=''
    [ -n '${LATEST_CKPT}' ] && RESUME_ARG='--resume_from_checkpoint ${LATEST_CKPT}'

    torchrun \
        --nnodes=4 \
        --nproc_per_node=4 \
        --node_rank=\$SLURM_NODEID \
        --master_addr=${MASTER_ADDR} \
        --master_port=${MASTER_PORT} \
        /tmp/train_wrapper.py \
        ${CONFIG} \
        \$RESUME_ARG
"

echo "=========================================="
echo "exp3-llama complete/interrupted: $(date)"
ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V
echo "=========================================="
