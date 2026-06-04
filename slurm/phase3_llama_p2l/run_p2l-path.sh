#!/bin/bash
#SBATCH --job-name=pillar2-llama-pathonly
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${CLUSTER_HOME}/meditron/experiments/logs/pillar2-llama-pathonly-%j.out
#SBATCH --error=${CLUSTER_HOME}/meditron/experiments/logs/pillar2-llama-pathonly-%j.err

# §3.3 – p2l-path: LLaMA 3.2-11B Pillar-2 pathonly (GMAI 22.37, Table 3.7)
# PMC-VQA pathonly subset (14,534) + LLaVA-matched (14,534), LR=1e-5, 1 epoch
# 4 nodes x 4 GPUs | effective_batch=16 | max_steps=1817
# Resume: re-submit; auto-detects latest checkpoint.

export HF_HOME=${CAPSTOR_HOME}/hf
export PYTHONNOUSERSITE=1
export NCCL_NET_GDR_LEVEL=0
export WANDB_API_KEY=${WANDB_API_KEY}

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500
OUTPUT_DIR="${CAPSTOR_HOME}/models/pillar2-llama-pathonly"
LATEST_CKPT=$(ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)

echo "=========================================="
echo "pillar2-llama-pathonly: PMC-VQA pmcvqa_pathology (14534) + LLaVA-matched (14534)"
echo "4 nodes x 4 GPUs | effective_batch=16 | max_steps=1817 (1 epoch)"
echo "DeepSpeed ZeRO-3 | LR=1e-5 | NCCL_NET_GDR_LEVEL=0"
echo "Master: ${MASTER_ADDR}:${MASTER_PORT} | Date: $(date)"
if [ -n "${LATEST_CKPT}" ]; then
    echo "Resuming from: ${LATEST_CKPT}"
else
    echo "Starting from scratch"
fi
echo "=========================================="

SRUN_ARGS="--cpus-per-task 72 --jobid $SLURM_JOB_ID -A ${SLURM_ACCOUNT} --environment ${EDF_NCCL_FILE}"

srun $SRUN_ARGS bash -c "
    export PYTHONNOUSERSITE=1
    export NCCL_NET_GDR_LEVEL=0
    export WANDB_API_KEY=${WANDB_API_KEY}
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}

    cd ${CLUSTER_HOME}/meditron/experiments

    cat > /tmp/train_wrapper.py << 'WRAPPER_EOF'
import torch
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load
print('[PATCH] Applied torch.load patch', flush=True)
from axolotl.cli.train import do_cli
import fire
fire.Fire(do_cli)
WRAPPER_EOF

    RESUME_ARG=''
    if [ -n '${LATEST_CKPT}' ]; then
        RESUME_ARG='--resume_from_checkpoint ${LATEST_CKPT}'
    fi

    torchrun \\
        --nnodes=4 \\
        --nproc_per_node=4 \\
        --node_rank=\$SLURM_NODEID \\
        --master_addr=${MASTER_ADDR} \\
        --master_port=${MASTER_PORT} \\
        /tmp/train_wrapper.py \\
        pillar2_llama_pathonly.yaml \\
        \$RESUME_ARG
"

echo "Training complete/interrupted: $(date)"
ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -3
