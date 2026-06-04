#!/bin/bash
#SBATCH --job-name=MIX-llama-83-shuffled
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${CLUSTER_HOME}/meditron/experiments/mixing-sweep/logs/MIX-llama-83-shuffled-%j.out
#SBATCH --error=${CLUSTER_HOME}/meditron/experiments/mixing-sweep/logs/MIX-llama-83-shuffled-%j.err

# §3.2 – MIX-llama-83-shuffled: threshold verification experiment
# Same composition as MIX-llama-83 (83% LLaVA) but LLaVA subset drawn with
# random.Random(seed=42).shuffle() instead of select(range(305206)).
# Tests quantity hypothesis vs specific-samples hypothesis for the 71→83 GMAI jump.
# GMAI 47.38% (Threshold controls, Table 3.x)

export HF_HOME=${CAPSTOR_HOME}/hf
export PYTHONNOUSERSITE=1
export NCCL_NET_GDR_LEVEL=0
export WANDB_API_KEY=${WANDB_API_KEY}

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29524
OUTPUT_DIR="${CAPSTOR_HOME}/models/mixing-sweep/MIX-llama-83-shuffled"
LATEST_CKPT=$(ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)

echo "MIX-llama-83-shuffled: threshold verification | max_steps=22890 (1 epoch)"
[ -n "${LATEST_CKPT}" ] && echo "Resuming: ${LATEST_CKPT}" || echo "Starting from scratch"

srun --cpus-per-task 72 --jobid $SLURM_JOB_ID -A ${SLURM_ACCOUNT} \
    --environment ${EDF_NCCL_FILE} bash -c "
    export PYTHONNOUSERSITE=1
    export NCCL_NET_GDR_LEVEL=0
    export WANDB_API_KEY=${WANDB_API_KEY}
    export WANDB_PROJECT=meditron-mixing-sweep
    export WANDB_NAME=MIX-llama-83-shuffled-seed42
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
        ${CLUSTER_HOME}/meditron/training/llama/mixing_sweep/MIX-llama-83-shuffled.yaml \
        \$RESUME_ARG
"

echo "MIX-llama-83-shuffled complete/interrupted: $(date)"
ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V
