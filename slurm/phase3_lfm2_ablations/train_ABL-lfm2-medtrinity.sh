#!/bin/bash
#SBATCH --job-name=p3v2-ABL-lfm2-medtrinity
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${CLUSTER_HOME}/meditron/experiments/phase3-v2/logs/p3v2-ABL-lfm2-medtrinity-%j.out
#SBATCH --error=${CLUSTER_HOME}/meditron/experiments/phase3-v2/logs/p3v2-ABL-lfm2-medtrinity-%j.err

# Phase 3 v2 — ABL-lfm2-medtrinity: LFM2-VL-450M, single-dataset ablation
# eff_batch=16 (4 nodes x 4 GPUs x batch=1 x grad_accum=1), max_steps=19076, lr=1e-5

export HF_HOME=${CAPSTOR_HOME}/hf
export WANDB_PROJECT=meditron-phase3-v2-lfm2
export WANDB_NAME=ABL-lfm2-medtrinity-v2-seed42
export WANDB_RUN_GROUP=phase3-v2-lfm2
export WANDB_API_KEY=${WANDB_API_KEY}
export PYTHONNOUSERSITE=1
export NCCL_NET_GDR_LEVEL=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1800

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29648

DATASETS="/axolotl_dataset/medtrinity_conversations_1_formatted"
OUTPUT_DIR="${CAPSTOR_HOME}/models/phase3-v2/ABL-lfm2-medtrinity-v2"
LATEST_CKPT=$(ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)

echo "Phase 3 v2 — ABL-lfm2-medtrinity | max_steps=19076 | warmup=1907"
[ -n "${LATEST_CKPT}" ] && echo "Resuming: ${LATEST_CKPT}" || echo "Starting from scratch"

RESUME_ARG=""
[ -n "${LATEST_CKPT}" ] && RESUME_ARG="--resume_from_checkpoint ${LATEST_CKPT}"

srun --cpus-per-task 72 --jobid $SLURM_JOB_ID -A ${SLURM_ACCOUNT}     --environment ${EDF_FILE} bash -c "
    export PYTHONNOUSERSITE=1
    export NCCL_NET_GDR_LEVEL=0
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    export NCCL_TIMEOUT=1800
    export HF_HOME=${CAPSTOR_HOME}/hf
    pip install --user --quiet --upgrade git+https://github.com/mistralai/mistral-common.git 2>/dev/null
    pip install --user --quiet transformers==4.57.6 2>/dev/null
    python3 ${CLUSTER_HOME}/meditron/training/lfm2/patch_transformers_dep.py
    export PYTHONPATH=\$HOME/.local/lib/python3.12/site-packages:\$PYTHONPATH
    export TRANSFORMERS_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    export WANDB_PROJECT=${WANDB_PROJECT}
    export WANDB_NAME=${WANDB_NAME}
    export WANDB_API_KEY=${WANDB_API_KEY}
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}

    torchrun \\
        --nnodes=4 \\
        --nproc_per_node=4 \\
        --node_rank=\$SLURM_NODEID \\
        --master_addr=${MASTER_ADDR} \\
        --master_port=${MASTER_PORT} \\
        ${CLUSTER_HOME}/meditron/training/lfm2/train_lfm2.py \\
        --datasets \"/axolotl_dataset/medtrinity_conversations_1_formatted\" \\
        --output_dir ${OUTPUT_DIR} \\
        --max_steps 19076 \\
        --warmup_steps 1907 \\
        --batch_size 1 \\
        --grad_accum 1 \\
        --lr 1e-05 \\
        --max_length 4096 \\
        --save_steps 4769 \\
        --save_total_limit 0 \\
        --seed 42 \\
        ${RESUME_ARG}
"
echo "ABL-lfm2-medtrinity complete/interrupted: $(date)"
ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V
