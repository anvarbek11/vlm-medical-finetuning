#!/bin/bash
#SBATCH --job-name=p3v2-B1-fixed-v2
#SBATCH --nodes=4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${CLUSTER_HOME}/meditron/experiments/phase3-v2/logs/p3v2-B1-fixed-v2-%j.out
#SBATCH --error=${CLUSTER_HOME}/meditron/experiments/phase3-v2/logs/p3v2-B1-fixed-v2-%j.err

# §3.1 – B1-fixed-v2: LFM2-VL-450M conservative cell (lfm2-mixed, GMAI 24.73%)
# Collator-masking-fixed retrain; only change from deprecated B1:
# LFM2DataCollator correctly masks all non-assistant tokens as -100.
#
# Dataset: PMC-VQA (61,041) + LLaVA-Instruct (624,252) = 685,293 total
# effective_batch = 1 x 4 (grad_accum) x 4 (GPUs) x 4 (nodes) = 64
# max_steps = 685,293 / 64 = 10,708  (1 epoch)
# Resume: re-submit; auto-detects latest checkpoint.

export HF_HOME=${CAPSTOR_HOME}/hf
export WANDB_PROJECT=meditron-phase3-v2-lfm2
export WANDB_NAME=B1-fixed-v2-seed42
export WANDB_RUN_GROUP=phase3-v2-lfm2
export WANDB_API_KEY=${WANDB_API_KEY}
export PYTHONNOUSERSITE=1
export NCCL_NET_GDR_LEVEL=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1800

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29640

OUTPUT_DIR="${CAPSTOR_HOME}/models/campaign-B-v2/B1-fixed-v2"
LATEST_CKPT=$(ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)

echo "=========================================="
echo "B1-fixed-v2 [lfm2-mixed, COLLATOR-FIXED]"
echo "  effective_batch = 1 x 4 x 4 x 4 = 64 | max_steps=10708 | lr=1e-5 | seq=4096"
echo "Master: ${MASTER_ADDR}:${MASTER_PORT} | Date: $(date)"
if [ -n "${LATEST_CKPT}" ]; then echo "Resuming from: ${LATEST_CKPT}"; else echo "Starting from scratch"; fi
echo "=========================================="

ACTUAL_EFF=$(( 1 * 4 * 4 * 4 ))
if [ "${ACTUAL_EFF}" != "64" ]; then
    echo "FATAL: effective_batch mismatch (${ACTUAL_EFF} != 64). Aborting."
    exit 1
fi

RESUME_ARG=""
if [ -n "${LATEST_CKPT}" ]; then
    RESUME_ARG="--resume_from_checkpoint ${LATEST_CKPT}"
fi

srun --cpus-per-task 72 --jobid $SLURM_JOB_ID -A ${SLURM_ACCOUNT} \
    --environment ${EDF_FILE} bash -c "
    export PYTHONNOUSERSITE=1
    export NCCL_NET_GDR_LEVEL=0
    export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
    export NCCL_TIMEOUT=1800
    export HF_HOME=${CAPSTOR_HOME}/hf
    pip install --user --quiet --upgrade git+https://github.com/mistralai/mistral-common.git 2>/dev/null
    pip install --user --quiet transformers==4.57.6 2>/dev/null
    python3 ${CLUSTER_HOME}/meditron/experiments/campaign-B/patch_transformers_dep.py
    export PYTHONPATH=\$HOME/.local/lib/python3.12/site-packages:\$PYTHONPATH
    export TRANSFORMERS_OFFLINE=1
    export HF_DATASETS_OFFLINE=1
    export WANDB_PROJECT=${WANDB_PROJECT}
    export WANDB_NAME=${WANDB_NAME}
    export WANDB_RUN_GROUP=${WANDB_RUN_GROUP}
    export WANDB_API_KEY=${WANDB_API_KEY}
    export MASTER_ADDR=${MASTER_ADDR}
    export MASTER_PORT=${MASTER_PORT}

    torchrun \\
        --nnodes=4 \\
        --nproc_per_node=4 \\
        --node_rank=\$SLURM_NODEID \\
        --master_addr=${MASTER_ADDR} \\
        --master_port=${MASTER_PORT} \\
        ${CLUSTER_HOME}/meditron/experiments/train_lfm2_vl_streaming_fixed.py \\
        --datasets \"${DATA_ROOT}/axolotl_dataset/PMC_VQA,${DATA_ROOT}/axolotl_dataset/llava_instruct\" \\
        --output_dir ${CAPSTOR_HOME}/models/campaign-B-v2/B1-fixed-v2 \\
        --max_steps 10708 \\
        --warmup_steps 1071 \\
        --batch_size 1 \\
        --grad_accum 4 \\
        --lr 1e-05 \\
        --max_length 4096 \\
        --save_steps 2000 \\
        --save_total_limit 0 \\
        --seed 42 \\
        ${RESUME_ARG}
"

echo "p3v2-B1-fixed-v2 done: $(date)"
ls -d ${CAPSTOR_HOME}/models/campaign-B-v2/B1-fixed-v2/checkpoint-* 2>/dev/null | sort -V
