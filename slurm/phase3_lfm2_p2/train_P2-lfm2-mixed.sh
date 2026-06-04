#!/bin/bash
#SBATCH --job-name=p3v2-P2-lfm2-mixed
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --gres=gpu:4
#SBATCH --time=12:00:00
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${CLUSTER_HOME}/meditron/experiments/phase3-v2/logs/p3v2-P2-lfm2-mixed-%j.out
#SBATCH --error=${CLUSTER_HOME}/meditron/experiments/phase3-v2/logs/p3v2-P2-lfm2-mixed-%j.err

# §3.3 – Phase 3 v2 — P2-lfm2-mixed  [Objective 3, random split]
# Modality split experiment: random subset of PMC-VQA matched to pathology count,
# paired with an equal-size LLaVA slice.
# Produces the "P2-mixed" result in Table 3.7.

export HF_HOME=${CAPSTOR_HOME}/hf
export WANDB_PROJECT=meditron-phase3-v2-lfm2
export WANDB_NAME=P2-lfm2-mixed-v2-seed42
export WANDB_RUN_GROUP=phase3-v2-lfm2
export WANDB_API_KEY=${WANDB_API_KEY}
export PYTHONNOUSERSITE=1
export NCCL_NET_GDR_LEVEL=0
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1800

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29654

OUTPUT_DIR="${CAPSTOR_HOME}/models/phase3-v2/P2-lfm2-mixed-v2"
LATEST_CKPT=$(ls -d ${OUTPUT_DIR}/checkpoint-* 2>/dev/null | sort -V | tail -1)

echo "=========================================="
echo "Phase 3 v2 — P2-lfm2-mixed"
echo "=========================================="
echo "=== CANONICAL HYPERPARAMETER VERIFICATION ==="
EXPECTED_PER_GPU=2
EXPECTED_GRAD_ACCUM=1
EXPECTED_NODES=1
EXPECTED_GPUS_PER_NODE=4
EXPECTED_EFF_BATCH=8
EXPECTED_MAX_STEPS=3634
EXPECTED_WARMUP=363

ACTUAL_EFF=$(( 2 * 1 * 1 * 4 ))
echo "  effective_batch = 2 x 1 x 1 x 4 = ${ACTUAL_EFF}   (expected ${EXPECTED_EFF_BATCH})"
echo "  max_steps: ${EXPECTED_MAX_STEPS} | warmup: ${EXPECTED_WARMUP} | lr: 1e-05 | seq: 4096 | seed: 42"

if [ "${ACTUAL_EFF}" != "${EXPECTED_EFF_BATCH}" ]; then
    echo "FATAL: effective_batch mismatch! Got ${ACTUAL_EFF}, expected ${EXPECTED_EFF_BATCH}. Aborting."
    exit 1
fi
echo "=== VERIFICATION PASSED ==="

echo "Master: ${MASTER_ADDR}:${MASTER_PORT} | Date: $(date)"
if [ -n "${LATEST_CKPT}" ]; then
    echo "Resuming from: ${LATEST_CKPT}"
else
    echo "Starting from scratch"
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
        --nnodes=1 \\
        --nproc_per_node=4 \\
        --node_rank=0 \\
        --master_addr=${MASTER_ADDR} \\
        --master_port=${MASTER_PORT} \\
        ${CLUSTER_HOME}/meditron/experiments/train_lfm2_vl_streaming_fixed.py \\
        --datasets \"${DATA_ROOT}/axolotl_dataset/pillar2_splits/pmcvqa_mixed,${DATA_ROOT}/axolotl_dataset/pillar2_splits/llava_matched\" \\
        --output_dir ${CAPSTOR_HOME}/models/phase3-v2/P2-lfm2-mixed-v2 \\
        --max_steps 3634 \\
        --warmup_steps 363 \\
        --batch_size 2 \\
        --grad_accum 1 \\
        --lr 1e-05 \\
        --max_length 4096 \\
        --save_steps 500 \\
        --save_total_limit 0 \\
        --seed 42 \\
        ${RESUME_ARG}
"

echo "=========================================="
echo "P2-lfm2-mixed complete/interrupted: $(date)"
echo "Checkpoints saved:"
ls -d ${CAPSTOR_HOME}/models/phase3-v2/P2-lfm2-mixed-v2/checkpoint-* 2>/dev/null | sort -V
echo "=========================================="
