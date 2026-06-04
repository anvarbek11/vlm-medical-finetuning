#!/bin/bash
# eval_corrected.sh — Corrected evaluation launcher (v2)
# lmms-eval commit: 6c7cc42a8c52c62d3c1e3f9fba902e1c05c37be5
#
# Usage: bash eval_corrected.sh MODEL_LABEL CHECKPOINT_PATH MODEL_TYPE [BENCHMARKS]
#   MODEL_LABEL     short name, e.g. "A1", "e3", "lfm2-r1"
#   CHECKPOINT_PATH full path to checkpoint directory
#   MODEL_TYPE      llama | lfm2
#   BENCHMARKS      optional space-separated subset: gmai slake path_vqa
#                   default: all three
#
# Token budgets (corrected pipeline — §2.5):
#   GMAI     max_new_tokens=256  (MCQ; no --limit; full 4,550-item benchmark)
#   SLAKE    max_new_tokens=512  (open-ended VQA)
#   PathVQA  max_new_tokens=512 --limit 2000  (open-ended; full 6,719 exceeds walltime)
#
# Note: GMAI intentionally has NO --limit.  The reported corrected_v2 results
# were validated against exactly 4,550 samples (full val split, Table 2.4).
# A --limit 2000 here would truncate the benchmark and produce artificially
# different numbers from those reported in the thesis.
#
# All jobs: 12h walltime, 1 node, 4 GPUs
# Output: ${CLUSTER_HOME}/meditron/evaluation/results/corrected_v2/{MODEL_LABEL}/{benchmark}/

set -euo pipefail

LABEL="${1:?Usage: eval_corrected.sh MODEL_LABEL CHECKPOINT_PATH MODEL_TYPE}"
CKPT="${2:?}"
MTYPE="${3:?MODEL_TYPE must be llama or lfm2}"
BENCHMARKS="${4:-gmai slake path_vqa}"

OUTBASE="${CLUSTER_HOME}/meditron/evaluation/results/corrected_v2"
LOGDIR="${CLUSTER_HOME}/meditron/evaluation/logs"
PYTHONPATH_EVAL="${SCRATCH_ROOT}/lmms-eval-env-v4:${CLUSTER_HOME}/meditron/evaluation/lmms-eval"
EDF="${EDF_FILE}"
WALLTIME="12:00:00"

if [ "$MTYPE" = "llama" ]; then
    MODEL_ARG="llama_vision"
elif [ "$MTYPE" = "lfm2" ]; then
    MODEL_ARG="lfm2_vl"
else
    echo "MODEL_TYPE must be llama or lfm2"; exit 1
fi

declare -A MAX_TOKENS=([gmai]=256 [slake]=512 [path_vqa]=512)
# GMAI: no --limit (full 4,550-item val split; see §2.5 note above)
declare -A LIMIT=([gmai]="" [slake]="" [path_vqa]="--limit 2000")

mkdir -p "$LOGDIR"

for BENCH in $BENCHMARKS; do
    TOK="${MAX_TOKENS[$BENCH]}"
    LIM="${LIMIT[$BENCH]}"
    OUTDIR="$OUTBASE/$LABEL/$BENCH"
    JOBNAME="c0v2-${LABEL}-${BENCH}"

    SCRIPT="${CLUSTER_HOME}/meditron/experiments/c0v2_${LABEL}_${BENCH}.sh"
    cat > "$SCRIPT" << SBATCH
#!/bin/bash
#SBATCH --job-name=${JOBNAME}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=72
#SBATCH --time=${WALLTIME}
#SBATCH --account=${SLURM_ACCOUNT}
#SBATCH --partition=${SLURM_PARTITION}
#SBATCH --output=${LOGDIR}/${JOBNAME}-%j.out
#SBATCH --error=${LOGDIR}/${JOBNAME}-%j.err

echo "=== Campaign0-v2: ${LABEL}/${BENCH} | max_new_tokens=${TOK} ==="
echo "Checkpoint: ${CKPT}"
echo "Date: \$(date)"

srun --cpus-per-task 72 --jobid \$SLURM_JOB_ID -A ${SLURM_ACCOUNT} \\
    --environment ${EDF} bash -c '
    export PYTHONPATH=${PYTHONPATH_EVAL}:\$PYTHONPATH

    python -m lmms_eval \\
        --model ${MODEL_ARG} \\
        --model_args pretrained=${CKPT},device_map=auto \\
        --tasks ${BENCH} \\
        --batch_size 1 \\
        --gen_kwargs max_new_tokens=${TOK} \\
        --log_samples \\
        ${LIM} \\
        --output_path ${OUTDIR}
'

echo "=== Done: \$(date) ==="
SBATCH

    JID=$(sbatch "$SCRIPT" | awk '{print $NF}')
    echo "Submitted ${JOBNAME} → job ${JID}"
done

echo "All benchmarks submitted for $LABEL"
