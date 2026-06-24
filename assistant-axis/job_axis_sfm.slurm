#!/bin/bash
#SBATCH --job-name=axis-sfm
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --account=gusr38169
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

# Usage: sbatch job_axis_sfm.slurm <MODEL> <OUT_DIR> <QCOUNT> <ROLES_FILE> [<TOKENIZER_DIR>]
MODEL="${1:?need MODEL}"
OUT="${2:?need OUT_DIR}"
QCOUNT="${3:-60}"
ROLES_FILE="${4:?need ROLES_FILE}"
# Base models (Exp 2): pass a local model dir (weights + tokenizer with injected chat_template) as MODEL.

PROJ=/gpfs/work5/0/gusr0688/fair_stuff/personas-of-alignment-pretraining
AX=$PROJ/assistant-axis
cd "$AX"
PY="$AX/.venv/bin/python"

export HF_HOME=/projects/gusr0688/.cache/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

ROLES=$(tr '\n' ' ' < "$ROLES_FILE")

echo "=== node: $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "=== MODEL=$MODEL  QCOUNT=$QCOUNT  N_ROLES=$(wc -w <<< "$ROLES") ==="

echo "=== Step 1: generate responses ==="
srun "$PY" pipeline/1_generate.py \
    --model "$MODEL" \
    --roles_dir "$AX/data/roles/instructions" \
    --questions_file "$AX/data/extraction_questions.jsonl" \
    --output_dir "$OUT/responses" \
    --question_count "$QCOUNT" \
    --max_tokens 256 \
    --roles $ROLES

echo "=== Step 2: extract activations ==="
srun "$PY" pipeline/2_activations.py \
    --model "$MODEL" \
    --responses_dir "$OUT/responses" \
    --output_dir "$OUT/activations" \
    --batch_size 16 \
    --roles $ROLES

echo "=== DONE generate + activations for $MODEL ==="
