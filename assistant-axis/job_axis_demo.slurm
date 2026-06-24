#!/bin/bash
#SBATCH --job-name=axis-demo
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --account=gusr38169
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

PROJ=/gpfs/work5/0/gusr0688/fair_stuff/personas-of-alignment-pretraining
AX=$PROJ/assistant-axis
cd "$AX"

# --- uv venv (this project's env: torch 2.9 + cu128, vllm 0.13, transformers 4.57) ---
PY="$AX/.venv/bin/python"

# --- offline + shared HF cache (compute nodes have no internet) ---
export HF_HOME=/projects/gusr0688/.cache/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

MODEL="unsloth/Llama-3.2-1B-Instruct"
OUT="$AX/outputs/llama-3.2-1b"
ROLES="default pirate scientist poet detective chef philosopher comedian vampire hacker warrior"
QCOUNT="${1:-20}"

echo "=== node: $(hostname) ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "=== MODEL=$MODEL  QCOUNT=$QCOUNT ==="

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
    --batch_size 32 \
    --roles $ROLES

echo "=== DONE generate + activations ==="
