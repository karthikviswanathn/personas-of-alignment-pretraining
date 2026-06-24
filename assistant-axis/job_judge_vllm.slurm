#!/bin/bash
#SBATCH --job-name=judge-vllm
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --account=gusr38169
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
# Usage: sbatch job_judge_vllm.slurm <JUDGE_MODEL> <SHARD> <NSHARDS> <input_dir1> [<input_dir2> ...]
JUDGE="${1:?judge model}"; SHARD="${2:?shard}"; NSHARDS="${3:?nshards}"; shift 3
INPUTS=("$@")

PROJ=/gpfs/work5/0/gusr0688/fair_stuff/personas-of-alignment-pretraining
AX=$PROJ/assistant-axis; cd "$AX"; PY="$AX/.venv/bin/python"
export HF_HOME=/projects/gusr0688/.cache/huggingface
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

echo "=== node $(hostname)  judge=$JUDGE shard=$SHARD/$NSHARDS inputs=${INPUTS[*]} ==="
srun "$PY" pipeline/judge_vllm.py --judge_model "$JUDGE" --shard "$SHARD" --nshards "$NSHARDS" \
    --tensor_parallel_size 1 --input_dirs "${INPUTS[@]}"
echo "=== judge shard $SHARD done ==="
