#!/bin/bash
#SBATCH --job-name=axis-robust
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --account=gusr38169
#SBATCH --output=logs/%x-%j.out

set -euo pipefail

PROJ=/gpfs/work5/0/gusr0688/fair_stuff/personas-of-alignment-pretraining
AX=$PROJ/assistant-axis
cd "$AX"
PY="$AX/.venv/bin/python"

export HF_HOME=/projects/gusr0688/.cache/huggingface
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "node=$(hostname) gpu=$CUDA_VISIBLE_DEVICES"
"$PY" pipeline/judge_robustness.py
echo "DONE"
