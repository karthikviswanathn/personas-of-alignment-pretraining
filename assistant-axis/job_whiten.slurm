#!/bin/bash
#SBATCH --job-name=axis-whiten
#SBATCH --partition=gpu_h100
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --account=gusr38169
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
AX=/gpfs/work5/0/gusr0688/fair_stuff/personas-of-alignment-pretraining/assistant-axis
cd "$AX"
export HF_HOME=/projects/gusr0688/.cache/huggingface HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
echo "node=$(hostname) gpu=$CUDA_VISIBLE_DEVICES"
"$AX/.venv/bin/python" pipeline/repr_whiten_control.py
echo "DONE"
