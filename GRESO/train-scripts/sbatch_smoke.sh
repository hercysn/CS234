#!/usr/bin/env bash
#SBATCH --job-name=greso-smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH --account=pasteur
#SBATCH --partition=pasteur
#SBATCH --output=/pasteur2/u/yuhuiz/hercy/GRESO/data-log/greso/sbatch_smoke_%j.out
#SBATCH --error=/pasteur2/u/yuhuiz/hercy/GRESO/data-log/greso/sbatch_smoke_%j.err

set -euo pipefail

export CUDA_VISIBLE_DEVICES=0,1
bash /pasteur2/u/yuhuiz/hercy/GRESO/train-scripts/smoke_qwen_1_5b_2gpu.sh
