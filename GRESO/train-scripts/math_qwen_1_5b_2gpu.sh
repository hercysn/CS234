#!/usr/bin/env bash
# Training script for Qwen2.5-Math-1.5B on DAPO-Math-17K-cleaned
# Hardware target: 2x NVIDIA RTX A6000 (48 GB each)
# Adapted from: train-scripts/math_qwen_1_5b_dm_greso.sh (4x H100 original)
#
# Key changes vs the original 4-GPU script:
#   - GPU_NUM: 4 → 2
#   - train_batch_size: 32 → 16  (scales with GPU count)
#   - real_train_batch_size: 256 → 128
#   - sampling_batch_size: 384 → 192
#   - ppo_mini_batch_size: 64 → 32
#   - ppo_micro_batch_size_per_gpu: 8 → 4  (keeps per-GPU memory safe)
#   - max_response_length: 2560 → 3072  (A6000 48GB gives headroom)
#   - gpu_memory_utilization: 0.6 → 0.65
#   - logger: wandb → tensorboard (no wandb dependency needed)
#   - val_before_train: True (so we have a baseline at step 0)
#   - CUDA_VISIBLE_DEVICES exposed for easy GPU selection

set -euo pipefail
set -x

# ── Python environment ───────────────────────────────────────────────────────
# Use the justrl conda env which has all required packages (tensordict, verl, etc.)
PYTHON="/pasteur2/u/yuhuiz/miniconda3/envs/justrl_train_clean/bin/python"

# ── GPU selection ────────────────────────────────────────────────────────────
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
GPU_NUM=2

# vLLM attention backend (XFORMERS is more broadly compatible than Flash-Attn
# on A6000 with older CUDA; switch to FLASH_ATTN if your env supports it)
export VLLM_ATTENTION_BACKEND=XFORMERS

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Math-1.5B}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

project_name='greso'
experiment_name="${EXPERIMENT_NAME:-math_qwen_1_5b_2gpu_${TIMESTAMP}}"

CKPT_DIR="${REPO_DIR}/checkpoints/${project_name}/${experiment_name}"
LOG_DIR="${REPO_DIR}/data-log/${project_name}"
mkdir -p "$LOG_DIR" "$CKPT_DIR"

# ── Data ─────────────────────────────────────────────────────────────────────
# Training : data/dapo_math/train_split.parquet  (17617 rows, GRESO prompt)
# Val      : data/dapo_math/val.parquet           (300 held-out DAPO rows)
#          + data/math500/test.parquet             (500 OOD — in-dist for MATH500)
#          + data/aime2024/test.parquet            (30 OOD — hard competition)
#
# Two-tier val strategy (matches JustRL + GRESO combined approach):
#   - DAPO val: same problem distribution as training → tracks raw reward/acc
#   - MATH500 + AIME: OOD benchmarks → tracks generalisation
#
# Run once to prepare all files:
#   $PYTHON examples/data_preprocess/prep_eval_datasets.py      # math500, aime2024
#   # DAPO split already done; files are in data/dapo_math/

train_files="['${REPO_DIR}/data/dapo_math/train_split.parquet']"
test_files="['${REPO_DIR}/data/dapo_math/val.parquet','${REPO_DIR}/data/math500/test.parquet','${REPO_DIR}/data/aime2024/test.parquet']"

# ── Launch ───────────────────────────────────────────────────────────────────
cd "$REPO_DIR"

"$PYTHON" -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.000 \
    \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=16 \
    data.val_batch_size=8 \
    data.max_prompt_length=1536 \
    data.max_response_length=3072 \
    +data.dynamic_filtering=True \
    +data.dynamic_filtering_strategy=all_probabilistic \
    +data.p_easy=0.5 \
    +data.p_hard=0.5 \
    +data.target_zero_variance=0.25 \
    +data.sampling_batch_size=192 \
    +data.real_train_batch_size=128 \
    \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.00 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=32 \
    actor_rollout_ref.rollout.val_kwargs.n=4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1 \
    \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=32 \
    \
    +ttis.type=dynamic_sampling \
    \
    trainer.n_gpus_per_node=$GPU_NUM \
    trainer.nnodes=1 \
    trainer.project_name="$project_name" \
    trainer.experiment_name="$experiment_name" \
    trainer.default_local_dir="$CKPT_DIR" \
    "trainer.logger=['console','tensorboard']" \
    +trainer.val_before_train=True \
    trainer.critic_warmup=0 \
    trainer.save_freq=50 \
    trainer.test_freq=50 \
    +trainer.max_steps=1001 \
    trainer.total_epochs=2000 \
    | tee "$LOG_DIR/${experiment_name}.log"
