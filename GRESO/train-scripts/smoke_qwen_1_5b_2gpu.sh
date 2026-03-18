#!/usr/bin/env bash
# Smoke run: Qwen2.5-Math-1.5B, plain GRPO, 2x A6000, 20 steps
# No GRESO extras (no dynamic filtering, no ttis, no sampling_batch_size).
# Goal: verify rewards are non-collapsed and pred!=null before committing
# to a full run.
#
# Go/no-go criteria:
#   - reward mean > -0.9 by step 10
#   - pred=null < 50% of rollouts
#   - no OOM / no NaN losses
#   - checkpoints saved at step 20

set -euo pipefail
set -x

PYTHON="/pasteur2/u/yuhuiz/miniconda3/envs/justrl_train_clean/bin/python"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export VLLM_ATTENTION_BACKEND=XFORMERS
GPU_NUM=2

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Math-1.5B}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

project_name='greso'
experiment_name="${EXPERIMENT_NAME:-smoke_qwen_1_5b_2gpu_${TIMESTAMP}}"

CKPT_DIR="${REPO_DIR}/checkpoints/${project_name}/${experiment_name}"
LOG_DIR="${REPO_DIR}/data-log/${project_name}"
mkdir -p "$LOG_DIR" "$CKPT_DIR"

train_files="['${REPO_DIR}/data/dapo_math/train_split.parquet']"
test_files="['${REPO_DIR}/data/dapo_math/val.parquet','${REPO_DIR}/data/math500/test.parquet']"

cd "$REPO_DIR"

"$PYTHON" -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.0 \
    \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=8 \
    data.val_batch_size=8 \
    data.max_prompt_length=1536 \
    data.max_response_length=2560 \
    \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.val_kwargs.n=2 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0 \
    +actor_rollout_ref.rollout.seed=42 \
    \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    \
    trainer.n_gpus_per_node=$GPU_NUM \
    trainer.nnodes=1 \
    trainer.project_name="$project_name" \
    trainer.experiment_name="$experiment_name" \
    trainer.default_local_dir="$CKPT_DIR" \
    "trainer.logger=['console','tensorboard']" \
    +trainer.val_before_train=True \
    trainer.critic_warmup=0 \
    trainer.save_freq=20 \
    trainer.test_freq=10 \
    +trainer.max_steps=20 \
    trainer.total_epochs=2000 \
    | tee "$LOG_DIR/${experiment_name}.log"
