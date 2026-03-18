#!/usr/bin/env bash
# Exp2: GRPO + GRESO dynamic filtering trick
#
# Stack  : GRESO verl, NaiveRewardManager, latex_math default scorer
# Data   : 2k-sample DAPO subset
# Extras : dynamic filtering (all_probabilistic, p_easy=0.5, p_hard=0.5)
#          Filters all-correct and all-wrong groups probabilistically,
#          keeping only groups with mixed outcomes (non-zero GRPO variance).
# GPUs   : 2x A6000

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

project_name='grpo_2k'
experiment_name="${EXPERIMENT_NAME:-exp2_grpo_greso_2k_${TIMESTAMP}}"

CKPT_DIR="${REPO_DIR}/checkpoints/${project_name}/${experiment_name}"
LOG_DIR="${REPO_DIR}/data-log/${project_name}"
mkdir -p "$LOG_DIR" "$CKPT_DIR"

train_files="['${REPO_DIR}/data/dapo_math/train_2k.parquet']"
val_files="['${REPO_DIR}/data/dapo_math/val.parquet','${REPO_DIR}/data/math500/test.parquet']"

export TENSORBOARD_DIR="${REPO_DIR}/tensorboard/${project_name}/${experiment_name}"
mkdir -p "$TENSORBOARD_DIR"

cd "$REPO_DIR"

"$PYTHON" -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.0 \
    \
    data.train_files="$train_files" \
    data.val_files="$val_files" \
    data.train_batch_size=8 \
    data.val_batch_size=8 \
    data.max_prompt_length=1024 \
    data.max_response_length=2560 \
    +data.dynamic_filtering=True \
    +data.dynamic_filtering_strategy=all_probabilistic \
    +data.p_easy=0.5 \
    +data.p_hard=0.5 \
    \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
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
    trainer.save_freq=250 \
    trainer.test_freq=50 \
    +trainer.max_steps=250 \
    trainer.total_epochs=2000 \
    | tee "$LOG_DIR/${experiment_name}.log"
