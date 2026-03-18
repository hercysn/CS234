#!/usr/bin/env bash
# Exp4: JustRL-style GRPO (math_dapo scorer, -1/+1 reward, DAPO asymmetric clipping)
#
# Stack  : JustRL verl, DAPORewardManager, math_dapo_justrl.py custom scorer
# Data   : 2k-sample DAPO subset, 1 epoch = 250 steps at batch=8
# Extras : none (pure JustRL baseline)
# GPUs   : 2x A6000
#
# NOTE: custom_reward_function.path is required so that DAPORewardManager uses
# math_dapo for ALL val data sources (including math500 with data_source=
# 'HuggingFaceH4/MATH-500'), not just dapo_math. Without it, the default
# dispatch skips math500 samples and returns a scalar, breaking validation.

set -euo pipefail
set -x

PYTHON="/pasteur2/u/yuhuiz/miniconda3/envs/justrl_train_clean/bin/python"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export VLLM_ATTENTION_BACKEND=XFORMERS
GPU_NUM=2

JUSTRL_DIR="/pasteur2/u/yuhuiz/hercy/JustRL/train"
GRESO_DIR="/pasteur2/u/yuhuiz/hercy/GRESO"
SCORER="${GRESO_DIR}/train-scripts/scorers/math_dapo_justrl.py"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Math-1.5B}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

project_name='grpo_2k'
experiment_name="${EXPERIMENT_NAME:-exp4_grpo_justrl_2k_${TIMESTAMP}}"

CKPT_DIR="${GRESO_DIR}/checkpoints/${project_name}/${experiment_name}"
LOG_DIR="${GRESO_DIR}/data-log/${project_name}"
mkdir -p "$LOG_DIR" "$CKPT_DIR"

train_files="['${GRESO_DIR}/data/dapo_math/train_2k.parquet']"
val_files="['${GRESO_DIR}/data/dapo_math/val.parquet','${GRESO_DIR}/data/math500/test.parquet']"

export PYTHONPATH="${JUSTRL_DIR}:${PYTHONPATH:-}"
export TENSORBOARD_DIR="${GRESO_DIR}/tensorboard/${project_name}/${experiment_name}"
mkdir -p "$TENSORBOARD_DIR"

cd "$JUSTRL_DIR"

"$PYTHON" -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef=0.0 \
    \
    data.train_files="$train_files" \
    data.val_files="$val_files" \
    data.train_batch_size=8 \
    data.max_prompt_length=1024 \
    data.max_response_length=2560 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    +data.use_boxed_suffix_prompt=False \
    \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.65 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.max_num_batched_tokens=16384 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=False \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
    +actor_rollout_ref.rollout.val_kwargs.max_new_tokens=2560 \
    \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    \
    custom_reward_function.path="$SCORER" \
    custom_reward_function.name=compute_score \
    \
    reward_model.enable=False \
    reward_model.reward_manager=dapo \
    +reward_model.reward_kwargs.max_resp_len=2560 \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=False \
    +reward_model.reward_kwargs.difficulty_weighting.enable=False \
    \
    trainer.val_before_train=True \
    trainer.n_gpus_per_node=$GPU_NUM \
    trainer.nnodes=1 \
    trainer.project_name="$project_name" \
    trainer.experiment_name="$experiment_name" \
    trainer.default_local_dir="$CKPT_DIR" \
    "trainer.logger=['console','tensorboard']" \
    trainer.save_freq=250 \
    trainer.test_freq=50 \
    trainer.total_training_steps=250 \
    trainer.total_epochs=2000 \
    | tee "$LOG_DIR/${experiment_name}.log"
