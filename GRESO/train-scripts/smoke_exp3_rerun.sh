#!/usr/bin/env bash
set -euo pipefail
set -x

PYTHON="/pasteur2/u/yuhuiz/miniconda3/envs/justrl_train_clean/bin/python"
export CUDA_VISIBLE_DEVICES="0,1"
export VLLM_ATTENTION_BACKEND=XFORMERS

JUSTRL_DIR="/pasteur2/u/yuhuiz/hercy/JustRL/train"
GRESO_DIR="/pasteur2/u/yuhuiz/hercy/GRESO"
SCORER="${GRESO_DIR}/train-scripts/scorers/latex_math_justrl.py"

train_files="['${GRESO_DIR}/data/dapo_math/train_2k.parquet']"
val_files="['${GRESO_DIR}/data/dapo_math/val.parquet','${GRESO_DIR}/data/math500/test.parquet']"

CKPT_DIR="${GRESO_DIR}/checkpoints/grpo_2k/smoke_exp3"
LOG_DIR="${GRESO_DIR}/data-log/grpo_2k"
export TENSORBOARD_DIR="${GRESO_DIR}/tensorboard/grpo_2k/smoke_exp3"
mkdir -p "$CKPT_DIR" "$TENSORBOARD_DIR" "$LOG_DIR"

export PYTHONPATH="${JUSTRL_DIR}:${PYTHONPATH:-}"
cd "$JUSTRL_DIR"

"$PYTHON" -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_in_reward=False \
    algorithm.kl_ctrl.kl_coef=0.0 \
    data.train_files="$train_files" \
    data.val_files="$val_files" \
    data.train_batch_size=8 \
    data.max_prompt_length=1024 \
    data.max_response_length=2560 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    +data.use_boxed_suffix_prompt=False \
    actor_rollout_ref.model.path=Qwen/Qwen2.5-Math-1.5B \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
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
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    custom_reward_function.path="$SCORER" \
    custom_reward_function.name=compute_score \
    reward_model.enable=False \
    reward_model.reward_manager=dapo \
    +reward_model.reward_kwargs.max_resp_len=2560 \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=False \
    +reward_model.reward_kwargs.difficulty_weighting.enable=True \
    +reward_model.reward_kwargs.difficulty_weighting.alpha=0.5 \
    trainer.val_before_train=False \
    trainer.n_gpus_per_node=2 \
    trainer.nnodes=1 \
    trainer.project_name=grpo_2k \
    trainer.experiment_name=smoke_exp3 \
    trainer.default_local_dir="$CKPT_DIR" \
    "trainer.logger=['console','tensorboard']" \
    trainer.save_freq=9999 \
    trainer.test_freq=9999 \
    trainer.total_training_steps=3 \
    trainer.total_epochs=2000 \
    | tee "$LOG_DIR/smoke_exp3.log"
