#!/usr/bin/env bash
# Sequential smoke (3 steps each) → full training (250 steps each) for all 4 experiments.
# Runs on 2x A6000. All experiments run sequentially.
# Individual experiment failures are logged but do NOT stop the remaining runs.

set -uo pipefail

PYTHON="/pasteur2/u/yuhuiz/miniconda3/envs/justrl_train_clean/bin/python"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export VLLM_ATTENTION_BACKEND=XFORMERS
GPU_NUM=2

JUSTRL_DIR="/pasteur2/u/yuhuiz/hercy/JustRL/train"
GRESO_DIR="/pasteur2/u/yuhuiz/hercy/GRESO"
SCORER="${GRESO_DIR}/train-scripts/scorers/latex_math_justrl.py"
SCORER_DAPO="${GRESO_DIR}/train-scripts/scorers/math_dapo_justrl.py"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-Math-1.5B}"

train_files="['${GRESO_DIR}/data/dapo_math/train_2k.parquet']"
val_files="['${GRESO_DIR}/data/dapo_math/val.parquet','${GRESO_DIR}/data/math500/test.parquet']"

LOG_DIR="${GRESO_DIR}/data-log/grpo_2k"
mkdir -p "$LOG_DIR"

# ── Experiment result tracking ────────────────────────────────────────────────
declare -A EXP_STATUS

record() {
    local name="$1" rc="$2"
    if [ "$rc" -eq 0 ]; then
        EXP_STATUS["$name"]="PASS"
        echo "========== $name: PASSED =========="
    else
        EXP_STATUS["$name"]="FAIL (exit $rc)"
        echo "========== $name: FAILED (exit $rc) =========="
    fi
}

# ── GPU/Ray cleanup between experiments ──────────────────────────────────────
cleanup_ray() {
    local pids
    pids=$(ps -u "$(whoami)" -o pid,cmd 2>/dev/null \
           | grep -E "ray::|WorkerDict|TaskRunner" | grep -v grep | awk '{print $1}') || true
    if [ -n "$pids" ]; then
        echo "[cleanup] Killing stale Ray/verl workers: $pids"
        kill $pids 2>/dev/null || true
        sleep 10
    fi
}

# ── Shared GRESO base args ────────────────────────────────────────────────────
greso_base_args() {
    echo \
    algorithm.adv_estimator=grpo \
    algorithm.kl_ctrl.kl_coef=0.0 \
    data.train_files="$train_files" \
    data.val_files="$val_files" \
    data.train_batch_size=8 \
    data.val_batch_size=8 \
    data.max_prompt_length=1024 \
    data.max_response_length=2560 \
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
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    trainer.n_gpus_per_node=$GPU_NUM \
    trainer.nnodes=1 \
    trainer.project_name=grpo_2k \
    "trainer.logger=['console','tensorboard']"
}

# ── Shared JustRL base args ───────────────────────────────────────────────────
justrl_base_args() {
    echo \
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
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.0 \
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
    reward_model.enable=False \
    trainer.n_gpus_per_node=$GPU_NUM \
    trainer.nnodes=1 \
    trainer.project_name=grpo_2k \
    "trainer.logger=['console','tensorboard']"
}

# ── Runner helpers ────────────────────────────────────────────────────────────
run_greso() {
    local exp_name="$1"; shift
    local ckpt_dir="${GRESO_DIR}/checkpoints/grpo_2k/${exp_name}"
    mkdir -p "$ckpt_dir" "${GRESO_DIR}/tensorboard/grpo_2k/${exp_name}"
    cd "$GRESO_DIR"
    TENSORBOARD_DIR="${GRESO_DIR}/tensorboard/grpo_2k/${exp_name}" \
    "$PYTHON" -u -m verl.trainer.main_ppo \
        $(greso_base_args) \
        trainer.experiment_name="$exp_name" \
        trainer.default_local_dir="$ckpt_dir" \
        "$@" \
        | tee "$LOG_DIR/${exp_name}.log"
}

run_justrl() {
    local exp_name="$1"; shift
    local ckpt_dir="${GRESO_DIR}/checkpoints/grpo_2k/${exp_name}"
    mkdir -p "$ckpt_dir" "${GRESO_DIR}/tensorboard/grpo_2k/${exp_name}"
    cd "$JUSTRL_DIR"
    TENSORBOARD_DIR="${GRESO_DIR}/tensorboard/grpo_2k/${exp_name}" \
    PYTHONPATH="${JUSTRL_DIR}:${PYTHONPATH:-}" \
    "$PYTHON" -u -m verl.trainer.main_ppo \
        $(justrl_base_args) \
        trainer.experiment_name="$exp_name" \
        trainer.default_local_dir="$ckpt_dir" \
        "$@" \
        | tee "$LOG_DIR/${exp_name}.log"
}

# ═════════════════════════════════════════════════════════════════════════════
# SMOKE RUNS (3 steps, no val, no save)
# ═════════════════════════════════════════════════════════════════════════════
cleanup_ray
echo "========== SMOKE: exp1 =========="
run_greso smoke_exp1 \
    +trainer.val_before_train=False \
    trainer.critic_warmup=0 \
    trainer.save_freq=9999 \
    trainer.test_freq=9999 \
    +trainer.max_steps=3 && rc=0 || rc=$?
record "smoke_exp1" $rc

cleanup_ray
echo "========== SMOKE: exp2 =========="
run_greso smoke_exp2 \
    +data.dynamic_filtering=True \
    +data.dynamic_filtering_strategy=all_probabilistic \
    +data.p_easy=0.5 \
    +data.p_hard=0.5 \
    +trainer.val_before_train=False \
    trainer.critic_warmup=0 \
    trainer.save_freq=9999 \
    trainer.test_freq=9999 \
    +trainer.max_steps=3 && rc=0 || rc=$?
record "smoke_exp2" $rc

cleanup_ray
echo "========== SMOKE: exp3 =========="
run_justrl smoke_exp3 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    custom_reward_function.path="$SCORER" \
    custom_reward_function.name=compute_score \
    reward_model.reward_manager=dapo \
    +reward_model.reward_kwargs.max_resp_len=2560 \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=False \
    +reward_model.reward_kwargs.difficulty_weighting.enable=True \
    +reward_model.reward_kwargs.difficulty_weighting.alpha=0.5 \
    trainer.val_before_train=False \
    trainer.save_freq=9999 \
    trainer.test_freq=9999 \
    trainer.total_training_steps=3 \
    trainer.total_epochs=2000 && rc=0 || rc=$?
record "smoke_exp3" $rc

cleanup_ray
echo "========== SMOKE: exp4 =========="
run_justrl smoke_exp4 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    custom_reward_function.path="$SCORER_DAPO" \
    custom_reward_function.name=compute_score \
    reward_model.reward_manager=dapo \
    +reward_model.reward_kwargs.max_resp_len=2560 \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=False \
    +reward_model.reward_kwargs.difficulty_weighting.enable=False \
    trainer.val_before_train=False \
    trainer.save_freq=9999 \
    trainer.test_freq=9999 \
    trainer.total_training_steps=3 \
    trainer.total_epochs=2000 && rc=0 || rc=$?
record "smoke_exp4" $rc

echo "========== Smoke summary =========="
for k in smoke_exp1 smoke_exp2 smoke_exp3 smoke_exp4; do
    echo "  $k: ${EXP_STATUS[$k]:-NOT RUN}"
done

# Check if any smoke failed
smoke_failed=0
for k in smoke_exp1 smoke_exp2 smoke_exp3 smoke_exp4; do
    [[ "${EXP_STATUS[$k]:-FAIL}" != "PASS" ]] && smoke_failed=1
done
if [ "$smoke_failed" -eq 1 ]; then
    echo "WARNING: One or more smoke tests failed. Proceeding with full training anyway."
    echo "         Review the smoke logs in $LOG_DIR before trusting full-run results."
fi

echo "========== All smokes done. Starting full training. =========="

# ═════════════════════════════════════════════════════════════════════════════
# FULL TRAINING (250 steps each)
# ═════════════════════════════════════════════════════════════════════════════
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"

cleanup_ray
echo "========== TRAIN: exp1 =========="
run_greso "exp1_grpo_2k_${TIMESTAMP}" \
    +trainer.val_before_train=True \
    trainer.critic_warmup=0 \
    trainer.save_freq=250 \
    trainer.test_freq=50 \
    +trainer.max_steps=250 && rc=0 || rc=$?
record "train_exp1" $rc

cleanup_ray
echo "========== TRAIN: exp2 =========="
run_greso "exp2_grpo_greso_2k_${TIMESTAMP}" \
    +data.dynamic_filtering=True \
    +data.dynamic_filtering_strategy=all_probabilistic \
    +data.p_easy=0.5 \
    +data.p_hard=0.5 \
    +trainer.val_before_train=True \
    trainer.critic_warmup=0 \
    trainer.save_freq=250 \
    trainer.test_freq=50 \
    +trainer.max_steps=250 && rc=0 || rc=$?
record "train_exp2" $rc

cleanup_ray
echo "========== TRAIN: exp3 =========="
run_justrl "exp3_grpo_diffweight_2k_${TIMESTAMP}" \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.2 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    custom_reward_function.path="$SCORER" \
    custom_reward_function.name=compute_score \
    reward_model.reward_manager=dapo \
    +reward_model.reward_kwargs.max_resp_len=2560 \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=False \
    +reward_model.reward_kwargs.difficulty_weighting.enable=True \
    +reward_model.reward_kwargs.difficulty_weighting.alpha=0.5 \
    trainer.val_before_train=True \
    trainer.save_freq=250 \
    trainer.test_freq=50 \
    trainer.total_training_steps=250 \
    trainer.total_epochs=2000 && rc=0 || rc=$?
record "train_exp3" $rc

cleanup_ray
echo "========== TRAIN: exp4 =========="
run_justrl "exp4_grpo_justrl_2k_${TIMESTAMP}" \
    actor_rollout_ref.actor.optim.lr_warmup_steps=10 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    custom_reward_function.path="$SCORER_DAPO" \
    custom_reward_function.name=compute_score \
    reward_model.reward_manager=dapo \
    +reward_model.reward_kwargs.max_resp_len=2560 \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=False \
    +reward_model.reward_kwargs.difficulty_weighting.enable=False \
    trainer.val_before_train=True \
    trainer.save_freq=250 \
    trainer.test_freq=50 \
    trainer.total_training_steps=250 \
    trainer.total_epochs=2000 && rc=0 || rc=$?
record "train_exp4" $rc

echo ""
echo "========== Final summary =========="
for k in smoke_exp1 smoke_exp2 smoke_exp3 smoke_exp4 train_exp1 train_exp2 train_exp3 train_exp4; do
    echo "  $k: ${EXP_STATUS[$k]:-NOT RUN}"
done
echo "===================================="
