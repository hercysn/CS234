#!/usr/bin/env bash
# Convert FSDP actor checkpoints → HuggingFace format for vLLM inference.
#
# model_merger.py expects a 'huggingface/' subdirectory (containing config.json
# + tokenizer) inside the checkpoint's actor dir.  We copy those files from the
# cached base model, merge the FSDP shards, then save the weights there.
#
# Usage:
#   bash convert_fsdp.sh                  # converts all experiments below
#   bash convert_fsdp.sh exp1 exp3        # converts specific experiments

set -euo pipefail

GRESO_DIR="/pasteur2/u/yuhuiz/hercy/GRESO"
CKPT_DIR="${GRESO_DIR}/checkpoints/grpo_2k"
MERGER="${GRESO_DIR}/scripts/model_merger.py"

BASE_MODEL_15B="/pasteur2/u/yuhuiz/cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"
BASE_MODEL_QWEN3="/pasteur2/u/yuhuiz/cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

# Default base model (Qwen2.5-Math-1.5B)
BASE_MODEL="${BASE_MODEL_15B}"

PYTHON="/pasteur2/u/yuhuiz/miniconda3/envs/justrl_train_clean/bin/python"

# ---------------------------------------------------------------------------
# Experiment → (checkpoint step, base model for config/tokenizer)
# ---------------------------------------------------------------------------
declare -A EXP_STEPS=(
    ["exp1"]="exp1_grpo_2k_20260310_032613/global_step_250"
    ["exp2"]="exp2_grpo_greso_2k_20260310_032613/global_step_250"
    ["exp3"]="exp3_grpo_diffweight_2k_20260310_032613/global_step_250"
    ["exp4"]="exp4_grpo_justrl_2k_20260310_032613/global_step_250"
    ["exp_500step"]="exp_grpo_500step_2k_20260310_063551/global_step_500"
    ["exp_500step_4k"]="exp_grpo_500step_4k_20260310_182819/global_step_500"
    ["exp_reinforce"]="exp_reinforce_pp_250step_2k_20260310_173749/global_step_250"
    ["exp_b8_n4"]="exp_grpo_b8_n4_250step_2k_20260310_180807/global_step_250"
    ["exp_b16_n4"]="exp_grpo_b16_n4_250step_2k_20260310_180807/global_step_250"
    ["exp_b16_n8"]="exp_grpo_b16_n8_250step_2k_20260310_181311/global_step_250"
    # Qwen3-1.7B trained models
    ["qwen3_grpo"]="exp_grpo_qwen3_1.7b_250step_2k_20260310_223543/global_step_250"
    ["qwen3_greso"]="exp_greso_qwen3_1.7b_250step_2k_20260310_225555/global_step_250"
    ["qwen3_diffweight"]="exp_diffweight_qwen3_1.7b_250step_2k_20260311_021714/global_step_250"
    # Ablation: reward signal vs asymmetric clipping (Qwen2.5-Math-1.5B, 250 steps)
    ["expA_ablation"]="exp_grpo_justrl_base_250step_2k_20260317_012826/global_step_250"
    ["expB_ablation"]="exp_grpo_neg_reward_250step_2k_20260317_040516/global_step_250"
    ["expC_ablation"]="exp_grpo_asym_clip_250step_2k_20260317_064020/global_step_250"
)

# Experiments that use Qwen3-1.7B base config/tokenizer instead of Qwen2.5-Math-1.5B
declare -A EXP_BASE_MODEL=(
    ["qwen3_grpo"]="${BASE_MODEL_QWEN3}"
    ["qwen3_greso"]="${BASE_MODEL_QWEN3}"
    ["qwen3_diffweight"]="${BASE_MODEL_QWEN3}"
)

# If args given, only convert those; otherwise all
if [[ $# -gt 0 ]]; then
    TARGETS=("$@")
else
    TARGETS=("${!EXP_STEPS[@]}")
fi

for exp in "${TARGETS[@]}"; do
    if [[ -z "${EXP_STEPS[$exp]+_}" ]]; then
        echo "[SKIP] ${exp}: not in EXP_STEPS (no FSDP conversion needed)"
        continue
    fi
    rel="${EXP_STEPS[$exp]}"
    actor_dir="${CKPT_DIR}/${rel}/actor"
    hf_dir="${actor_dir}/huggingface"

    if [[ ! -d "${actor_dir}" ]]; then
        echo "[SKIP] ${exp}: actor dir not found: ${actor_dir}"
        continue
    fi

    if [[ -f "${hf_dir}/model.safetensors" || -f "${hf_dir}/pytorch_model.bin" ]]; then
        echo "[SKIP] ${exp}: already converted (${hf_dir})"
        continue
    fi

    echo ""
    echo "======================================================"
    echo "Converting: ${exp}  →  ${hf_dir}"

    # 1. Create huggingface/ dir and copy base model config + tokenizer files
    #    Use per-experiment base model if specified, otherwise default to 1.5B
    src_model="${EXP_BASE_MODEL[$exp]:-${BASE_MODEL_15B}}"
    mkdir -p "${hf_dir}"
    cp "${src_model}/config.json"            "${hf_dir}/"
    cp "${src_model}/tokenizer.json"         "${hf_dir}/"
    cp "${src_model}/tokenizer_config.json"  "${hf_dir}/"
    cp "${src_model}/special_tokens_map.json" "${hf_dir}/" 2>/dev/null || true
    cp "${src_model}/vocab.json"             "${hf_dir}/" 2>/dev/null || true
    cp "${src_model}/merges.txt"             "${hf_dir}/" 2>/dev/null || true
    cp "${src_model}/added_tokens.json"      "${hf_dir}/" 2>/dev/null || true
    cp "${src_model}/generation_config.json" "${hf_dir}/" 2>/dev/null || true
    echo "  Copied config + tokenizer from ${src_model##*/} to ${hf_dir}"

    # 2. Merge FSDP shards
    "${PYTHON}" "${MERGER}" --local_dir "${actor_dir}"
    echo "  Merged FSDP shards → ${hf_dir}/pytorch_model.bin (or safetensors)"
    echo "  Done: ${exp}"
done

echo ""
echo "All conversions complete."
