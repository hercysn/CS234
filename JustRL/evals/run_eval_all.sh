#!/usr/bin/env bash
# Run full evaluation pipeline for all trained checkpoints.
#
# Steps per checkpoint:
#   1. Convert FSDP → HF  (skipped if already done)
#   2. Generate responses  (gen_vllm_local.py, skipped per-task if .jsonl exists)
#   3. Grade with CompassVerifier-3B  (grade_local.py)
#
# Usage:
#   bash run_eval_all.sh                   # evaluate all experiments
#   bash run_eval_all.sh exp1 exp3         # evaluate specific experiments
#   GPUS=0,1,2,3 bash run_eval_all.sh     # use specific GPUs for generation
#   CV_GPU=1 bash run_eval_all.sh          # GPU for CompassVerifier grading

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GRESO_DIR="/pasteur2/u/yuhuiz/hercy/GRESO"
CKPT_DIR="${GRESO_DIR}/checkpoints/grpo_2k"
EVAL_ROOT="${SCRIPT_DIR}/eval_outputs"

PYTHON="/pasteur2/u/yuhuiz/miniconda3/envs/justrl_train_clean/bin/python"
GPUS="${GPUS:-0,1,2,3,4,5,6,7}"
CV_GPU="${CV_GPU:-0}"
MAX_N="${MAX_N:-}"      # optional seed cap, e.g. MAX_N=8 for faster eval
NO_THINK="${NO_THINK:-}"      # set to 1 to disable thinking mode (Qwen3)
MAX_TOKENS="${MAX_TOKENS:-}"  # override max generation tokens, e.g. MAX_TOKENS=4096

# ---------------------------------------------------------------------------
# Experiment → (hf model dir relative to actor/)  mapping
# ---------------------------------------------------------------------------
declare -A EXP_ACTOR=(
    ["exp1"]="exp1_grpo_2k_20260310_032613/global_step_250/actor"
    ["exp2"]="exp2_grpo_greso_2k_20260310_032613/global_step_250/actor"
    ["exp3"]="exp3_grpo_diffweight_2k_20260310_032613/global_step_250/actor"
    ["exp4"]="exp4_grpo_justrl_2k_20260310_032613/global_step_250/actor"
    ["base"]="/pasteur2/u/yuhuiz/cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"
    ["base_qwen3"]="/pasteur2/u/yuhuiz/cache/huggingface/hub/models--Qwen--Qwen3-1.7B/snapshots/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    ["base_math7b"]="/pasteur2/u/yuhuiz/cache/huggingface/hub/models--Qwen--Qwen2.5-Math-7B-Instruct/snapshots/ef9926d75ab1d54532f6a30dd5e760355eb9aa4d"
    ["exp_500step"]="exp_grpo_500step_2k_20260310_063551/global_step_500/actor"
    ["exp_500step_4k"]="exp_grpo_500step_4k_20260310_182819/global_step_500/actor"
    ["exp_reinforce"]="exp_reinforce_pp_250step_2k_20260310_173749/global_step_250/actor"
    ["exp_b8_n4"]="exp_grpo_b8_n4_250step_2k_20260310_180807/global_step_250/actor"
    ["exp_b16_n4"]="exp_grpo_b16_n4_250step_2k_20260310_180807/global_step_250/actor"
    ["exp_b16_n8"]="exp_grpo_b16_n8_250step_2k_20260310_181311/global_step_250/actor"
    # Qwen3-1.7B trained models (evaluated with --no_think)
    ["qwen3_grpo"]="exp_grpo_qwen3_1.7b_250step_2k_20260310_223543/global_step_250/actor"
    ["qwen3_greso"]="exp_greso_qwen3_1.7b_250step_2k_20260310_225555/global_step_250/actor"
    ["qwen3_diffweight"]="exp_diffweight_qwen3_1.7b_250step_2k_20260311_021714/global_step_250/actor"
    # Ablation: reward signal vs asymmetric clipping (Qwen2.5-Math-1.5B, 250 steps)
    ["expA_ablation"]="exp_grpo_justrl_base_250step_2k_20260317_012826/global_step_250/actor"
    ["expB_ablation"]="exp_grpo_neg_reward_250step_2k_20260317_040516/global_step_250/actor"
    ["expC_ablation"]="exp_grpo_asym_clip_250step_2k_20260317_064020/global_step_250/actor"
)

# Experiments that require --no_think (Qwen3 models: base and RL-trained)
NO_THINK_EXPS=" base_qwen3 qwen3_grpo qwen3_greso qwen3_diffweight "

if [[ $# -gt 0 ]]; then
    TARGETS=("$@")
else
    TARGETS=("${!EXP_ACTOR[@]}")
fi

# ---------------------------------------------------------------------------
# Step 0: Convert FSDP → HF for all requested experiments
# ---------------------------------------------------------------------------
echo "======================================================"
echo "Step 0: FSDP → HF conversion"
bash "${SCRIPT_DIR}/convert_fsdp.sh" "${TARGETS[@]}"

# ---------------------------------------------------------------------------
# Steps 1-2: Generate + Grade per experiment
# ---------------------------------------------------------------------------
for exp in "${TARGETS[@]}"; do
    rel="${EXP_ACTOR[$exp]}"
    if [[ "${rel}" = /* ]]; then
        model_dir="${rel}"          # absolute path (e.g. base HF model)
    else
        model_dir="${CKPT_DIR}/${rel}/huggingface"
    fi
    out_dir="${EVAL_ROOT}/${exp}"

    if [[ ! -d "${model_dir}" ]]; then
        echo "[SKIP] ${exp}: HF model not found at ${model_dir}"
        continue
    fi

    echo ""
    echo "======================================================"
    echo "Experiment: ${exp}"
    echo "  Model  : ${model_dir}"
    echo "  OutDir : ${out_dir}"

    # Step 1: Generate
    # Determine per-experiment no_think and max_tokens
    use_no_think=""
    use_max_tokens="${MAX_TOKENS:-}"
    if [[ -n "${NO_THINK}" ]] || [[ "${NO_THINK_EXPS}" == *" ${exp} "* ]]; then
        use_no_think="--no_think"
        use_max_tokens="${use_max_tokens:-4096}"
    fi
    echo "  [gen] generating responses...${use_no_think:+ (no_think)} MNT=${use_max_tokens:-16384}"
    "${PYTHON}" "${SCRIPT_DIR}/gen_vllm_local.py" \
        --model   "${model_dir}" \
        --out_dir "${out_dir}" \
        --gpus    "${GPUS}" \
        ${MAX_N:+--max_n "${MAX_N}"} \
        ${use_no_think} \
        ${use_max_tokens:+--max_tokens "${use_max_tokens}"}

    # Step 2: Grade
    echo "  [grade] grading with CompassVerifier-3B..."
    "${PYTHON}" "${SCRIPT_DIR}/grade_local.py" \
        --eval_dir "${out_dir}" \
        --out_file "${out_dir}/grading_results.json" \
        --cv_gpu   "${CV_GPU}"

    echo "  Results saved to ${out_dir}/grading_results.json"
done

# ---------------------------------------------------------------------------
# Summary across all experiments
# ---------------------------------------------------------------------------
echo ""
echo "======================================================"
echo "Summary of all grading results:"
for exp in "${TARGETS[@]}"; do
    result_file="${EVAL_ROOT}/${exp}/grading_results.json"
    if [[ -f "${result_file}" ]]; then
        avg=$(python3 -c "
import json, sys
data = json.load(open('${result_file}'))
scores = [r['pass_at_1_avg_n'] for r in data]
print(f'{sum(scores)/len(scores):.4f}  (over {len(scores)} tasks)')
")
        echo "  ${exp:20}  avg pass@1 = ${avg}"
    fi
done

echo ""
echo "Done."
