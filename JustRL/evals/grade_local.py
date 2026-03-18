"""
Adapted from grade.py — adds --eval_dir and --out_file arguments.
Grades all *.jsonl files in the given directory; reports per-task mean_score
(= Pass@1 averaged over N responses) using hybrid rule-based + CompassVerifier-3B.

Usage:
    python grade_local.py --eval_dir eval_outputs/exp1
"""

import os
import argparse
import json
import re
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from utils import grade_answer_verl

# --------------------------------------------------------------------------- #
#  CompassVerifier-3B prompt (identical to grade.py)                         #
# --------------------------------------------------------------------------- #
CV_PROMPT = """
Please as a grading expert, judge whether the final answers given by the candidates below are consistent with the standard answers, that is, whether the candidates answered correctly.
Here are some evaluation criteria:
1. Please refer to the given standard answer. You don't need to re-generate the answer to the question because the standard answer has been given. You only need to judge whether the candidate's answer is consistent with the standard answer according to the form of the question. THE STANDARD ANSWER IS ALWAYS CORRECT AND THE QUESTION IS PERFECTLY VALID. NEVER QUESTION THEM.
2. ONLY compare the FINAL ANSWER - COMPLETELY IGNORE any potential errors in the REASONING PROCESSES.
3. Some answers may be expressed in different ways, such as some answers may be a mathematical expression, some answers may be a textual description, as long as the meaning expressed is the same. Before making a judgment, please understand the question and the standard answer first, and then judge whether the candidate's answer is correct.
4. Some answers may consist of multiple items, such as multiple-choice questions, multiple-select questions, fill-in-the-blank questions, etc. Regardless of the question type, the final answer will be considered correct as long as it matches the standard answer, regardless of whether the reasoning process is correct. For multiple-select questions and multi-blank fill-in-the-blank questions, all corresponding options or blanks must be answered correctly and match the standard answer exactly to be deemed correct.
5. If the prediction is given with \\boxed{{}}, please ignore the \\boxed{{}} and only judge whether the candidate's answer is consistent with the standard answer.
6. If the candidate's answer is invalid (e.g., incomplete (cut off mid-response), lots of unnormal repetitive content, or irrelevant to the question, saying it can't answer the question because some irresistible factors, like ethical issues, no enough information, etc.), select option C (INVALID).Please judge whether the following answers are consistent with the standard answer based on the above criteria. Grade the predicted answer of this new question as one of:
A: CORRECT
B: INCORRECT
C: INVALID
Just return the letters "A", "B", or "C", with no text around it.
Here is your task. Simply reply with either CORRECT, INCORRECT, or INVALID. Don't apologize or correct yourself if there was a mistake; we are just trying to grade the answer.
<Original Question Begin>:
{question}
<Original Question End>
<Standard Answer Begin>:
{gold_answer}
<Standard Answer End>
<Candidate's Answer Begin>:
{llm_response}
<Candidate's Answer End>
Judging the correctness of the candidate's answer:
"""

CV_MODEL = "opencompass/CompassVerifier-3B"


def resolve_gpu_token(gpu_arg: str) -> str:
    token = gpu_arg.strip()
    visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    if not visible:
        return token
    if token in visible:
        return token
    if token.isdigit():
        idx = int(token)
        if 0 <= idx < len(visible):
            return visible[idx]
    raise ValueError(
        f"Requested GPU '{token}' is incompatible with CUDA_VISIBLE_DEVICES={','.join(visible)}"
    )


# --------------------------------------------------------------------------- #
#  Helpers (unchanged from grade.py)                                          #
# --------------------------------------------------------------------------- #
def process_jsonl_file(file_name):
    results = []
    with open(file_name) as f:
        for line in f:
            data = json.loads(line)
            id_ = int(data["example_id"])
            while len(results) <= id_:
                results.append({"gt": None, "responses": [], "question": ""})
            results[id_]["gt"] = data["answer"]
            results[id_]["responses"].append(data["response"])
            if not results[id_]["question"]:
                results[id_]["question"] = data.get("prompt", "")
    return results


def parse_n_from_filename(filename):
    m = re.search(r"_n(\d+)-MNT", filename)
    return int(m.group(1)) if m else None


def grade_file(file_path: Path, cv_tokenizer, cv_model, cv_sampling):
    task_name = file_path.stem.split("_")[0].upper()

    df       = process_jsonl_file(file_path)
    num_pred = len(df[0]["responses"]) if df else 1

    # --- First pass: rule-based ------------------------------------------ #
    rule_based_scores = []
    all_model_inputs  = []
    all_responses     = []
    all_ground_truths = []

    for row in df:
        for resp in row["responses"]:
            rule_score = grade_answer_verl(resp, row["gt"])
            rule_based_scores.append(rule_score)
            if not rule_score:
                prompt_text = CV_PROMPT.format(
                    question=row["question"],
                    gold_answer=row["gt"],
                    llm_response=resp,
                )
                all_model_inputs.append(prompt_text)
                all_responses.append(resp)
                all_ground_truths.append(row["gt"])

    # --- Second pass: CompassVerifier-3B for remaining ------------------- #
    if all_model_inputs:
        formatted = [
            cv_tokenizer.apply_chat_template(
                [{"role": "user", "content": t}],
                add_generation_prompt=True,
                tokenize=False,
            )
            for t in all_model_inputs
        ]
        outputs = cv_model.generate(formatted, cv_sampling)
        model_based_scores = ["A" == o.outputs[0].text.strip() for o in outputs]
    else:
        model_based_scores = []

    # --- Combine --------------------------------------------------------- #
    final_scores = []
    mi = 0
    for rs in rule_based_scores:
        if rs:
            final_scores.append(True)
        else:
            final_scores.append(model_based_scores[mi])
            mi += 1

    # --- Metrics (per-task) --------------------------------------------- #
    avg_scores = [
        sum(final_scores[i : i + num_pred]) / num_pred
        for i in range(0, len(final_scores), num_pred)
    ]

    mean_score = sum(avg_scores) / len(avg_scores)

    without_boxed = sum(
        1 for row in df for resp in row["responses"] if "boxed" not in resp
    )

    return {
        "task":              task_name,
        "file":              file_path.name,
        "n_problems":        len(df),
        "n_per_problem":     num_pred,
        "pass_at_1_avg_n":   round(mean_score, 4),
        "format_errors":     without_boxed,
    }


# --------------------------------------------------------------------------- #
#                                   main                                      #
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_dir", required=True, help="Directory with *.jsonl generation outputs")
    parser.add_argument("--out_file", default=None,  help="JSON output file (default: <eval_dir>/grading_results.json)")
    parser.add_argument("--cv_gpu",   default="0",   help="GPU id for CompassVerifier-3B")
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    out_file = Path(args.out_file) if args.out_file else eval_dir / "grading_results.json"
    jsonl_files = sorted(eval_dir.glob("*.jsonl"))
    if not jsonl_files:
        print(f"No .jsonl files found in {eval_dir}")
        return

    cv_gpu = resolve_gpu_token(args.cv_gpu)
    print(f"Loading CompassVerifier-3B on GPU {cv_gpu}...")
    os.environ["CUDA_VISIBLE_DEVICES"] = cv_gpu
    os.environ["VLLM_USE_V1"] = "0"
    cv_tokenizer = AutoTokenizer.from_pretrained(CV_MODEL)
    cv_model     = LLM(model=CV_MODEL, tensor_parallel_size=1)
    cv_sampling  = SamplingParams(temperature=0.0, max_tokens=2048)

    all_results = []
    for fp in jsonl_files:
        print(f"\nGrading {fp.name} ...")
        result = grade_file(fp, cv_tokenizer, cv_model, cv_sampling)
        all_results.append(result)
        print(f"  {result['task']:20s}  pass@1(avg@{result['n_per_problem']}) = {result['pass_at_1_avg_n']:.4f}  "
              f"({result['n_problems']} problems × {result['n_per_problem']} responses)")

    # Summary table
    print("\n" + "="*60)
    print(f"{'Task':<20} {'N':>4} {'Pass@1(avg@N)':>14}")
    print("-"*40)
    total = 0.0
    for r in all_results:
        print(f"{r['task']:<20} {r['n_per_problem']:>4} {r['pass_at_1_avg_n']:>14.4f}")
        total += r["pass_at_1_avg_n"]
    print("-"*40)
    print(f"{'Average':<20} {'':>4} {total/len(all_results):>14.4f}")

    with out_file.open("w") as f:
        json.dump(all_results, f, indent=4)
    print(f"\nSaved → {out_file}")


if __name__ == "__main__":
    main()
