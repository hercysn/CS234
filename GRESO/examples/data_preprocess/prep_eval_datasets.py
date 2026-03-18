"""
Standalone eval dataset preprocessor — no verl dependency.
Produces parquet files in the same schema as GRESO's training data.

Datasets prepared:
  data/math500/test.parquet   — HuggingFaceH4/MATH-500
  data/aime2024/test.parquet  — HuggingFaceH4/aime_2024

Usage (from GRESO repo root):
  python examples/data_preprocess/prep_eval_datasets.py
"""

import os
import datasets

# Same prompt template used by GRESO's training scripts.
PROMPT_TEMPLATE = (
    "Please solve the following math problem: {problem}. "
    "The assistant first thinks about the reasoning process step by step "
    "and then provides the user with the answer. "
    "Return the final answer in \\boxed{{}} tags, for example \\boxed{{1}}. "
    "Let's solve this step by step. "
)

REPO_ROOT = os.path.join(os.path.dirname(__file__), "..", "..")


def make_row(data_source, problem, answer, split, idx):
    return {
        "data_source": data_source,
        "prompt": [{"role": "user", "content": PROMPT_TEMPLATE.format(problem=problem)}],
        "ability": "math",
        "reward_model": {"style": "rule", "ground_truth": str(answer)},
        "extra_info": {"split": split, "index": idx},
    }


def prep_math500():
    out_dir = os.path.join(REPO_ROOT, "data", "math500")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "test.parquet")
    if os.path.exists(out_path):
        print(f"  Already exists: {out_path}")
        return

    print("Downloading HuggingFaceH4/MATH-500 …")
    ds = datasets.load_dataset("HuggingFaceH4/MATH-500", split="test", trust_remote_code=True)
    out = ds.map(
        lambda ex, idx: make_row("HuggingFaceH4/MATH-500", ex["problem"], ex["answer"], "test", idx),
        with_indices=True,
        remove_columns=ds.column_names,
    )
    out.to_parquet(out_path)
    print(f"  Saved {len(out)} rows → {out_path}")


def prep_aime2024():
    out_dir = os.path.join(REPO_ROOT, "data", "aime2024")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "test.parquet")
    if os.path.exists(out_path):
        print(f"  Already exists: {out_path}")
        return

    print("Downloading HuggingFaceH4/aime_2024 …")
    ds = datasets.load_dataset("HuggingFaceH4/aime_2024", split="train", trust_remote_code=True)
    out = ds.map(
        lambda ex, idx: make_row("HuggingFaceH4/aime_2024", ex["problem"], ex["answer"], "test", idx),
        with_indices=True,
        remove_columns=ds.column_names,
    )
    out.to_parquet(out_path)
    print(f"  Saved {len(out)} rows → {out_path}")


if __name__ == "__main__":
    prep_math500()
    prep_aime2024()
    print("Done.")
