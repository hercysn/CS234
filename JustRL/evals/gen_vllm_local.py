"""
Adapted from gen_vllm.py to evaluate locally-saved HF checkpoints.

Evaluation protocol: Pass@1 accuracy, averaging over N sampled responses per problem.
  N=4  for MATH-500, Minerva, Olympiad-Bench
  N=32 for AIME24, AIME25, AMC23, BRUMO25, CMIMC25, HMMT25
Temperature=0.7, top_p=0.9.

Usage:
    python gen_vllm_local.py \
        --model  /path/to/hf_model \
        --out_dir eval_outputs/exp1 \
        [--gpus 0,1,2,3] \
        [--tasks AIME24,MATH-500]   # optional subset
"""

import os
import json
import random
import argparse
import concurrent.futures
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# --------------------------------------------------------------------------- #
#  Benchmark table  (fmt="raw": columns 'problem'/'answer';
#                    fmt="justrl": columns 'prompt' msg-list / 'reward_model')
# --------------------------------------------------------------------------- #
TASKS = [
    {"name": "AIME24",         "path": "data/AIME24/test.parquet",         "fmt": "justrl", "N": 32},
    {"name": "AIME25",         "path": "data/AIME25/test.parquet",         "fmt": "justrl", "N": 32},
    {"name": "AMC23",          "path": "data/AMC23/test.parquet",          "fmt": "justrl", "N": 32},
    {"name": "MATH-500",       "path": "data/MATH-500/test.parquet",       "fmt": "justrl", "N": 4},
    {"name": "Minerva",        "path": "data/Minerva/test.parquet",        "fmt": "justrl", "N": 4},
    {"name": "Olympiad-Bench", "path": "data/Olympiad-Bench/test.parquet", "fmt": "justrl", "N": 4},
    {"name": "BRUMO25",        "path": "data/BRUMO25/test.parquet",        "fmt": "raw",    "N": 32},
    {"name": "CMIMC25",        "path": "data/CMIMC25/test.parquet",        "fmt": "raw",    "N": 32},
    {"name": "HMMT25",         "path": "data/HMMT25/test.parquet",         "fmt": "raw",    "N": 32},
]

PROMPT_TEMPLATE = "{problem} Please reason step by step, and put your final answer within \\boxed{{}}."
MAX_TOKENS  = 16384
TEMPERATURE = 0.7
TOP_P       = 0.9


def resolve_gpu_tokens(gpu_arg: str) -> list[str]:
    requested = [g.strip() for g in gpu_arg.split(",") if g.strip()]
    visible = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]

    if not visible:
        return requested

    resolved = []
    visible_set = set(visible)
    for token in requested:
        if token in visible_set:
            resolved.append(token)
            continue
        if token.isdigit():
            idx = int(token)
            if 0 <= idx < len(visible):
                resolved.append(visible[idx])
                continue
        raise ValueError(
            f"Requested GPU '{token}' is incompatible with CUDA_VISIBLE_DEVICES={','.join(visible)}"
        )
    return resolved


def load_samples(task: dict) -> list[dict]:
    df = pd.read_parquet(task["path"])
    samples = []
    if task["fmt"] == "raw":
        for i in range(len(df)):
            samples.append({
                "example_id": i,
                "prompt": PROMPT_TEMPLATE.format(problem=df.at[i, "problem"].strip()),
                "answer": str(df.at[i, "answer"]).strip(),
            })
    else:
        for i in range(len(df)):
            problem_text = df.at[i, "prompt"][0]["content"].strip()
            samples.append({
                "example_id": i,
                "prompt": PROMPT_TEMPLATE.format(problem=problem_text),
                "answer": df.at[i, "reward_model"]["ground_truth"].strip(),
            })
    print(f"  Loaded {len(samples)} problems")
    return samples


def worker_process(args_tuple):
    samples, seed_list, gpu_token, model_path, no_think, max_tokens = args_tuple
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_token)
    os.environ["VLLM_USE_V1"] = "0"  # v1 engine spawns its own processes, conflicts with ProcessPoolExecutor
    print(f"[GPU {gpu_token}] seeds={seed_list}  loading {Path(model_path).name}...", flush=True)

    llm = LLM(model=model_path, enforce_eager=True, gpu_memory_utilization=0.85)
    results = []
    if no_think:
        # apply_chat_template with enable_thinking=False; use generate() instead of chat()
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    for seed in seed_list:
        sampling = SamplingParams(
            temperature=TEMPERATURE, top_p=TOP_P,
            max_tokens=max_tokens, seed=seed,
        )
        messages = [[{"role": "user", "content": s["prompt"]}] for s in samples]
        if no_think:
            prompts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False) for m in messages]
            outputs = llm.generate(prompts, sampling, use_tqdm=True)
            texts = [o.outputs[0].text for o in outputs]
        else:
            outputs = llm.chat(messages, sampling, use_tqdm=True)
            texts = [o.outputs[0].text for o in outputs]
        for sample, text in zip(samples, texts):
            results.append({
                "example_id": sample["example_id"],
                "prompt":     sample["prompt"],
                "answer":     sample["answer"],
                "seed":       seed,
                "response":   text,
            })
    return results


def split_seeds(seeds, num_workers):
    chunks = [[] for _ in range(num_workers)]
    for idx, s in enumerate(seeds):
        chunks[idx % num_workers].append(s)
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   required=True, help="HF model directory")
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--gpus",    default="0,1,2,3,4,5,6,7")
    parser.add_argument("--tasks",   default=None, help="Comma-separated subset, e.g. AIME24,MATH-500")
    parser.add_argument("--max_n",   default=None, type=int, help="Cap N per task (e.g. 8 for faster eval)")
    parser.add_argument("--no_think",   action="store_true", help="Disable thinking mode (Qwen3 models)")
    parser.add_argument("--max_tokens", default=None, type=int, help="Override MAX_TOKENS (default 16384)")
    args = parser.parse_args()

    model_path  = args.model
    max_tokens  = args.max_tokens if args.max_tokens else MAX_TOKENS
    out_dir     = Path(args.out_dir) if args.out_dir else Path(f"eval_outputs/{Path(model_path).name}")
    out_dir.mkdir(parents=True, exist_ok=True)
    gpu_tokens  = resolve_gpu_tokens(args.gpus)
    task_filter = set(args.tasks.split(",")) if args.tasks else None
    tasks       = [t for t in TASKS if task_filter is None or t["name"] in task_filter]

    # Resolve paths relative to the JustRL root (parent of evals/)
    justrl_dir = Path(__file__).parent.parent
    for t in tasks:
        t["path"] = str(justrl_dir / t["path"])

    print(f"Model  : {model_path}")
    print(f"OutDir : {out_dir}")
    print(f"GPUs   : {gpu_tokens}")
    print(f"Tasks  : {[t['name'] for t in tasks]}")

    for task in tasks:
        name     = task["name"]
        N        = min(task["N"], args.max_n) if args.max_n else task["N"]
        out_path = out_dir / f"{name.lower()}_t{TEMPERATURE}_p{TOP_P}_n{N}-MNT{max_tokens}.jsonl"

        if out_path.exists():
            print(f"\n[SKIP] {name}: {out_path.name} already exists")
            continue

        print(f"\n{'='*60}\nTask: {name}  (N={N})")
        samples     = load_samples(task)
        seeds       = random.sample(range(2**31 - 1), N)
        seed_chunks = split_seeds(seeds, len(gpu_tokens))

        all_results = []
        args_list   = [(samples, seed_chunks[i], gpu_token, model_path, args.no_think, max_tokens) for i, gpu_token in enumerate(gpu_tokens)]
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(gpu_tokens)) as ex:
            futures = [ex.submit(worker_process, tup) for tup in args_list]
            for fut in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc=name):
                all_results.extend(fut.result())

        print(f"  {len(all_results)} responses total")
        with out_path.open("w", encoding="utf-8") as f:
            for item in all_results:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"  Saved → {out_path}")

    print("\nAll done.")


if __name__ == "__main__":
    main()
