#!/usr/bin/env python3
"""Download Qwen2.5-Math-7B-Instruct to the local HuggingFace cache."""
import os
from huggingface_hub import snapshot_download

cache_dir = "/pasteur2/u/yuhuiz/cache/huggingface/hub"
model_id = "Qwen/Qwen2.5-Math-7B-Instruct"

print(f"Downloading {model_id} ...")
local_dir = snapshot_download(
    repo_id=model_id,
    cache_dir=cache_dir,
)
print(f"Downloaded to: {local_dir}")
