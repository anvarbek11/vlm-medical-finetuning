#!/usr/bin/env python3
"""
Create 4 deterministic LLaVA-Instruct subsets for the LLaMA and LFM2 mixing sweeps.
Uses .select(range(N)) — no shuffle — the training loop shuffles via DistributedSampler.

Environment variables:
  DATA_ROOT     — base path containing axolotl_dataset/llava_instruct (required)
  CAPSTOR_HOME  — base path for mixing-sweep output (required)
"""
from datasets import load_from_disk
import os

SRC      = os.path.join(os.environ["DATA_ROOT"], "axolotl_dataset/llava_instruct")
OUT_BASE = os.path.join(os.environ["CAPSTOR_HOME"], "data/mixing-sweep")

SUBSETS = [
    ('llava_instruct_15260',  15260),   # 20% mixing point
    ('llava_instruct_61041',  61041),   # 50% mixing point
    ('llava_instruct_152603', 152603),  # 71% mixing point
    ('llava_instruct_305206', 305206),  # 83% mixing point
]

print(f'Loading source dataset from {SRC} ...', flush=True)
ds = load_from_disk(SRC)
print(f'Source dataset loaded: {len(ds)} samples', flush=True)

assert len(ds) >= 305206, f'Source too small: {len(ds)} < 305206'

os.makedirs(OUT_BASE, exist_ok=True)

for name, n in SUBSETS:
    out_path = os.path.join(OUT_BASE, name)
    if os.path.exists(out_path):
        try:
            existing = load_from_disk(out_path)
            if len(existing) == n:
                print(f'[SKIP] {name}: already exists with {len(existing)} samples', flush=True)
                continue
        except Exception as e:
            print(f'[OVERWRITE] {name}: exists but failed to load ({e})', flush=True)

    print(f'Creating {name}: select(range({n})) ...', flush=True)
    subset = ds.select(range(n))
    subset.save_to_disk(out_path, num_proc=8)

    verify = load_from_disk(out_path)
    assert len(verify) == n, f'Verification FAILED: {len(verify)} != {n}'
    print(f'  VERIFIED: {name} = {len(verify)} samples', flush=True)

print('\n=== ALL SUBSETS COMPLETE ===', flush=True)
for name, n in SUBSETS:
    ds_check = load_from_disk(os.path.join(OUT_BASE, name))
    print(f'  {name}: {len(ds_check)} samples', flush=True)
