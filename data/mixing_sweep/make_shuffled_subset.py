#!/usr/bin/env python3
"""
make_shuffled_subset.py

Creates llava_instruct_305206_shuffled_seed42 — a seed=42 shuffled draw
of 305,206 samples from the full LLaVA-Instruct corpus.

Compare to llava_instruct_305206/ which uses deterministic select(range(305206)).
This tests whether the threshold finding at MIX-llama-83 is driven by
*which* samples are included or by *how many*.

Environment variables:
  DATA_ROOT     — base path containing axolotl_dataset/llava_instruct (required)
  CAPSTOR_HOME  — base path for mixing-sweep output (required)
"""
import json
import hashlib
import time
import random
import sys
import os
from datasets import load_from_disk

SRC  = os.path.join(os.environ["DATA_ROOT"], "axolotl_dataset/llava_instruct")
OUT  = os.path.join(os.environ["CAPSTOR_HOME"], "data/mixing-sweep/llava_instruct_305206_shuffled_seed42")
SEED = 42
N    = 305206

print(f'Loading source from {SRC} ...', flush=True)
ds    = load_from_disk(SRC)
total = len(ds)
print(f'Source loaded: {total} samples', flush=True)
assert total >= N, f'Source too small: {total} < {N}'

rng      = random.Random(SEED)
indices  = list(range(total))
rng.shuffle(indices)
selected = indices[:N]

# Robust SHA256 of selected indices (reproducibility check)
index_sha = hashlib.sha256(",".join(str(i) for i in selected).encode()).hexdigest()
print(f'Index SHA256: {index_sha}', flush=True)

print(f'Selecting {N} shuffled samples ...', flush=True)
subset = ds.select(selected)
print(f'Saving to {OUT} ...', flush=True)
subset.save_to_disk(OUT, num_proc=8)

verify = load_from_disk(OUT)
assert len(verify) == N, f'Verification FAILED: {len(verify)} != {N}'
print(f'VERIFIED: {len(verify)} samples saved', flush=True)

provenance = {
    'source_path': SRC,
    'source_total_samples': total,
    'shuffle_seed': SEED,
    'slice_size': N,
    'selection_method': 'random.Random(seed=42).shuffle(range(total)); take first N',
    'index_sha256': index_sha,
    'python_version': sys.version,
    'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    'note': (
        'shuffle_seed=42 controls only the data subset selection. '
        'Training seed in yaml is also 42 by coincidence; they are independent.'
    ),
}
with open(OUT + '/provenance.json', 'w') as f:
    json.dump(provenance, f, indent=2)
print(f'Provenance written to {OUT}/provenance.json', flush=True)
print('DONE', flush=True)
