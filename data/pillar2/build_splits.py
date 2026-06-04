#!/usr/bin/env python3
"""
build_splits.py — Step 2: Build PMC-VQA modality splits for Pillar 2.

Reads JSON index files from classify_pmcvqa.py, then saves four
HuggingFace Dataset splits to DATA_ROOT/axolotl_dataset/pillar2_splits/:
  pmcvqa_radiology  — radiology subset, size-matched to pathology count
  pmcvqa_pathology  — all pathology samples
  pmcvqa_mixed      — random draw from full PMC-VQA, same size as pathology
  llava_matched     — first N samples of LLaVA-Instruct, N = pathology count

Environment variables:
  DATA_ROOT   — base path containing axolotl_dataset/ (required)
  SPLITS_DIR  — dir containing JSON index files from classify_pmcvqa.py
                (default: $CLUSTER_HOME/meditron/experiments/pillar2_splits)
"""
import os
import json
import random
from datasets import load_from_disk

random.seed(42)

DATA_ROOT  = os.environ["DATA_ROOT"]
SPLITS_DIR = os.environ.get(
    "SPLITS_DIR",
    os.path.join(os.environ.get("CLUSTER_HOME", ""), "meditron/experiments/pillar2_splits")
)

# Load indices from Step 1
with open(os.path.join(SPLITS_DIR, "pmcvqa_radiology_indices.json")) as f:
    radiology_indices = json.load(f)
with open(os.path.join(SPLITS_DIR, "pmcvqa_pathology_indices.json")) as f:
    pathology_indices = json.load(f)

print(f"Radiology indices: {len(radiology_indices)}", flush=True)
print(f"Pathology indices: {len(pathology_indices)}", flush=True)

print("Loading PMC-VQA...", flush=True)
ds = load_from_disk(os.path.join(DATA_ROOT, "axolotl_dataset/PMC_VQA"))
if hasattr(ds, 'keys'):
    ds = ds[list(ds.keys())[0]]
print(f"PMC-VQA loaded: {len(ds)} samples", flush=True)

# Target = pathology count (smaller set)
target_medical = len(pathology_indices)
print(f"\ntarget_medical = {target_medical} (matched to pathology count)", flush=True)

radiology_subset = sorted(random.sample(radiology_indices, target_medical))
all_indices      = list(range(len(ds)))
mixed_subset     = sorted(random.sample(all_indices, target_medical))

save_base = os.path.join(DATA_ROOT, "axolotl_dataset/pillar2_splits")
os.makedirs(save_base, exist_ok=True)

for name, indices in [
    ("pmcvqa_radiology", radiology_subset),
    ("pmcvqa_pathology", pathology_indices),
    ("pmcvqa_mixed",     mixed_subset),
]:
    print(f"Saving {name}...", flush=True)
    subset = ds.select(indices)
    subset.save_to_disk(os.path.join(save_base, name))
    print(f"  Saved: {len(subset)} samples", flush=True)

print("Loading LLaVA-Instruct...", flush=True)
llava_ds = load_from_disk(os.path.join(DATA_ROOT, "axolotl_dataset/llava_instruct"))
if hasattr(llava_ds, 'keys'):
    llava_ds = llava_ds[list(llava_ds.keys())[0]]
print(f"  LLaVA loaded: {len(llava_ds)} samples", flush=True)

print("Saving llava_matched...", flush=True)
ds_llava = llava_ds.select(list(range(target_medical)))
ds_llava.save_to_disk(os.path.join(save_base, "llava_matched"))
print(f"  Saved: {len(ds_llava)} samples", flush=True)

print(f"\n=== VERIFICATION ===", flush=True)
all_equal = all(
    len(load_from_disk(os.path.join(save_base, n))) == target_medical
    for n in ["pmcvqa_radiology", "pmcvqa_pathology", "pmcvqa_mixed", "llava_matched"]
)
print(f"All splits equal size {target_medical}? {all_equal}", flush=True)

total_per_run    = target_medical * 2
effective_batch  = 16  # 4 nodes x 4 GPUs x batch=1 x grad_accum=1
steps_per_epoch  = total_per_run // effective_batch
warmup_steps     = steps_per_epoch // 10

print(f"\n=== TRAINING PARAMETERS ===", flush=True)
print(f"Medical + general per run: {target_medical} + {target_medical} = {total_per_run}", flush=True)
print(f"max_steps   : {steps_per_epoch}  (1 epoch)", flush=True)
print(f"warmup_steps: {warmup_steps}", flush=True)
print(f"\nDATASET SAVING COMPLETE", flush=True)
