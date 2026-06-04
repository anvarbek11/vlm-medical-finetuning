#!/usr/bin/env python3
"""
step1_inspect.py — GMAI-MMBench validation sample inspector
============================================================
Prints metadata for the first N samples so you can choose which
indices to use for the qualitative figure.

Run on login node (no GPU needed):
  python3 step1_inspect.py

Adjust N_SAMPLES below to inspect more rows.
"""

import sys
import importlib.metadata as _imeta

# The container has dill installed as a .egg with no dist-info,
# so importlib.metadata.version('dill') returns None, breaking
# datasets/config.py's version.parse() call. Patch it here.
_orig_version = _imeta.version
def _safe_version(pkg):
    try:
        v = _orig_version(pkg)
        return v if v is not None else '0.0.0'
    except Exception:
        return '0.0.0'
_imeta.version = _safe_version

import base64
import io
from datasets import load_dataset

N_SAMPLES = 15   # increase if you want to browse further

print("Loading GMAI-MMBench validation split …")
ds = load_dataset("louis-mart/GMAI-MMBench-val", split="validation")
print(f"  Total samples: {len(ds)}\n")

SEPARATOR = "=" * 72

# Discover all non-image field names from the first row
first = ds[0]
meta_fields = [k for k in first.keys() if k not in ("image", "A", "B", "C", "D", "E")]
option_fields = [k for k in ("A", "B", "C", "D", "E") if k in first]

print(f"Fields in dataset : {list(first.keys())}")
print(f"Option fields     : {option_fields}")
print()

for i in range(min(N_SAMPLES, len(ds))):
    doc = ds[i]
    print(SEPARATOR)
    print(f"SAMPLE INDEX {i}")
    print(SEPARATOR)

    for f in meta_fields:
        val = doc.get(f, "N/A")
        print(f"  {f:20s}: {val}")

    print(f"\n  {'question':20s}: {doc.get('question', '').strip()}")

    for opt in option_fields:
        val = doc.get(opt)
        if val:
            print(f"  {'option ' + opt:20s}: {val}")

    img_b64 = doc.get("image", "")
    nbytes = len(base64.b64decode(img_b64)) if img_b64 else 0
    print(f"\n  {'image':20s}: <base64; decoded = {nbytes:,} bytes>")
    print()

print(SEPARATOR)
print(f"Showed {min(N_SAMPLES, len(ds))} samples (indices 0–{min(N_SAMPLES, len(ds))-1}).")
print("Pick your indices, then run step2_infer.sh with --indices X,Y")
