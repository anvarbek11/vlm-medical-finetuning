#!/usr/bin/env python3
"""
classify_pmcvqa.py — Step 1: Classify PMC-VQA by imaging modality.

Uses keyword matching to assign each sample to: radiology, pathology,
ambiguous, or unknown. Saves per-class index lists as JSON to
SPLITS_DIR for use by build_splits.py.

Environment variables:
  DATA_ROOT   — base path containing axolotl_dataset/ (required)
  SPLITS_DIR  — output dir for JSON index files (default: $CLUSTER_HOME/meditron/experiments/pillar2_splits)
"""
import os
import json
import random
from datasets import load_from_disk

random.seed(42)

DATA_ROOT   = os.environ["DATA_ROOT"]
SPLITS_DIR  = os.environ.get(
    "SPLITS_DIR",
    os.path.join(os.environ.get("CLUSTER_HOME", ""), "meditron/experiments/pillar2_splits")
)

ds = load_from_disk(os.path.join(DATA_ROOT, "axolotl_dataset/PMC_VQA"))
if hasattr(ds, 'keys'):
    ds = ds[list(ds.keys())[0]]

print(f"Total PMC-VQA samples: {len(ds)}", flush=True)
print(f"Columns: {ds.column_names}", flush=True)


def get_text(sample):
    msgs = sample.get("messages", [])
    parts = []
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content", "")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "text":
                        parts.append(item.get("text", ""))
            elif isinstance(content, str):
                parts.append(content)
    return " ".join(parts).lower()


radiology_keywords = [
    "x-ray", "xray", "radiograph", "ct scan", "computed tomography",
    "mri", "magnetic resonance", "chest film", "mammograph", "fluoroscop",
    "chest x", "brain ct", "abdominal ct", "brain mri", "spine mri",
    "lung ct", "rib", "fracture", "opacity", "nodule", "effusion",
    "atelectasis", "pneumonia", "pleural", "aorta", "vertebr",
]
pathology_keywords = [
    "histolog", "microscop", "biopsy", "h&e", "stain", "tissue section",
    "cytolog", "patholog", "histopath", "immunohist", "gross specimen",
    "hematoxylin", "eosin", "tumor", "carcinoma", "adenocarcinoma",
    "squamous", "neoplasm", "slide", "magnification", "mitosis",
    "lymph node", "fibros", "necrosis", "dysplasia",
]


def classify(sample):
    text = get_text(sample)
    rad  = sum(1 for kw in radiology_keywords if kw in text)
    path = sum(1 for kw in pathology_keywords if kw in text)
    if rad > 0 and path == 0:   return "radiology"
    if path > 0 and rad == 0:   return "pathology"
    if rad > 0 and path > 0:    return "ambiguous"
    return "unknown"


radiology_indices, pathology_indices = [], []
ambiguous_indices, unknown_indices   = [], []

print("Classifying all samples...", flush=True)
for i in range(len(ds)):
    label = classify(ds[i])
    {"radiology": radiology_indices, "pathology": pathology_indices,
     "ambiguous": ambiguous_indices, "unknown": unknown_indices}[label].append(i)
    if (i + 1) % 10000 == 0:
        print(f"  {i+1}/{len(ds)} done...", flush=True)

total = len(ds)
print(f"\n=== PMC-VQA Modality Split ===", flush=True)
for label, idx in [("Radiology", radiology_indices), ("Pathology", pathology_indices),
                   ("Ambiguous", ambiguous_indices), ("Unknown",   unknown_indices)]:
    print(f"  {label:10s}: {len(idx):>6} ({len(idx)/total*100:.1f}%)", flush=True)

os.makedirs(SPLITS_DIR, exist_ok=True)
for name, idx in [("pmcvqa_radiology", radiology_indices), ("pmcvqa_pathology", pathology_indices),
                  ("pmcvqa_ambiguous", ambiguous_indices), ("pmcvqa_unknown",    unknown_indices)]:
    with open(os.path.join(SPLITS_DIR, f"{name}_indices.json"), "w") as f:
        json.dump(idx, f)

print(f"\nIndices saved to {SPLITS_DIR}/", flush=True)
print("CLASSIFICATION COMPLETE", flush=True)
