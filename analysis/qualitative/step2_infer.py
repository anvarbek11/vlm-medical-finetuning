#!/usr/bin/env python3
"""
step2_infer.py — Qualitative inference on chosen GMAI-MMBench samples
======================================================================
Runs 4 models (llama-base, llama-mixed, lfm2-base, lfm2-mixed) on the
chosen sample indices. Uses the exact GMAI prompt template from the
corrected evaluation pipeline (gmai.yaml / utils.py).

Usage (called by step2_infer.sh SLURM wrapper):
  python3 step2_infer.py --indices 3,47
"""

import sys

# ── Environment setup ────────────────────────────────────────────────────────
# Problem 1: v4 env has a broken torch stub (torch/__init__.py without
#   _utils.py). Remove v4 from sys.path before importing torch so the
#   container's real torch (/usr/local/lib/python3.12/dist-packages/) loads.
# Problem 2: Several packages (dill, tqdm) are installed as .egg files in
#   the container without dist-info. importlib.metadata.version() returns None,
#   which breaks datasets/config.py's version.parse() call. Fix by patching
#   version() to fall back to the package's own __version__ attribute.
# ─────────────────────────────────────────────────────────────────────────────

import importlib.metadata as _imeta
_orig_version = _imeta.version

def _safe_version(pkg):
    try:
        v = _orig_version(pkg)
        if v is not None:
            return v
    except Exception:
        pass
    try:
        m = __import__(pkg.replace('-', '_'))
        v = getattr(m, '__version__', None)
        if v is not None:
            return v
    except Exception:
        pass
    return '99.0.0'  # pass any >= check without crashing

_imeta.version = _safe_version

_V4 = os.environ.get('LFM2_ENV_V4', '')
sys.path[:] = [p for p in sys.path if p != _V4]
import torch  # container's PyTorch 2.7.0 from /usr/local/lib/python3.12/dist-packages/

import argparse, base64, io, os
from pathlib import Path
from PIL import Image
from datasets import load_dataset

# ---------------------------------------------------------------------------
# Model paths (cluster-local)
# ---------------------------------------------------------------------------
MODELS = {
    "llama-base":  "${CAPSTOR_HOME}/hf/hub/models--alpindale--Llama-3.2-11B-Vision-Instruct/snapshots/7aa77dea8c1e18bce4a4a2666e35f851d53d216a",
    "llama-mixed": "${CAPSTOR_HOME}/models/exp3-10pct-4nodes/checkpoint-42831",
    "lfm2-base":   "${CAPSTOR_HOME}/hf/hub/models--LiquidAI--LFM2-VL-450M/snapshots/667c603189cc70080c2ea5e48ecac0a4f1fca83f",
    "lfm2-mixed":  "${CAPSTOR_HOME}/models/campaign-B-v2/B1-fixed-v2/checkpoint-10708",
}

# Tokenizer files for llama-mixed live in the parent (DeepSpeed ZeRO-3 layout)
LLAMA_MIXED_TOKENIZER = "${CAPSTOR_HOME}/models/exp3-10pct-4nodes"

OUT_DIR = Path("${CLUSTER_HOME}/thesis_qualitative")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# GMAI prompt builder  (mirrors gmai.yaml + utils.py exactly)
# ---------------------------------------------------------------------------
POST_PROMPT = "\nAnswer with the letter only (A, B, C, D, or E). Do not explain."

def build_gmai_prompt(doc):
    q = doc["question"].strip() + "\nOptions:"
    for letter in ("A", "B", "C", "D", "E"):
        val = doc.get(letter)
        if val:
            q += f"\n{letter}: {val}"
    q += POST_PROMPT
    return q

# ---------------------------------------------------------------------------
# Image decoder  (mirrors utils.gmai_doc_to_visual)
# ---------------------------------------------------------------------------
def decode_image(doc):
    img_bytes = base64.b64decode(doc["image"])
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    return img

# ---------------------------------------------------------------------------
# Model runners
# ---------------------------------------------------------------------------
def run_llama(model_path, tokenizer_path, prompt, image, max_new_tokens=256):
    from transformers import MllamaForConditionalGeneration, AutoProcessor
    print(f"    Loading processor from {tokenizer_path} …", flush=True)
    processor = AutoProcessor.from_pretrained(tokenizer_path)
    print(f"    Loading model …", flush=True)
    model = MllamaForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(images=[image], text=text, add_special_tokens=False, return_tensors="pt")
    inputs = {k: v.to("cuda") if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )
    input_len = inputs["input_ids"].shape[1]
    response = processor.decode(out[0][input_len:], skip_special_tokens=True).strip()

    del model
    torch.cuda.empty_cache()
    return response


def run_lfm2(model_path, prompt, image, max_new_tokens=256):
    from transformers import AutoProcessor, AutoModelForImageTextToText
    print(f"    Loading processor …", flush=True)
    processor = AutoProcessor.from_pretrained(model_path)
    print(f"    Loading model …", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    device = next(model.parameters()).device

    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": prompt},
    ]}]
    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=[image], return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    if "pixel_values" in inputs and inputs["pixel_values"] is not None:
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)

    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    input_len = inputs["input_ids"].shape[1]
    response = processor.decode(out[0][input_len:], skip_special_tokens=True).strip()

    del model
    torch.cuda.empty_cache()
    return response


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", required=True,
                        help="Comma-separated sample indices, e.g. 3,47")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    indices = [int(x.strip()) for x in args.indices.split(",")]

    print("Loading dataset …", flush=True)
    ds = load_dataset("louis-mart/GMAI-MMBench-val", split="validation")

    # ---- Step 2: extract samples ----------------------------------------
    samples = []
    for idx in indices:
        doc = ds[idx]
        img = decode_image(doc)
        png_path = OUT_DIR / f"qualitative_sample_{idx}.png"
        img.save(png_path)
        prompt = build_gmai_prompt(doc)
        samples.append({"idx": idx, "doc": doc, "img": img,
                         "prompt": prompt, "png_path": png_path})

        print(f"\n{'='*72}")
        print(f"SAMPLE {idx} — image saved to: {png_path}")
        print(f"{'='*72}")
        meta_skip = {"image", "A", "B", "C", "D", "E", "question"}
        for k, v in doc.items():
            if k not in meta_skip:
                print(f"  {k}: {v}")
        print(f"\nPrompt (as sent to all models):\n{prompt}")
        print(f"\nGround-truth answer: {doc['answer']}")

    # ---- Step 3 & 4: inference ------------------------------------------
    SEPARATOR = "=" * 72
    results = {idx: {} for idx in indices}

    # --- llama-base ---
    print(f"\n{SEPARATOR}\nMODEL: llama-base\n{SEPARATOR}", flush=True)
    for s in samples:
        print(f"  Inferring sample {s['idx']} …", flush=True)
        resp = run_llama(MODELS["llama-base"], MODELS["llama-base"],
                         s["prompt"], s["img"], args.max_new_tokens)
        results[s["idx"]]["llama-base"] = resp
        print(f"  → {repr(resp)}", flush=True)

    # --- llama-mixed ---
    print(f"\n{SEPARATOR}\nMODEL: llama-mixed\n{SEPARATOR}", flush=True)
    for s in samples:
        print(f"  Inferring sample {s['idx']} …", flush=True)
        resp = run_llama(MODELS["llama-mixed"], LLAMA_MIXED_TOKENIZER,
                         s["prompt"], s["img"], args.max_new_tokens)
        results[s["idx"]]["llama-mixed"] = resp
        print(f"  → {repr(resp)}", flush=True)

    # --- lfm2-base ---
    print(f"\n{SEPARATOR}\nMODEL: lfm2-base\n{SEPARATOR}", flush=True)
    for s in samples:
        print(f"  Inferring sample {s['idx']} …", flush=True)
        resp = run_lfm2(MODELS["lfm2-base"],
                        s["prompt"], s["img"], args.max_new_tokens)
        results[s["idx"]]["lfm2-base"] = resp
        print(f"  → {repr(resp)}", flush=True)

    # --- lfm2-mixed ---
    print(f"\n{SEPARATOR}\nMODEL: lfm2-mixed\n{SEPARATOR}", flush=True)
    for s in samples:
        print(f"  Inferring sample {s['idx']} …", flush=True)
        resp = run_lfm2(MODELS["lfm2-mixed"],
                        s["prompt"], s["img"], args.max_new_tokens)
        results[s["idx"]]["lfm2-mixed"] = resp
        print(f"  → {repr(resp)}", flush=True)

    # ---- Final clean summary for thesis copy-paste ----------------------
    print(f"\n\n{'#'*72}")
    print("# THESIS OUTPUT SUMMARY")
    print(f"{'#'*72}")
    for s in samples:
        idx = s["idx"]
        doc = s["doc"]
        print(f"\n## Sample {idx}")
        print(f"Image file : {s['png_path']}")
        print(f"Prompt     :\n{s['prompt']}")
        print(f"Correct    : {doc['answer']}")
        for model_name in ("llama-base", "llama-mixed", "lfm2-base", "lfm2-mixed"):
            print(f"\n[{model_name}]\n{results[idx][model_name]}")
        print()

if __name__ == "__main__":
    main()
