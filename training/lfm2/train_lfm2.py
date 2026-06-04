#!/usr/bin/env python3
"""LFM2-VL training with streaming dataset loading (FIXED: No OOM issues)."""

import os
import sys
import base64
import io
import torch
from datasets import load_from_disk, concatenate_datasets, IterableDataset
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    TrainingArguments,
    Trainer,
)
from PIL import Image
import argparse
from dataclasses import dataclass
from typing import Dict, List, Any
import numpy as np

STANDARD_IMAGE_SIZE = (384, 384)

def decode_base64_image(b64_string):
    if not b64_string:
        return None
    try:
        img_bytes = base64.b64decode(b64_string)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img = img.resize(STANDARD_IMAGE_SIZE, Image.Resampling.LANCZOS)
        return img
    except Exception as e:
        return None

def create_placeholder_image():
    return Image.fromarray(np.zeros((STANDARD_IMAGE_SIZE[0], STANDARD_IMAGE_SIZE[1], 3), dtype=np.uint8))

@dataclass
class LFM2DataCollator:
    processor: Any
    max_length: int = 2048  # overridden by --max_length CLI arg
    
    def process_single_sample(self, item):
        messages = item["messages"]
        text = ""
        images = []
        
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            
            if isinstance(content, list):
                for part in content:
                    part_type = part.get("type", "text")
                    if part_type == "image":
                        text += "<image>"
                        b64 = part.get("base64")
                        if b64:
                            img = decode_base64_image(b64)
                            if img:
                                images.append(img)
                            else:
                                images.append(create_placeholder_image())
                    elif part_type == "text":
                        part_text = part.get("text", "")
                        text += f"<|im_start|>{role}\n{part_text}<|im_end|>\n"
            else:
                text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        
        if not images:
            images.append(create_placeholder_image())
            if "<image>" not in text:
                text = "<image>" + text
        
        return text, images
    
    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        all_input_ids = []
        all_attention_mask = []
        all_pixel_values = []
        all_pixel_attention_mask = []
        all_spatial_shapes = []
        all_labels = []
        
        for item in batch:
            text, images = self.process_single_sample(item)
            
            try:
                inputs = self.processor(
                    text=text,
                    images=images,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=self.max_length,
                )
                
                all_input_ids.append(inputs["input_ids"])
                all_attention_mask.append(inputs["attention_mask"])

                # FIXED: Mask padding + instruction tokens.
                # Only compute loss on assistant response tokens.
                labels = inputs["input_ids"].clone()
                # 1. Mask padding tokens
                pad_id = self.processor.tokenizer.pad_token_id
                if pad_id is not None:
                    labels[labels == pad_id] = -100
                # 2. Mask instruction tokens (everything up to and including
                #    "<|im_start|>assistant\n"). Find last occurrence to
                #    support multi-turn conversations.
                asst_ids = self.processor.tokenizer.encode(
                    "<|im_start|>assistant\n", add_special_tokens=False
                )
                seq = inputs["input_ids"][0].tolist()
                mask_end = 0
                for i in range(len(seq) - len(asst_ids) + 1):
                    if seq[i : i + len(asst_ids)] == asst_ids:
                        mask_end = i + len(asst_ids)
                if mask_end > 0:
                    labels[0, :mask_end] = -100
                all_labels.append(labels)
                
                if "pixel_values" in inputs:
                    all_pixel_values.append(inputs["pixel_values"])
                if "pixel_attention_mask" in inputs:
                    all_pixel_attention_mask.append(inputs["pixel_attention_mask"])
                if "spatial_shapes" in inputs:
                    all_spatial_shapes.append(inputs["spatial_shapes"])
            except Exception as e:
                continue
        
        if not all_input_ids:
            raise ValueError("No valid samples in batch")
        
        result = {
            "input_ids": torch.cat(all_input_ids, dim=0),
            "attention_mask": torch.cat(all_attention_mask, dim=0),
            "labels": torch.cat(all_labels, dim=0),
        }
        
        if all_pixel_values:
            result["pixel_values"] = torch.cat(all_pixel_values, dim=0)
        if all_pixel_attention_mask:
            result["pixel_attention_mask"] = torch.cat(all_pixel_attention_mask, dim=0)
        if all_spatial_shapes:
            result["spatial_shapes"] = torch.cat(all_spatial_shapes, dim=0)
        
        return result


if __name__ == "__main__":
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, required=True, help="Comma-separated dataset paths")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_steps", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--save_steps", type=int, default=500)
    # --- Campaign B additions (max_length approved; others required for spec compliance) ---
    parser.add_argument("--max_length", type=int, default=2048,
                        help="Tokenizer max sequence length. Default 2048. Use 4096 for B1.")
    parser.add_argument("--warmup_steps", type=int, default=None,
                        help="Explicit warmup steps. If not set, uses warmup_ratio=0.1.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility.")
    parser.add_argument("--save_total_limit", type=int, default=5,
                        help="Max checkpoints to keep. 0 = unlimited.")
    args = parser.parse_args()

    # Resolve warmup: explicit steps take priority over ratio.
    # warmup_ratio=None would cause a TypeError in TrainingArguments, so we
    # always pass floats/ints. HF Trainer uses warmup_steps if >0, else ratio.
    if args.warmup_steps is not None:
        warmup_ratio = 0.0
        warmup_steps = args.warmup_steps
    else:
        warmup_ratio = 0.1
        warmup_steps = 0

    # WandB: enable if WANDB_PROJECT env var is set, otherwise silent
    report_to = "wandb" if os.environ.get("WANDB_PROJECT") else "none"

    if local_rank == 0:
        print("Loading LFM2-VL-450M model and processor...", flush=True)
        print(f"[CONFIG] max_length={args.max_length} (collator will truncate/pad to this)", flush=True)
        print(f"[CONFIG] lr={args.lr}, max_steps={args.max_steps}, seed={args.seed}", flush=True)
        print(f"[CONFIG] warmup={'steps=' + str(warmup_steps) if warmup_steps else 'ratio=0.1'}", flush=True)
        print(f"[CONFIG] save_total_limit={args.save_total_limit}, report_to={report_to}", flush=True)
    
    processor = AutoProcessor.from_pretrained("LiquidAI/LFM2-VL-450M")
    model = AutoModelForImageTextToText.from_pretrained(
        "LiquidAI/LFM2-VL-450M",
        torch_dtype=torch.bfloat16,
    )
    
    if local_rank == 0:
        print(f"Model loaded. Parameters: {model.num_parameters():,}", flush=True)
    
    # Load and concatenate datasets using memory-mapped files (NOT into memory)
    dataset_paths = [p.strip() for p in args.datasets.split(",")]
    
    if local_rank == 0:
        print(f"Loading {len(dataset_paths)} datasets (memory-mapped)...", flush=True)
    
    datasets_list = []
    for path in dataset_paths:
        if local_rank == 0:
            print(f"  Loading: {path}", flush=True)
        try:
            ds = load_from_disk(path)
            if local_rank == 0:
                print(f"    -> {len(ds)} samples", flush=True)
            datasets_list.append(ds)
        except Exception as e:
            if local_rank == 0:
                print(f"    ERROR: {e}", flush=True)
            continue
    
    # Concatenate datasets (keeps memory-mapped)
    dataset = concatenate_datasets(datasets_list)
    
    # FIX: Removed dataset.shuffle(seed=42) - this caused OOM!
    # Reason: shuffle() loads entire dataset into RAM (~35GB per rank with 8 datasets)
    # Solution: Let PyTorch Trainer handle shuffling via DistributedSampler
    # The Trainer will shuffle data per-epoch using indices only (no RAM explosion)
    
    if local_rank == 0:
        print(f"Total dataset: {len(dataset)} samples", flush=True)
        print("Note: Shuffling will be handled by Trainer (no memory load)", flush=True)
    
    data_collator = LFM2DataCollator(processor=processor, max_length=args.max_length)
    if local_rank == 0:
        print(f"[COLLATOR] LFM2DataCollator instantiated with max_length={args.max_length}", flush=True)

    save_limit = args.save_total_limit if args.save_total_limit > 0 else None

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=warmup_ratio,
        warmup_steps=warmup_steps if warmup_steps is not None else 0,
        bf16=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=save_limit,
        seed=args.seed,
        dataloader_num_workers=4,
        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,
        report_to=report_to,
        remove_unused_columns=False,  # Required for custom data collator
        dataloader_pin_memory=False,  # Avoid memory issues
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )
    
    if local_rank == 0:
        print("Starting training...", flush=True)
    
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    
    if local_rank == 0:
        print("Saving final model...", flush=True)
    
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)
    
    if local_rank == 0:
        print("Training complete!", flush=True)
