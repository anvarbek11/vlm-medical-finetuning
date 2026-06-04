"""
Campaign A training wrapper.

Responsibilities:
1. Patch torch.load (weights_only deprecation warning fix from exp3-10pct).
2. Register VariableSaveStepsCallback with the Trainer before training starts.
   - Triggers saves at the custom schedule (dense early, sparse late).
   - Copies preprocessor_config.json into each checkpoint (ZeRO-3 omits it).
3. Launch axolotl do_cli.

Fallback: if this callback causes ZeRO-3 issues, set save_steps=50 in the YAML
and remove the monkey-patch. 76 uniform checkpoints still covers the collapse window.
"""

import os
import shutil
import torch
import torch.distributed as dist
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

# ── 1. torch.load patch ───────────────────────────────────────────────────────
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load
print("[PATCH] Applied torch.load patch", flush=True)


# ── 2. Variable save-steps schedule ──────────────────────────────────────────
def _build_save_schedule(max_steps: int) -> set:
    """
    Checkpoint schedule for Campaign A (3815-step runs):
      every 50  : steps   50 →  500   (10 ckpts)
      every 100 : steps  600 → 1000   ( 5 ckpts)
      every 200 : steps 1200 → 2000   ( 5 ckpts)
      every 500 : steps 2500 →  end   ( 3 ckpts)
      + final step always saved by on_train_end
    """
    s = set()
    for step in range(50,    501,  50): s.add(step)
    for step in range(600,  1001, 100): s.add(step)
    for step in range(1200, 2001, 200): s.add(step)
    for step in range(2500, max_steps + 1, 500): s.add(step)
    return s


class VariableSaveStepsCallback(TrainerCallback):
    """Triggers saves at variable intervals; copies preprocessor_config into each ckpt."""

    def __init__(self, max_steps: int = 3815):
        self.save_schedule = _build_save_schedule(max_steps)
        print(f"[VariableSave] Schedule ({len(self.save_schedule)} points): "
              f"{sorted(self.save_schedule)}", flush=True)

    # ── trigger saves at scheduled steps ─────────────────────────────────────
    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> TrainerControl:
        if state.global_step in self.save_schedule:
            control.should_save = True
            print(f"[VariableSave] Step {state.global_step}: scheduling checkpoint save", flush=True)
        return control

    # ── always save at end of training ───────────────────────────────────────
    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> TrainerControl:
        control.should_save = True
        print(f"[VariableSave] Training ended at step {state.global_step}: scheduling final save", flush=True)
        return control

    # ── copy preprocessor_config.json into each checkpoint (ZeRO-3 fix) ──────
    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> TrainerControl:
        # Only rank 0 does filesystem work
        if dist.is_initialized() and dist.get_rank() != 0:
            return control

        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        src = os.path.join(args.output_dir, "preprocessor_config.json")
        dst = os.path.join(ckpt_dir, "preprocessor_config.json")

        if os.path.exists(src) and not os.path.exists(dst):
            try:
                os.makedirs(ckpt_dir, exist_ok=True)
                shutil.copy2(src, dst)
                print(
                    f"[VariableSave] Copied preprocessor_config.json → checkpoint-{state.global_step}",
                    flush=True,
                )
            except Exception as e:
                print(f"[VariableSave] WARNING: could not copy preprocessor_config.json: {e}", flush=True)
        elif not os.path.exists(src):
            print(f"[VariableSave] WARNING: preprocessor_config.json not found at {src}", flush=True)

        return control


# ── 3. Inject callback via Trainer monkey-patch ───────────────────────────────
from transformers import Trainer as _Trainer

_orig_trainer_init = _Trainer.__init__

def _patched_trainer_init(self, *args, **kwargs):
    _orig_trainer_init(self, *args, **kwargs)
    cb = VariableSaveStepsCallback(max_steps=self.args.max_steps or 3815)
    self.add_callback(cb)
    print("[PATCH] VariableSaveStepsCallback registered with Trainer", flush=True)

_Trainer.__init__ = _patched_trainer_init
print("[PATCH] Trainer.__init__ patched for VariableSaveStepsCallback", flush=True)


# ── 4. Hand off to axolotl CLI ────────────────────────────────────────────────
from axolotl.cli.train import do_cli
import fire

fire.Fire(do_cli)
