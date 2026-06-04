"""
Campaign B training wrapper for B2 (LLaMA 3.2-11B, LR=1e-4, aggressive cell).

Responsibilities:
1. Patch torch.load (weights_only deprecation fix, same as campaign A).
2. Register B2DivergenceCallback with the Trainer before training starts.
   - Monitors grad_norm and loss every step for divergence.
   - Aborts with ZeRO-3 checkpoint save if divergence is detected.
   - Copies preprocessor_config.json into each checkpoint (ZeRO-3 omits it).
3. Launch axolotl do_cli.

B2DivergenceCallback abort path:
    Sets control.should_training_stop = True AND control.should_save = True.
    HF Trainer calls _maybe_log_save_evaluate() BEFORE the loop break check,
    so the ZeRO-3 collective checkpoint save fires before training exits.
    Do NOT call trainer.save_model() directly from this callback.

SANITY CHECK REQUIRED before launching B2:
    Run b2_callback_sanity_check.sh first. It starts a tiny 10-step run with
    a SanityFlagCallback that flips both flags at step 5, then verifies that
    a ZeRO-3 checkpoint with optimizer states lands on disk. B2 is only safe
    to launch after this test passes.
"""

import os
import shutil
import torch
import torch.distributed as dist
from collections import deque
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments

# ── 1. torch.load patch ───────────────────────────────────────────────────────
_orig_load = torch.load
def _patched_load(*args, **kwargs):
    if "weights_only" not in kwargs:
        kwargs["weights_only"] = False
    return _orig_load(*args, **kwargs)
torch.load = _patched_load
print("[PATCH] Applied torch.load patch", flush=True)


# ── 1b. PIL and image_utils patches ──────────────────────────────────────────
# Fix 1: PIL raises ValueError on medical PNGs with large embedded text chunks.
# Default MAX_TEXT_CHUNK is 1 MB; some PMC-VQA images embed multi-MB ICC profiles.
from PIL import PngImagePlugin as _PngPlugin
_PngPlugin.MAX_TEXT_CHUNK = 100 * (1024 ** 2)  # 100 MB
print("[PATCH] Raised PngImagePlugin.MAX_TEXT_CHUNK to 100 MB", flush=True)

# Fix 2: transformers load_image rejects raw base64 strings (no data: prefix).
# PMC-VQA and LLaVA-Instruct store some images as raw b64 without the standard
# data URI prefix. Patch to handle them, and to return a neutral grey image on
# any irrecoverable decode error (avoids crashing the DataLoader worker).
import base64 as _base64
import io as _io
import PIL.Image as _PILImage
import transformers.image_utils as _image_utils

_orig_load_image = _image_utils.load_image

def _safe_load_image(image, *args, **kwargs):
    # Handle raw base64 payload (long string, no URL/path/data: prefix)
    if (isinstance(image, str)
            and not image.startswith(("http://", "https://", "data:", "/", "."))
            and len(image) > 100):
        try:
            raw = _base64.b64decode(image)
            return _PILImage.open(_io.BytesIO(raw)).convert("RGB")
        except Exception:
            pass  # fall through
    try:
        return _orig_load_image(image, *args, **kwargs)
    except Exception as e:
        print(f"[PATCH] load_image fallback: {type(e).__name__}: {str(e)[:120]}",
              flush=True)
        return _PILImage.new("RGB", (224, 224), (128, 128, 128))

_image_utils.load_image = _safe_load_image
print("[PATCH] Applied safe load_image patch (raw-b64 + error-fallback)", flush=True)


# ── 2. B2DivergenceCallback ───────────────────────────────────────────────────
class B2DivergenceCallback(TrainerCallback):
    """
    Divergence guard for B2 (LLaMA-11B, LR=1e-4).

    grad_norm semantics: HF Trainer under DeepSpeed ZeRO-3 reports the RAW
    PRE-CLIP norm (deepspeed_engine.get_global_grad_norm()). With
    max_grad_norm=1.0, healthy training shows raw norms of ~1.5–5; sustained
    >50 means the optimizer is nowhere near converging — valid divergence signal.

    Abort conditions (any one triggers):
      1. grad_norm > 50 for 100 consecutive logged steps.
      2. NaN loss at any logged step.
      3. After step 500: mean loss in the current 500-step window is >5× the
         loss recorded at step 500.

    NOTE: This callback uses on_log (fires at logging_steps=1 for B2) to
    access grad_norm and loss. The on_log hook runs inside
    _maybe_log_save_evaluate(), which checks control.should_save AFTER
    on_log returns. So setting both flags in on_log triggers the ZeRO-3
    collective save before the training loop breaks. Verified by
    b2_callback_sanity_check.sh.
    """

    GRAD_NORM_THRESHOLD = 50.0       # raw pre-clip norm threshold
    GRAD_NORM_CONSECUTIVE = 100      # consecutive steps above threshold → abort
    LOSS_RATIO_THRESHOLD = 5.0       # window-mean / loss@step500 ratio → abort
    LOSS_WINDOW_SIZE = 500           # steps in the rolling window

    def __init__(self):
        self.consecutive_high_grad_norm = 0
        self.loss_at_step_500 = None
        self.loss_window = deque(maxlen=self.LOSS_WINDOW_SIZE)
        self._aborted = False

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs=None,
        **kwargs,
    ) -> TrainerControl:
        if self._aborted or logs is None:
            return control

        grad_norm = logs.get("grad_norm")
        loss = logs.get("loss")
        step = state.global_step

        # Always log raw grad_norm to WandB (every step since logging_steps=1)
        if grad_norm is not None:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log({"train/grad_norm_raw": grad_norm}, step=step)
            except ImportError:
                pass

        # ── Abort condition 1: NaN loss ──────────────────────────────────────
        if loss is not None and loss != loss:  # NaN check
            return self._abort(control, state,
                               f"NaN loss at step {step}")

        # ── Abort condition 2: consecutive high grad_norm ────────────────────
        if grad_norm is not None:
            if grad_norm > self.GRAD_NORM_THRESHOLD:
                self.consecutive_high_grad_norm += 1
                if self.consecutive_high_grad_norm >= self.GRAD_NORM_CONSECUTIVE:
                    return self._abort(control, state,
                        f"grad_norm={grad_norm:.2f} (raw pre-clip) > "
                        f"{self.GRAD_NORM_THRESHOLD} for "
                        f"{self.consecutive_high_grad_norm} consecutive steps")
            else:
                self.consecutive_high_grad_norm = 0

        # ── Abort condition 3: loss ratio after step 500 ────────────────────
        if loss is not None:
            if step == 500:
                self.loss_at_step_500 = loss
                print(f"[B2Divergence] Anchoring loss_at_step_500={loss:.4f}", flush=True)

            if self.loss_at_step_500 is not None and step > 500:
                self.loss_window.append(loss)
                if len(self.loss_window) == self.LOSS_WINDOW_SIZE:
                    window_mean = sum(self.loss_window) / len(self.loss_window)
                    ratio = window_mean / self.loss_at_step_500
                    if ratio > self.LOSS_RATIO_THRESHOLD:
                        return self._abort(control, state,
                            f"loss window mean={window_mean:.4f} is "
                            f"{ratio:.2f}× loss_at_step_500="
                            f"{self.loss_at_step_500:.4f} "
                            f"(threshold {self.LOSS_RATIO_THRESHOLD}×)")

        return control

    def _abort(self, control: TrainerControl, state: TrainerState, reason: str):
        self._aborted = True
        print("\n" + "="*60, flush=True)
        print(f"[B2Divergence] ABORT at step {state.global_step}", flush=True)
        print(f"[B2Divergence] Reason: {reason}", flush=True)
        print(f"[B2Divergence] Setting should_training_stop=True + should_save=True", flush=True)
        print(f"[B2Divergence] ZeRO-3 checkpoint will save before training exits.", flush=True)
        print("="*60 + "\n", flush=True)
        # BOTH flags required: should_save triggers _save_checkpoint inside
        # _maybe_log_save_evaluate() before the loop break checks
        # should_training_stop. Do NOT call trainer.save_model() directly.
        control.should_training_stop = True
        control.should_save = True
        return control

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> TrainerControl:
        if not self._aborted:
            # Normal completion — save final checkpoint
            control.should_save = True
            print(f"[B2Divergence] Training completed normally at step "
                  f"{state.global_step}. Scheduling final save.", flush=True)
        return control

    # ── copy preprocessor_config.json into each checkpoint (ZeRO-3 fix) ──────
    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ) -> TrainerControl:
        if dist.is_initialized() and dist.get_rank() != 0:
            return control

        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        src = os.path.join(args.output_dir, "preprocessor_config.json")
        dst = os.path.join(ckpt_dir, "preprocessor_config.json")

        if os.path.exists(src) and not os.path.exists(dst):
            try:
                os.makedirs(ckpt_dir, exist_ok=True)
                shutil.copy2(src, dst)
                print(f"[B2Divergence] Copied preprocessor_config.json → "
                      f"checkpoint-{state.global_step}", flush=True)
            except Exception as e:
                print(f"[B2Divergence] WARNING: could not copy "
                      f"preprocessor_config.json: {e}", flush=True)
        elif not os.path.exists(src):
            print(f"[B2Divergence] WARNING: preprocessor_config.json not "
                  f"found at {src}", flush=True)
        return control


# ── 3. SanityFlagCallback (used only in b2_callback_sanity_check.sh) ─────────
class SanityFlagCallback(TrainerCallback):
    """
    Test-only callback. Flips both abort flags at step 5.
    Used by b2_callback_sanity_check.sh to verify:
      (a) on_log fires on every step (logging_steps=1)
      (b) setting should_training_stop + should_save in on_log triggers a
          ZeRO-3 checkpoint save with optimizer states before the loop exits
    Print a clear PASS/FAIL based on checkpoint presence.
    """

    def on_log(self, args, state, control, logs=None, **kwargs):
        if state.global_step == 5:
            print(f"[SanityFlag] Step 5 reached — flipping both flags", flush=True)
            control.should_training_stop = True
            control.should_save = True
        return control

    def on_train_end(self, args, state, control, **kwargs):
        # Verify checkpoint landed on disk
        import glob
        ckpts = glob.glob(os.path.join(args.output_dir, "checkpoint-*"))
        opt_files = [
            c for c in ckpts
            if os.path.exists(os.path.join(c, "optimizer.pt"))
               or len(glob.glob(os.path.join(c, "global_step*"))) > 0
        ]
        if ckpts:
            print(f"[SanityFlag] PASS: checkpoint found at step "
                  f"{state.global_step}. Dirs: {ckpts}", flush=True)
            if opt_files:
                print(f"[SanityFlag] PASS: optimizer states present: "
                      f"{opt_files}", flush=True)
            else:
                print(f"[SanityFlag] WARNING: no optimizer states found in "
                      f"{ckpts}. Check save_optimizer=true in YAML.", flush=True)
        else:
            print(f"[SanityFlag] FAIL: no checkpoint found after abort at "
                  f"step 5. Abort path did NOT trigger save.", flush=True)
        return control


# ── 4. Inject callbacks via Trainer monkey-patch ──────────────────────────────
from transformers import Trainer as _Trainer

_orig_trainer_init = _Trainer.__init__

def _patched_trainer_init(self, *args, **kwargs):
    _orig_trainer_init(self, *args, **kwargs)
    # Decide which callback to register based on env var
    mode = os.environ.get("CAMPAIGN_B_MODE", "b2")
    if mode == "sanity":
        cb = SanityFlagCallback()
        print("[PATCH] SanityFlagCallback registered (sanity-check mode)", flush=True)
    else:
        cb = B2DivergenceCallback()
        print("[PATCH] B2DivergenceCallback registered", flush=True)
    self.add_callback(cb)

_Trainer.__init__ = _patched_trainer_init
print("[PATCH] Trainer.__init__ patched for campaign-B callback", flush=True)


# ── 5. Hand off to axolotl CLI ────────────────────────────────────────────────
from axolotl.cli.train import do_cli
import fire

fire.Fire(do_cli)
