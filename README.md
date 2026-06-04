# Specialising Open-Source Vision-Language Models for Medical Applications

**Thesis:** *Specializing open-source vision-language models for medical applications: a comparison across model sizes*
**Author:** Anvarbek Kuziboev
**Supervisors:** Xavier Theimer-Lienhard, Mary-Anne Hartley
**Lab:** LiGHT — Learning in Health Technologies, EPFL
**Degree:** M.Sc. Computer Science, EPFL, June 2026

---

## What this repository contains

The scripts used to produce every reported result in the above thesis.
Two model families are fine-tuned and evaluated:

- **LLaMA-3.2-11B-Vision-Instruct** (Axolotl + DeepSpeed ZeRO-3, SLURM)
- **LFM2-VL-450M** (custom `torchrun` DDP launcher, Hugging Face `Trainer`)

Key findings reproduced by this code:

1. **Joint condition** (Objective 1): fine-tuning requires both sufficient training data *and* ≥ 83 % instruction-following content to achieve above-baseline GMAI-MMBench accuracy.
2. **Instruction-following threshold** (Objective 2): a sharp transition between 71 % and 83 % LLaVA-Instruct fraction; below-threshold models generate verbose chain-of-thought that suppresses accuracy.
3. **Modality split** (Objective 3): radiology-only and pathology-only subsets perform comparably to a matched random split; no modality-specific benefit within a single-epoch regime.
4. **Corrected lmms-eval pipeline**: `max_new_tokens = 256` for GMAI-MMBench, 512 for SLAKE/PathVQA eliminates the token-budget artifact that would otherwise suppress open-ended answers.

---

## Repository layout

```
training/
  llama/                     §2.3 – LLaMA-3.2-11B-Vision-Instruct Axolotl configs
    llama_conservative.yaml  Canonical recipe (LR=1e-5, seq=4096, 685 K samples, 1 epoch)
    llama_aggressive.yaml    High-LR ablation cell (LR=1e-4, seq=2048)
    deepspeed_zero3.json     DeepSpeed ZeRO-3 config (no offload, GH200-tuned)
    train_wrapper.py         Trainer callback with B2DivergenceCallback
    mixing_sweep/            §3.2.2 – 6-point LLaVA-fraction sweep configs
  lfm2/                      §2.3 – LFM2-VL-450M custom HF Trainer
    train_lfm2.py            torchrun DDP launcher (streaming, memory-mapped)
    lfm2_conservative.yaml   Reference config (LR=1e-5, seq=4096)
    lfm2_aggressive.yaml     Reference config (LR=1e-4, seq=2048)

data/
  mixing_sweep/              §3.2.2 – LLaVA-fraction subset construction
    create_llava_subsets.py  Creates 4 head-of-file LLaVA subsets (15 K–305 K)
    make_shuffled_subset.py  Creates seed-42 shuffled 305 K subset (control)
  pillar2/                   §3.3 – PMC-VQA modality split (Objective 3)
    classify_pmcvqa.py       Rule-based keyword classifier → radiology / pathology
    build_splits.py          Saves size-matched dataset splits to disk

evaluation/
  eval_corrected.sh          §2.5 – Corrected-budget lmms-eval launcher
                             (max_new_tokens 256/512/512 for GMAI/SLAKE/PathVQA)
  lmms_eval/
    models/
      llama_vision.py        lmms-eval adapter for LLaMA-3.2-11B-Vision-Instruct
      lfm2_vl.py             lmms-eval adapter for LFM2-VL-450M
    tasks/gmai/
      gmai.yaml              GMAI-MMBench task definition (corrected token budget)
      utils.py               Prompt builder and answer extractor for GMAI

slurm/
  train_llama_conservative.sh   §3.1 – SLURM launcher, canonical LLaMA run
  train_llama_aggressive.sh     §3.1 – SLURM launcher, aggressive LR cell (B2)
  train_lfm2_conservative.sh    §3.1 – SLURM launcher, LFM2 conservative (B1)
  train_lfm2_aggressive.sh      §3.1 – SLURM launcher, LFM2 aggressive (B3)
  train_llama_mixing_template.sh  §3.2.2 – Representative mixing-sweep launcher
  phase3_lfm2_mixing/           §3.2.2 – LFM2 6-point sweep launchers
  phase3_lfm2_ablations/        §3.2.1 – LFM2 single-dataset ablation launchers

analysis/
  figures/
    make_campaign_b.py          Figure 3.1 – 2×2 factorial bar charts
    make_mixing_curve.py        Figure 3.2 – mixing-sweep line plots
    make_ablation_heatmap.py    Figure 3.4 – LFM2 single-dataset ablation heatmap
    make_lfm2_modality_matrix.py  Figure 3.4 – LFM2 Δ-vs-base heatmap
  qualitative/
    step1_inspect.py            §4.2 – Sample inspection / answer-length statistics
    step2_infer.py              §4.2 – 4-model inference for qualitative figure
```

---

## Data sources (not included in this repository)

| Dataset | Source | License |
|---------|--------|---------|
| PMC-VQA | [HuggingFace: xmcmic/PMC-VQA](https://huggingface.co/datasets/xmcmic/PMC-VQA) | CC BY 4.0 |
| LLaVA-Instruct 158K | [HuggingFace: liuhaotian/LLaVA-Instruct-150K](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) | CC BY 4.0 |
| MedTrinity-25M | [HuggingFace: UCSC-VLAA/MedTrinity-25M-Full](https://huggingface.co/datasets/UCSC-VLAA/MedTrinity-25M-Full) | CC BY 4.0 |
| BUSI (breast ultrasound) | [Kaggle: aysendegerli/busi-dataset](https://www.kaggle.com/datasets/aysendegerli/busi-dataset) | Research use |
| COVIDx-US | [GitHub: lindawangg/COVID-Net](https://github.com/lindawangg/COVID-Net) | MIT |
| CT2USforKidneySeg | [HuggingFace: rfbr-ai/CT2USforKidneySeg](https://huggingface.co/datasets/rfbr-ai/CT2USforKidneySeg) | Research use |
| IU X-ray | [HuggingFace: IUXRay](https://huggingface.co/datasets/silatus/iu_xray) | Research use |
| DDTI (thyroid ultrasound) | [Kaggle: dasmehdixtr/ddti-thyroid-ultrasound-images](https://www.kaggle.com/datasets/dasmehdixtr/ddti-thyroid-ultrasound-images) | **License TBC — confirm before redistribution** |
| GMAI-MMBench | [HuggingFace: louis-mart/GMAI-MMBench-val](https://huggingface.co/datasets/louis-mart/GMAI-MMBench-val) | CC BY 4.0 |
| SLAKE | [HuggingFace: BoKelvin/SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE) | CC BY 4.0 |
| PathVQA | [HuggingFace: flaviagiammarino/path-vqa](https://huggingface.co/datasets/flaviagiammarino/path-vqa) | MIT |

## Model sources

| Model | Source |
|-------|--------|
| LLaMA-3.2-11B-Vision-Instruct | [alpindale/Llama-3.2-11B-Vision-Instruct](https://huggingface.co/alpindale/Llama-3.2-11B-Vision-Instruct) (Meta license) |
| LFM2-VL-450M | [LiquidAI/LFM2-VL-450M](https://huggingface.co/LiquidAI/LFM2-VL-450M) (Liquid AI proprietary — check license before use) |

---

## Setup

### 1. Environment variables

Copy `.env.example` to `.env` and fill in every value:

```bash
cp .env.example .env
# edit .env with your cluster paths, SLURM account, and API keys
source .env
```

The following variables are required:

| Variable | Description |
|----------|-------------|
| `CAPSTOR_HOME` | Project-space home (models saved here) |
| `DATA_ROOT` | Root of pre-processed dataset storage |
| `SCRATCH_ROOT` | Fast scratch for dataset caches |
| `CLUSTER_HOME` | Cluster login home |
| `SLURM_ACCOUNT` | SLURM billing account |
| `SLURM_PARTITION` | SLURM partition name |
| `EDF_FILE` | Container descriptor path (cluster-specific) |
| `EDF_NCCL_FILE` | NCCL-tuned container variant |
| `WANDB_API_KEY` | Weights & Biases API key |
| `HF_TOKEN` | Hugging Face access token |

### 2. Dependencies

**LLaMA training** uses [Axolotl](https://github.com/axolotl-org/axolotl) with DeepSpeed ZeRO-3.
**LFM2 training** uses `transformers==4.57.6`, `torch>=2.4`, and `torchrun` DDP.
**Evaluation** uses a local clone of [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) at commit `6c7cc42`.
The custom model adapters (`evaluation/lmms_eval/models/`) and GMAI task definition (`evaluation/lmms_eval/tasks/gmai/`) must be placed inside the lmms-eval source tree.

**Framework versions used in the thesis:**
`transformers==4.57.6`, `axolotl≈0.7.x`, `deepspeed==0.16.x`, `torch==2.7.0`, `lmms-eval@6c7cc42`

### 3. Dataset preprocessing

Datasets must be converted to the Axolotl `chat_template` format (each sample is a list of `messages` with role/content dicts and base64-encoded images) before training. The thesis used an internal conversion pipeline; scripts for this are not included but the expected schema matches standard Axolotl HF-dataset format.

### 4. Running training

After filling `.env`, submit LLaMA jobs with:

```bash
sbatch slurm/train_llama_conservative.sh    # conservative cell
sbatch slurm/train_llama_aggressive.sh      # aggressive LR cell
```

Submit LFM2 jobs with:

```bash
sbatch slurm/train_lfm2_conservative.sh
sbatch slurm/train_lfm2_aggressive.sh
```

All SLURM scripts auto-detect the latest checkpoint and resume from it — re-submit to continue a preempted run.

### 5. Running evaluation

```bash
# Usage: bash evaluation/eval_corrected.sh <LABEL> <CHECKPOINT_PATH> <llama|lfm2> [benchmarks]
bash evaluation/eval_corrected.sh llama-mixed /path/to/checkpoint llama
bash evaluation/eval_corrected.sh lfm2-mixed  /path/to/checkpoint lfm2
```

This script generates per-benchmark SLURM jobs with the corrected token budgets and submits them.

### 6. Reproducing figures

```bash
cd analysis/figures
python make_campaign_b.py            # Figure 3.1
python make_mixing_curve.py          # Figure 3.2
python make_ablation_heatmap.py      # Figure 3.4 (ablation panel)
python make_lfm2_modality_matrix.py  # Figure 3.4 (modality panel)
```

Each script reads hardcoded result values (traced to `master_corrected_table.csv`) and writes a `fig_*.png` to the same directory.

---

## Ethical considerations

The models and training recipes in this repository are **research artefacts** produced in an academic context. They have not been validated for clinical use, are not CE-marked or FDA-cleared, and must not be deployed in any clinical decision-support system or used to inform patient care. Medical imaging AI requires extensive clinical validation, regulatory approval, and domain expert oversight before any patient-facing application.

---

## Citation

If you use this code, please cite the thesis:

```
@mastersthesis{kuziboev2026vlm,
  author  = {Kuziboev, Anvarbek},
  title   = {Specializing open-source vision-language models for medical applications:
             a comparison across model sizes},
  school  = {École Polytechnique Fédérale de Lausanne (EPFL)},
  year    = {2026},
  advisor = {Theimer-Lienhard, Xavier and Hartley, Mary-Anne},
  type    = {M.Sc. thesis},
}
```
