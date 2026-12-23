<img src="docs/banner.svg" alt="Lighter BERT training. Four ways to fine-tune BERT, compared on speed and accuracy." width="100%">

# Improving BERT Fine-Tuning Efficiency

A comparative study of parameter-efficient fine-tuning methods for BERT on the SQuAD v1.1 extractive question answering task. This project implements and benchmarks **four** different fine-tuning strategies to evaluate the trade-offs between model performance, training time, and the number of trainable parameters.

## Table of Contents

- [Overview](#overview)
- [Fine-Tuning Methods](#fine-tuning-methods)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Usage](#usage)
- [Architecture Details](#architecture-details)
- [Evaluation Metrics](#evaluation-metrics)
- [Results & Output](#results--output)
- [Configuration](#configuration)
- [Key Design Decisions](#key-design-decisions)

## Overview

Full fine-tuning of large pre-trained models like BERT is computationally expensive and requires updating all ~110M parameters. This project explores parameter-efficient alternatives that achieve competitive performance while training only a fraction of the parameters.

**Task:** Extractive Question Answering on SQuAD v1.1 (10k train / 1k validation subset)

**Base Model:** `bert-base-uncased` (~110M parameters)

## Fine-Tuning Methods

| Method | Trainable Params | Description |
|--------|-----------------|-------------|
| **Baseline (Full FT)** | ~108M (100%) | All model parameters are updated during training |
| **LoRA** | ~0.3M (<1%) | Low-rank matrices injected into Q/V attention projections |
| **Adapters** | ~2.4M (~2%) | Bottleneck modules inserted after attention & FFN sub-layers |
| **Frozen Layers** | ~54M (~50%) | First 6 transformer layers + embeddings frozen |

## Project Structure

```
NLP/
├── README.md               # Project documentation
├── requirements.txt        # Python dependencies
├── main.ipynb              # Jupyter notebook orchestrating all experiments
├── data_loader.py          # SQuAD v1.1 data loading with configurable subsetting
├── preprocessing.py        # BERT tokenization and answer-span alignment
├── evaluation.py           # F1 Score and Exact Match computation
├── train_baseline.py       # Full fine-tuning training pipeline
├── train_lora.py           # LoRA fine-tuning using HuggingFace PEFT
├── train_adapters.py       # Custom Houlsby-style adapter fine-tuning
├── utils.py                # Timing, parameter counting, results formatting, plotting
├── walkthrough.md          # Project walkthrough document
└── results/                # Generated after running experiments
    ├── results.csv
    ├── comparison_plots.png
    └── efficiency_plot.png
```

## Setup & Installation

### Prerequisites

- Python 3.10+
- pip

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| torch | ≥ 2.0.0 | Deep learning framework |
| transformers | ≥ 4.30.0 | Pre-trained BERT models and tokenizers |
| datasets | ≥ 2.14.0 | SQuAD v1.1 dataset loading |
| peft | ≥ 0.5.0 | LoRA implementation |
| accelerate | ≥ 0.21.0 | Training acceleration utilities |
| matplotlib | ≥ 3.7.0 | Visualization and plotting |
| numpy | ≥ 1.24.0 | Numerical computation |
| tqdm | ≥ 4.65.0 | Progress bars |

## Usage

### Option A: Jupyter Notebook (Recommended)

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb
```

Run the cells sequentially. Each experiment section can be run independently after the initial setup cells (imports & data loading).

### Option B: Google Colab

1. Upload all `.py` files and `main.ipynb` to Colab
2. Enable GPU runtime (`Runtime → Change runtime type → GPU`)
3. Run cells sequentially

## Architecture Details

### Baseline — Full Fine-Tuning

Loads `BertForQuestionAnswering` and updates all parameters using AdamW optimizer with linear warmup scheduling. Learning rate: `3e-5`.

### LoRA (Low-Rank Adaptation)

Uses the HuggingFace PEFT library to inject low-rank decomposition matrices into the **query** and **value** projection layers of all 12 transformer layers.

- **Rank (r):** 8
- **Alpha (α):** 16
- **Dropout:** 0.1
- **Target modules:** `query`, `value`

Each adapted weight matrix update is decomposed as **ΔW = BA** where B ∈ ℝ^(d×r) and A ∈ ℝ^(r×d). With `r=8` and `d=768`, each adaptation adds only `2 × 768 × 8 = 12,288` parameters instead of the full `768 × 768 = 589,824`.

### Adapter Layers (Houlsby-Style)

Custom implementation of bottleneck adapters inserted after both the self-attention and feed-forward sub-layers in every transformer layer.

**Architecture per adapter:**
```
Input (768) → Down-project (768→64) → GELU → Up-project (64→768) → + Residual
```

- Adapters are initialized near-identity (up-projection weights set to zero) so the model starts from the pretrained baseline
- All original BERT weights are frozen; only adapter parameters and the QA classification head are trained
- Learning rate: `1e-3`

### Frozen Lower Layers

Freezes the embedding layer and the first 6 transformer layers (layers 0–5), fine-tuning only layers 6–11 and the QA classification head. Learning rate: `3e-5`.

## Evaluation Metrics

Evaluation follows the standard SQuAD v1.1 protocol:

- **Exact Match (EM):** Percentage of predictions that exactly match the ground truth (after normalization)
- **F1 Score:** Token-level F1 between predicted and ground truth answer spans

Text normalization includes: lowercasing, removing articles (`a`, `an`, `the`), stripping punctuation, and collapsing whitespace.

## Results & Output

The notebook here is saved without its results, so run it to get the numbers. It then creates:

| Output | Location | Description |
|--------|----------|-------------|
| Results table | stdout | Formatted comparison of all methods |
| Results CSV | `results/results.csv` | Machine-readable results |
| Bar charts | `results/comparison_plots.png` | F1, EM, training time, and trainable params comparison |
| Efficiency plot | `results/efficiency_plot.png` | F1 Score vs. Trainable Parameters scatter plot |

## Configuration

The following hyperparameters can be modified in the notebook:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SEED` | 42 | Random seed for reproducibility |
| `NUM_TRAIN` | 10,000 | Training subset size |
| `NUM_VAL` | 1,000 | Validation subset size |
| `MAX_SEQ_LEN` | 384 | Maximum tokenized sequence length |
| `BATCH_SIZE` | 16 | Training and inference batch size |
| `EPOCHS` | 2 | Number of training epochs |
| `MODEL_NAME` | `bert-base-uncased` | Pre-trained BERT model |

## Key Design Decisions

1. **Dataset subsetting** — 10k train / 1k val from SQuAD for practical runtime on consumer hardware
2. **Truncation only** — No sliding window stride; simplifies answer-span mapping during training
3. **Module replacement** for adapters — Cleaner than hooks, gradient-safe, and parameters are naturally part of `model.parameters()`
4. **Near-identity initialization** — Adapter up-projection starts at zero so the network begins from the pretrained checkpoint
5. **Text-level evaluation** — Standard SQuAD eval with full text normalization for fair comparison
