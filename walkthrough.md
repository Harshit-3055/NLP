# BERT Fine-Tuning Efficiency — Project Walkthrough

## Project Location

All files are in:
```
/Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/
```

## Project Structure

| File | Purpose |
|------|---------|
| [requirements.txt](file:///Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/requirements.txt) | Python dependencies |
| [utils.py](file:///Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/utils.py) | Timing, parameter counting, results table, plotting |
| [data_loader.py](file:///Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/data_loader.py) | SQuAD v1.1 loading with configurable subsetting |
| [preprocessing.py](file:///Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/preprocessing.py) | BERT tokenization + answer span alignment |
| [evaluation.py](file:///Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/evaluation.py) | F1 and Exact Match scoring (standard SQuAD eval) |
| [train_baseline.py](file:///Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/train_baseline.py) | Full fine-tuning of all ~110M parameters |
| [train_lora.py](file:///Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/train_lora.py) | LoRA (r=8, α=16) targeting Q/V projections via PEFT |
| [train_adapters.py](file:///Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/train_adapters.py) | Custom Houlsby-style bottleneck adapters (d=64) |
| [main.ipynb](file:///Users/harshitagrawal/.gemini/antigravity/scratch/bert-efficient-finetuning/main.ipynb) | Jupyter notebook orchestrating all experiments |

---

## Experiments Implemented

### 1. Baseline — Full Fine-Tuning
- All `BertForQuestionAnswering` parameters updated
- ~108M trainable parameters
- LR: 3e-5, AdamW with linear warmup

### 2. LoRA (Low-Rank Adaptation)
- Uses HuggingFace **PEFT** library
- Targets `query` and `value` projection matrices in all 12 attention layers
- Config: `r=8`, `alpha=16`, `dropout=0.1`
- ~0.3M trainable parameters
- LR: 1e-4

### 3. Adapter Layers
- **Custom implementation** of Houlsby-style bottleneck adapters
- Architecture: `768 → 64 → GELU → 64 → 768 + residual`
- Inserted after both self-attention and FFN sub-layers in every transformer layer
- Base BERT weights frozen, only adapters + QA head trained
- ~2.4M trainable parameters
- LR: 1e-3

### 4. Frozen Lower Layers (Mandatory Extension)
- First 6 transformer layers + embeddings frozen
- Top 6 layers + QA head fine-tuned
- ~54M trainable parameters
- LR: 3e-5

---

## How to Run

### Option A: Jupyter Notebook (recommended)
```bash
cd bert-efficient-finetuning
pip install -r requirements.txt
jupyter notebook main.ipynb
```
Run cells sequentially. Each experiment section can be run independently after cells 1–2 (imports & data loading).

### Option B: Google Colab
Upload all `.py` files + `main.ipynb` to Colab. Enable GPU runtime for faster training.

---

## Key Design Decisions

1. **Dataset subset**: 10k train / 1k val from SQuAD for practical runtime
2. **Truncation only** (no sliding window stride) to simplify training data mapping
3. **Adapter insertion**: Module replacement rather than hooks — cleaner, gradient-safe, and parameters are naturally part of `model.parameters()`
4. **Near-identity init** for adapters (up-projection initialized to zeros) so the model starts from the pretrained baseline
5. **Text-level evaluation**: Standard SQuAD eval with text normalization (lowercase, remove articles/punctuation)

## Output

- **Results table** printed to stdout and saved as `results/results.csv`
- **Bar charts** comparing F1, EM, time, and params → `results/comparison_plots.png`
- **Efficiency scatter** (F1 vs trainable params) → `results/efficiency_plot.png`
