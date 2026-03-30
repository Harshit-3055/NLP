import torch
from torch.utils.data import DataLoader
from transformers import BertForQuestionAnswering, get_linear_schedule_with_warmup
from tqdm import tqdm

from utils import Timer, print_model_summary, count_parameters


def train_baseline(
    train_dataset,
    val_dataset,
    val_references,
    evaluate_fn,
    device,
    model_name: str = "bert-base-uncased",
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 3e-5,
    max_grad_norm: float = 1.0,
):
    print("\n" + "=" * 60)
    print("  BASELINE: Full Fine-Tuning")
    print("=" * 60)

    model = BertForQuestionAnswering.from_pretrained(model_name)
    model.to(device)
    trainable, _ = print_model_summary(model, "Baseline BERT (Full Fine-Tuning)")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps,
    )

    with Timer() as timer:
        for epoch in range(epochs):
            model.train()
            running_loss = 0.0

            pbar = tqdm(train_loader, desc=f"Baseline Epoch {epoch + 1}/{epochs}")
            for step, batch in enumerate(pbar):
                batch = {k: v.to(device) for k, v in batch.items()}

                outputs = model(**batch)
                loss = outputs.loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                running_loss += loss.item()
                if (step + 1) % 50 == 0:
                    pbar.set_postfix(loss=running_loss / (step + 1))

            avg_loss = running_loss / len(train_loader)
            print(f"  Epoch {epoch + 1} — avg loss: {avg_loss:.4f}")

    print(f"  Training time: {timer.elapsed:.1f}s")

    metrics = evaluate_fn(model, val_dataset, val_references, device)

    return model, timer.elapsed, trainable, metrics
