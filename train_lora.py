import torch
from torch.utils.data import DataLoader
from transformers import BertForQuestionAnswering, get_linear_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm

from utils import Timer, print_model_summary, count_parameters


def train_lora(
    train_dataset,
    val_dataset,
    val_references,
    evaluate_fn,
    device,
    model_name: str = "bert-base-uncased",
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 1e-4,
    max_grad_norm: float = 1.0,
):
    print("\n" + "=" * 60)
    print("  LoRA: Low-Rank Adaptation")
    print("=" * 60)

    base_model = BertForQuestionAnswering.from_pretrained(model_name)

    lora_config = LoraConfig(
        task_type=TaskType.QUESTION_ANS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=["query", "value"],
        bias="none",
    )

    model = get_peft_model(base_model, lora_config)
    model.to(device)

    trainable, _ = print_model_summary(model, f"LoRA (r={lora_r}, α={lora_alpha})")
    model.print_trainable_parameters()

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=0.01,
    )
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

            pbar = tqdm(train_loader, desc=f"LoRA Epoch {epoch + 1}/{epochs}")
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
