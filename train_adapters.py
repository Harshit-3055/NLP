import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertForQuestionAnswering, get_linear_schedule_with_warmup
from tqdm import tqdm

from utils import Timer, print_model_summary, count_parameters


class AdapterModule(nn.Module):

    def __init__(self, hidden_size: int, adapter_size: int = 64):
        super().__init__()
        self.down_project = nn.Linear(hidden_size, adapter_size)
        self.activation   = nn.GELU()
        self.up_project   = nn.Linear(adapter_size, hidden_size)

        nn.init.xavier_uniform_(self.down_project.weight)
        nn.init.zeros_(self.down_project.bias)
        nn.init.zeros_(self.up_project.weight)
        nn.init.zeros_(self.up_project.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.down_project(x)
        x = self.activation(x)
        x = self.up_project(x)
        return x + residual


class AdaptedBertSelfOutput(nn.Module):

    def __init__(self, original_module, adapter_size: int = 64):
        super().__init__()
        self.dense     = original_module.dense
        self.LayerNorm = original_module.LayerNorm
        self.dropout   = original_module.dropout

        hidden_size = self.dense.out_features
        self.adapter = AdapterModule(hidden_size, adapter_size)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.adapter(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class AdaptedBertOutput(nn.Module):

    def __init__(self, original_module, adapter_size: int = 64):
        super().__init__()
        self.dense     = original_module.dense
        self.LayerNorm = original_module.LayerNorm
        self.dropout   = original_module.dropout

        hidden_size = self.dense.out_features
        self.adapter = AdapterModule(hidden_size, adapter_size)

    def forward(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.adapter(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


def add_adapters(model: BertForQuestionAnswering, adapter_size: int = 64):
    for param in model.parameters():
        param.requires_grad = False

    for layer in model.bert.encoder.layer:
        layer.attention.output = AdaptedBertSelfOutput(
            layer.attention.output, adapter_size
        )
        layer.output = AdaptedBertOutput(
            layer.output, adapter_size
        )

    for param in model.qa_outputs.parameters():
        param.requires_grad = True

    return model


def train_adapters(
    train_dataset,
    val_dataset,
    val_references,
    evaluate_fn,
    device,
    model_name: str = "bert-base-uncased",
    adapter_size: int = 64,
    epochs: int = 2,
    batch_size: int = 16,
    lr: float = 1e-3,
    max_grad_norm: float = 1.0,
):
    print("\n" + "=" * 60)
    print("  ADAPTERS: Bottleneck Adapter Layers")
    print("=" * 60)

    model = BertForQuestionAnswering.from_pretrained(model_name)
    model = add_adapters(model, adapter_size=adapter_size)
    model.to(device)

    trainable, _ = print_model_summary(
        model, f"Adapter BERT (bottleneck={adapter_size})"
    )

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

            pbar = tqdm(train_loader, desc=f"Adapter Epoch {epoch + 1}/{epochs}")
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
