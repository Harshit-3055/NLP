import re
import string
import collections
import torch
from torch.utils.data import DataLoader


def _normalize_answer(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = " ".join(text.split())
    return text


def _compute_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = _normalize_answer(prediction).split()
    gold_tokens = _normalize_answer(ground_truth).split()
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    precision = num_common / len(pred_tokens)
    recall    = num_common / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def _compute_em(prediction: str, ground_truth: str) -> float:
    return float(_normalize_answer(prediction) == _normalize_answer(ground_truth))


def evaluate_qa_model(
    model,
    val_dataset,
    val_references: list[dict],
    device: torch.device,
    batch_size: int = 32,
):
    model.eval()
    loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    all_start_logits = []
    all_end_logits   = []

    with torch.no_grad():
        for batch in loader:
            inputs = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**inputs)

            if hasattr(outputs, "start_logits"):
                all_start_logits.append(outputs.start_logits.cpu())
                all_end_logits.append(outputs.end_logits.cpu())
            else:
                all_start_logits.append(outputs[0].cpu())
                all_end_logits.append(outputs[1].cpu())

    start_logits = torch.cat(all_start_logits, dim=0)
    end_logits   = torch.cat(all_end_logits,   dim=0)

    total_em = 0.0
    total_f1 = 0.0

    for i in range(len(val_references)):
        ref     = val_references[i]
        offsets = ref["offset_mapping"]
        context = ref["context"]

        s_logits = start_logits[i]
        e_logits = end_logits[i]

        start_idx = torch.argmax(s_logits).item()
        end_idx   = torch.argmax(e_logits).item()

        if end_idx < start_idx:
            end_idx = start_idx

        if (
            start_idx < len(offsets)
            and end_idx < len(offsets)
            and offsets[start_idx][0] is not None
            and offsets[end_idx][1] is not None
        ):
            pred_start_char = offsets[start_idx][0]
            pred_end_char   = offsets[end_idx][1]
            predicted_text  = context[pred_start_char:pred_end_char]
        else:
            predicted_text = ""

        gold_answers = ref["answers"]
        if not gold_answers:
            gold_answers = [""]

        best_em = max(_compute_em(predicted_text, ans) for ans in gold_answers)
        best_f1 = max(_compute_f1(predicted_text, ans) for ans in gold_answers)

        total_em += best_em
        total_f1 += best_f1

    n = len(val_references)
    metrics = {
        "em": 100.0 * total_em / n,
        "f1": 100.0 * total_f1 / n,
    }
    print(f"[Eval] EM = {metrics['em']:.2f}%  |  F1 = {metrics['f1']:.2f}%")
    return metrics
