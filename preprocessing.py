import torch
from torch.utils.data import Dataset
from transformers import BertTokenizerFast


class SQuADDataset(Dataset):

    def __init__(self, encodings: dict):
        self.encodings = encodings

    def __getitem__(self, idx):
        return {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}

    def __len__(self):
        return len(self.encodings["input_ids"])


def get_tokenizer(model_name: str = "bert-base-uncased"):
    return BertTokenizerFast.from_pretrained(model_name)


def preprocess_training_data(dataset, tokenizer, max_length: int = 384):

    questions = [str(q).strip() for q in dataset["question"]]
    contexts  = [str(c) for c in dataset["context"]]

    tok = tokenizer(
        questions,
        contexts,
        max_length=max_length,
        truncation="only_second",
        padding="max_length",
        return_offsets_mapping=True,
    )

    start_positions = []
    end_positions   = []

    for i in range(len(questions)):
        offsets  = tok["offset_mapping"][i]
        answer   = dataset[i]["answers"]
        start_ch = answer["answer_start"][0]
        end_ch   = start_ch + len(answer["text"][0])

        seq_ids = tok.sequence_ids(i)
        ctx_start = ctx_end = None
        for idx, sid in enumerate(seq_ids):
            if sid == 1:
                if ctx_start is None:
                    ctx_start = idx
                ctx_end = idx

        if ctx_start is None or ctx_end is None:
            start_positions.append(0)
            end_positions.append(0)
            continue

        if offsets[ctx_start][0] > start_ch or offsets[ctx_end][1] < end_ch:
            start_positions.append(0)
            end_positions.append(0)
            continue

        t = ctx_start
        while t <= ctx_end and offsets[t][0] <= start_ch:
            t += 1
        start_positions.append(t - 1)

        t = ctx_end
        while t >= ctx_start and offsets[t][1] >= end_ch:
            t -= 1
        end_positions.append(t + 1)

    features = {
        "input_ids":       tok["input_ids"],
        "attention_mask":  tok["attention_mask"],
        "token_type_ids":  tok["token_type_ids"],
        "start_positions": start_positions,
        "end_positions":   end_positions,
    }
    print(f"[Preprocessing] {len(questions)} training examples tokenized.")
    return SQuADDataset(features)


def preprocess_validation_data(dataset, tokenizer, max_length: int = 384):

    questions = [str(q).strip() for q in dataset["question"]]
    contexts  = [str(c) for c in dataset["context"]]

    tok = tokenizer(
        questions,
        contexts,
        max_length=max_length,
        truncation="only_second",
        padding="max_length",
        return_offsets_mapping=True,
    )

    offset_mappings = tok.pop("offset_mapping")

    features = {
        "input_ids":      tok["input_ids"],
        "attention_mask": tok["attention_mask"],
        "token_type_ids": tok["token_type_ids"],
    }

    val_references = []
    for i in range(len(questions)):
        val_references.append({
            "answers":        dataset[i]["answers"]["text"],
            "context":        contexts[i],
            "offset_mapping": offset_mappings[i],
        })

    print(f"[Preprocessing] {len(questions)} validation examples tokenized.")
    return SQuADDataset(features), val_references
