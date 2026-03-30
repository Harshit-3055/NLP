from datasets import load_dataset


def load_squad_data(
    num_train_samples: int = 10000,
    num_val_samples: int = 1000,
    seed: int = 42,
):
    print("=" * 50)
    print("  Loading SQuAD v1.1 dataset")
    print("=" * 50)

    dataset = load_dataset("squad")
    train_data = dataset["train"]
    val_data   = dataset["validation"]

    print(f"  Full dataset → Train: {len(train_data):,}  |  Val: {len(val_data):,}")

    if num_train_samples and num_train_samples < len(train_data):
        train_data = train_data.shuffle(seed=seed).select(range(num_train_samples))
        print(f"  Train subset → {len(train_data):,} samples")

    if num_val_samples and num_val_samples < len(val_data):
        val_data = val_data.shuffle(seed=seed).select(range(num_val_samples))
        print(f"  Val   subset → {len(val_data):,} samples")

    ex = train_data[0]
    print(f"\n  Sample example:")
    print(f"    Q: {ex['question'][:80]}…")
    print(f"    C: {ex['context'][:80]}…")
    print(f"    A: {ex['answers']['text'][0]}")
    print()

    return train_data, val_data
