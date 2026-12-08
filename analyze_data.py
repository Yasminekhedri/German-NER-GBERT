
from pathlib import Path
from collections import Counter


DATA_DIR = Path(__file__).resolve().parent / "data"


def read_tsv(file_path):
    """Read sentences and their two annotation levels."""

    sentences = []
    tokens = []
    labels1 = []
    labels2 = []

    with open(file_path, "r", encoding="utf-8-sig") as file:
        for line in file:
            line = line.strip()

            # Empty line marks the end of a sentence
            if not line:
                if tokens:
                    sentences.append({
                        "tokens": tokens,
                        "labels1": labels1,
                        "labels2": labels2
                    })

                    tokens = []
                    labels1 = []
                    labels2 = []

                continue

            # Ignore source comments
            if line.startswith("#"):
                continue

            # Split the TSV columns
            parts = line.split("\t")

            if len(parts) != 4:
                raise ValueError(f"Invalid row: {line}")

            token_id, token, label1, label2 = parts

            tokens.append(token)
            labels1.append(label1)
            labels2.append(label2)

    # Save the last sentence
    if tokens:
        sentences.append({
            "tokens": tokens,
            "labels1": labels1,
            "labels2": labels2
        })

    return sentences


def analyze_dataset(sentences, name):
    """Display dataset statistics."""

    lengths = [len(s["tokens"]) for s in sentences]

    level1 = Counter()
    level2 = Counter()

    for sentence in sentences:
        level1.update(sentence["labels1"])
        level2.update(sentence["labels2"])

    print("\n" + "=" * 50)
    print(f"{name} DATASET")
    print("=" * 50)

    print("Number of sentences:", len(sentences))
    print("Total tokens:", sum(lengths))
    print("Average sentence length:", round(
        sum(lengths) / len(lengths), 2
    ))
    print("Maximum sentence length:", max(lengths))

    print("\nLevel 1 label distribution:")

    for label, count in level1.most_common():
        print(f"{label:15} {count:8}")

    print("\nLevel 2 label distribution:")

    for label, count in level2.most_common():
        print(f"{label:15} {count:8}")

    print("\nExample sentence:")

    example = sentences[0]

    for token, label1, label2 in zip(
        example["tokens"],
        example["labels1"],
        example["labels2"]
    ):
        print(f"{token:20} {label1:12} {label2:12}")


if __name__ == "__main__":

    train_data = read_tsv(DATA_DIR / "train.tsv")
    val_data = read_tsv(DATA_DIR / "val.tsv")

    analyze_dataset(train_data, "TRAINING")
    analyze_dataset(val_data, "VALIDATION")