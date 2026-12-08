
from pathlib import Path
from collections import Counter
from analyze_data import read_tsv


DATA_DIR = Path(__file__).resolve().parent / "data"

# Target labels required by Codabench
LABELS = [
    "O",
    "B-PER",
    "I-PER",
    "B-ORG",
    "I-ORG",
    "B-LOC",
    "I-LOC"
]

# Convert labels to numerical IDs
LABEL2ID = {
    label: index
    for index, label in enumerate(LABELS)
}

# Convert numerical IDs back to labels
ID2LABEL = {
    index: label
    for index, label in enumerate(LABELS)
}


def normalize_label(label):
    """Keep supported labels and map others to O."""

    if label in LABEL2ID:
        return label

    return "O"


def fix_bio(labels):
    """Correct invalid BIO transitions."""

    corrected = []

    for label in labels:

        if label.startswith("I-"):

            entity_type = label[2:]

            valid_previous = [
                "B-" + entity_type,
                "I-" + entity_type
            ]

            if not corrected or corrected[-1] not in valid_previous:
                label = "B-" + entity_type

        corrected.append(label)

    return corrected


def prepare_dataset(file_path):
    """Load and preprocess annotated sentences."""

    raw_sentences = read_tsv(file_path)

    processed_sentences = []

    for sentence in raw_sentences:

        tokens = sentence["tokens"]

        # Use the first annotation level
        labels = [
            normalize_label(label)
            for label in sentence["labels1"]
        ]

        labels = fix_bio(labels)

        # Convert string labels into integers
        label_ids = [
            LABEL2ID[label]
            for label in labels
        ]

        assert len(tokens) == len(label_ids)

        processed_sentences.append({
            "tokens": tokens,
            "ner_tags": label_ids
        })

    return processed_sentences


if __name__ == "__main__":

    train_data = prepare_dataset(DATA_DIR / "train.tsv")
    val_data = prepare_dataset(DATA_DIR / "val.tsv")

    print("Label mapping:")
    print(LABEL2ID)

    print("\nTraining sentences:", len(train_data))
    print("Validation sentences:", len(val_data))

    counts = Counter()

    for sentence in train_data:
        counts.update(sentence["ner_tags"])

    print("\nProcessed training label distribution:")

    for label_id, count in sorted(counts.items()):
        print(f"{ID2LABEL[label_id]:10} {count}")

    print("\nProcessed example:")

    example = train_data[0]

    for token, label_id in zip(
        example["tokens"],
        example["ner_tags"]
    ):
        print(
            f"{token:20} "
            f"{ID2LABEL[label_id]:10} "
            f"ID: {label_id}"
        )

    print("\nPreprocessing completed successfully!")