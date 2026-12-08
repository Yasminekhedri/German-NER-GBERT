
from dataset import prepare_dataset, DATA_DIR, ID2LABEL
from tokenization import load_tokenizer, MAX_LENGTH


tokenizer = load_tokenizer()

max_tokens = 0
problem_count = 0
truncated_count = 0

for filename in ["train.tsv", "val.tsv"]:

    sentences = prepare_dataset(DATA_DIR / filename)

    print(f"\nChecking {filename}...")

    for index, sentence in enumerate(sentences):

        tokens = sentence["tokens"]
        labels = sentence["ner_tags"]

        encoded = tokenizer(
            tokens,
            is_split_into_words=True,
            truncation=False,
            padding=False
        )

        word_ids = encoded.word_ids()

        max_tokens = max(
            max_tokens,
            len(encoded["input_ids"])
        )

        covered_words = {
            word_id for word_id in word_ids
            if word_id is not None
        }

        missing_words = (
            set(range(len(tokens))) - covered_words
        )

        if len(encoded["input_ids"]) > MAX_LENGTH:
            truncated_count += 1

        if missing_words:

            problem_count += 1

            if problem_count <= 10:

                print("\nProblem detected!")
                print("File:", filename)
                print("Sentence index:", index)
                print("Original tokens:", len(tokens))
                print("Encoded tokens:", len(word_ids))

                for word_id in sorted(missing_words):

                    print(
                        "Missing word:",
                        repr(tokens[word_id]),
                        "| Label:",
                        ID2LABEL[labels[word_id]],
                        "| Unicode:",
                        [
                            f"U+{ord(c):04X}"
                            for c in tokens[word_id]
                        ]
                    )

print("\n" + "=" * 50)
print("DIAGNOSTIC RESULTS")
print("=" * 50)

print("Maximum encoded length:", max_tokens)
print("Current MAX_LENGTH:", MAX_LENGTH)
print("Sentences exceeding MAX_LENGTH:", truncated_count)
print("Sentences with missing words:", problem_count)