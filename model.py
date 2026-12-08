from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForTokenClassification
from tokenization import load_tokenizer, encode_words
from dataset import fix_bio


class Model:
    def __init__(self):
        path = Path(__file__).resolve().parent / "checkpoint"

        self.tokenizer = load_tokenizer(str(path))
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = (
            AutoModelForTokenClassification
            .from_pretrained(path, local_files_only=True)
            .to(self.device)
            .eval()
        )

    def _predict_sentence(self, words):
        if not words:
            return []

        labels = []

        for item, positions in encode_words(words, self.tokenizer):
            inputs = {
                k: torch.tensor([v], device=self.device)
                for k, v in item.items()
            }

            logits = self.model(**inputs).logits
            ids = logits[0, positions].argmax(-1).tolist()

            labels.extend(
                self.model.config.id2label[i] for i in ids
            )

        return fix_bio(labels)

    @torch.inference_mode()
    def predict(self, x_test: np.ndarray) -> np.ndarray:
        x = np.asarray(x_test)

        # Codabench: one sentence as a 1D token array.
        if x.ndim == 1:
            words = [str(word) for word in x]
            result = self._predict_sentence(words)

        # Local TSV testing: token ID and token columns.
        elif x.ndim == 2 and x.shape[1] == 2:
            result = []
            words = []

            for idx, word in x:
                if str(idx).strip() in ("1", "1.0") and words:
                    result.extend(self._predict_sentence(words))
                    words = []

                words.append(str(word))

            if words:
                result.extend(self._predict_sentence(words))

        else:
            raise ValueError(f"Unsupported input shape: {x.shape}")

        assert len(result) == len(x)

        return np.asarray(result, dtype=str)
