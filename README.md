# German NER baseline
Extract public_data.zip into data/ (train.tsv, val.tsv, test_x.tsv, test_y.tsv).
Install PyTorch appropriate for your CPU/GPU, then pip install -r requirements.txt.
Run python tokenization.py. Expected supervised words: 452853 train, 41653 validation.
Run python train.py --smoke --batch-size 2 for a small test. Full GPU training: python train.py --epochs 4 --batch-size 16. Best validation entity F1 checkpoint is saved in checkpoint/.
The baseline uses level-1 exact BIO labels; other tags become O. Missing subwords become UNK, and long sequences are split at word boundaries. First-subword supervision is used.
Submission draft: package model.py, tokenization.py, dataset.py, analyze_data.py and checkpoint/ at ZIP root. Verify official input schema before submission: model.py currently assumes (n,2) token ID and token columns, inferred from public test TSV. Do not include smoke_model or training data. No model weights are included in this source bundle.
