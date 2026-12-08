from transformers import AutoTokenizer
from dataset import prepare_dataset, DATA_DIR

MODEL_NAME = 'deepset/gbert-base'
MAX_LENGTH = 512

def load_tokenizer(path=MODEL_NAME):
    return AutoTokenizer.from_pretrained(path, use_fast=True)

def encode_words(words, tokenizer, labels=None):
    """Preserve every original word; split long inputs at word boundaries."""
    enc = tokenizer(list(words), is_split_into_words=True, add_special_tokens=False, truncation=False, verbose=False)
    pieces = [[] for _ in words]
    for idx, token in zip(enc.word_ids(), enc['input_ids']):
        if idx is not None:
            pieces[idx].append(token)
    limit = min(MAX_LENGTH, tokenizer.model_max_length) - 2
    chunks = []
    ids, positions, targets = [], [], []
    def flush():
        if not ids:
            return
        full = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]
        # GBERT adds one CLS before and one SEP after the input.
        item = {'input_ids': full, 'attention_mask': [1]*len(full)}
        if labels is not None:
            item['labels'] = [-100] + targets + [-100]
        chunks.append((item, [p+1 for p in positions]))
    for i, part in enumerate(pieces):
        part = part or [tokenizer.unk_token_id]
        if len(part) > limit:
            part = [tokenizer.unk_token_id]
        if len(ids)+len(part)>limit:
            flush()
            ids, positions, targets = [], [], []
        positions.append(len(ids))
        ids.extend(part)
        if labels is not None:
            targets.extend([labels[i]]+[-100]*(len(part)-1))
    flush()
    assert sum(len(p) for _,p in chunks)==len(words)
    return chunks

def build_tokenized_datasets(tokenizer):
    result=[]
    for name in ['train.tsv','val.tsv']:
        rows=[]
        for s in prepare_dataset(DATA_DIR/name):
            rows.extend(item for item,_ in encode_words(s['tokens'],tokenizer,s['ner_tags']))
        result.append(rows)
        print(name, len(rows), 'encoded sequences', flush=True)
    return result

if __name__=='__main__':
    t=load_tokenizer()
    for rows in build_tokenized_datasets(t):
        print('Supervised words:',sum(sum(x!=-100 for x in r['labels']) for r in rows))
