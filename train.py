import argparse
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForTokenClassification, DataCollatorForTokenClassification, Trainer, TrainingArguments, set_seed
from seqeval.metrics import f1_score, precision_score, recall_score
from dataset import LABEL2ID, ID2LABEL
from tokenization import MODEL_NAME, load_tokenizer, build_tokenized_datasets

def metrics(p):
    pred=np.argmax(p.predictions,axis=-1)
    gold=p.label_ids
    a=[[ID2LABEL[int(x)] for x,y in zip(r,g) if y!=-100] for r,g in zip(pred,gold)]
    b=[[ID2LABEL[int(y)] for y in g if y!=-100] for g in gold]
    from dataset import fix_bio
    a=[fix_bio(r) for r in a]
    return {'f1':f1_score(b,a),'precision':precision_score(b,a),'recall':recall_score(b,a)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=float,default=4)
    p.add_argument('--batch-size',type=int,default=16)
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    set_seed(42)
    t=load_tokenizer()
    train,val=build_tokenized_datasets(t)
    if args.smoke: train,val=train[:32],val[:16]
    model=AutoModelForTokenClassification.from_pretrained(MODEL_NAME,num_labels=7,id2label=ID2LABEL,label2id=LABEL2ID)
    output='smoke_model' if args.smoke else 'checkpoint'
    config=TrainingArguments(output_dir=output+'_runs',num_train_epochs=1 if args.smoke else args.epochs,per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=args.batch_size,learning_rate=3e-5,weight_decay=.01,warmup_ratio=.1,eval_strategy='epoch',save_strategy='epoch',load_best_model_at_end=True,metric_for_best_model='f1',greater_is_better=True,save_total_limit=2,logging_steps=50,report_to='none',fp16=torch.cuda.is_available(),seed=42)
    trainer=Trainer(model=model,args=config,train_dataset=train,eval_dataset=val,data_collator=DataCollatorForTokenClassification(t),processing_class=t,compute_metrics=metrics)
    trainer.train()
    print(trainer.evaluate())
    trainer.save_model(output)
    t.save_pretrained(output)

if __name__=='__main__': main()
