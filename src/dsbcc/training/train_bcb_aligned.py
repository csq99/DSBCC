"""Independent-encoder BCB pilot. Official-style concatenation head; no novelty claim.

CodeBERT pools CLS; decoder models pool the last nonpadding token. Each function
has a 400-token budget. Epoch validation selects a checkpoint at fixed threshold
0.5, then its validation predictions select a threshold before any test scoring.
"""
import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, matthews_corrcoef, roc_auc_score, average_precision_score, precision_recall_curve
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from prepare_bcb import ROOT, DATA, load_functions, read_pairs, write_json


class PairModel(nn.Module):
    def __init__(self, path, attention):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(path, local_files_only=True, torch_dtype=torch.float32, attn_implementation=attention)
        self.decoder = self.encoder.config.model_type in ('qwen2', 'qwen3', 'llama')
        self.encoder.config.use_cache = False
        self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        h = self.encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(.1), nn.Linear(2*h,h), nn.Tanh(), nn.Dropout(.1), nn.Linear(h,2))

    def encode(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        if self.decoder:
            return hidden[torch.arange(len(ids),device=ids.device), mask.sum(1)-1]
        return hidden[:,0,:]

    def forward(self, ids, mask):
        emb = self.encode(ids,mask)
        return self.head(emb.reshape(-1,2*emb.shape[-1]))


class Pairs(Dataset):
    def __init__(self, rows, tokens): self.rows, self.tokens = rows,tokens
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        a,b,y = self.rows[i]
        return self.tokens[a],self.tokens[b],y


def binary_metrics(labels, probs, threshold):
    pred = (probs >= threshold).astype(int)
    return {'n':len(labels),'threshold':float(threshold),'accuracy':float(accuracy_score(labels,pred)),
            'precision':float(precision_score(labels,pred,zero_division=0)),
            'recall':float(recall_score(labels,pred,zero_division=0)),
            'f1':float(f1_score(labels,pred,zero_division=0)),
            'mcc':float(matthews_corrcoef(labels,pred)), 'roc_auc':float(roc_auc_score(labels,probs)),
            'average_precision':float(average_precision_score(labels,probs))}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',choices=['codebert','deepseek'],required=True)
    ap.add_argument('--gpu',type=int,required=True)
    ap.add_argument('--seed',type=int,default=123456)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--train-percent',type=int,choices=[10,100],required=True)
    args=ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise RuntimeError('Need exactly one visible CUDA GPU')
    torch.set_num_threads(4)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    attention='eager' if args.model=='deepseek' else 'sdpa'
    modelpath=ROOT.parents[1]/'models'/({'codebert':'codebert-base','deepseek':'DeepSeek-R1-Distill-Qwen-1.5B'}[args.model])
    out=ROOT/'runs'/f'aligned_{args.model}_train{args.train_percent}_seed{args.seed}{"_smoke" if args.smoke else ""}'
    protocol={'model':args.model,'model_path':str(modelpath),'seed':args.seed,'training':'full',
        'train_file':f'train_official{args.train_percent}.txt','valid_file':'valid_official10.txt','test_file':'test.txt',
        'epochs':2,'batch_pairs':4,'gradient_accumulation':4,'eval_function_batch':16,
        'max_tokens_per_function':400,'learning_rate':5e-5,'weight_decay':0.0,'warmup_ratio':0.5,
        'pooling':'CLS' if args.model=='codebert' else 'last nonpadding token',
        'head':'ordered concatenation, dropout 0.1, Linear(2h,h), tanh, dropout, Linear(h,2)',
        'attention':attention,'parameter_dtype':'fp32','autocast':'bf16','smoke':args.smoke,
        'data_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (DATA/'data.jsonl',DATA/f'train_official{args.train_percent}.txt',DATA/'valid_official10.txt',DATA/'test.txt',DATA/'audit.json')}}
    if out.exists() and any(out.iterdir()):
        marker=out/('smoke_result.json' if args.smoke else 'metrics.json')
        if marker.exists() and json.loads((out/'run_config.json').read_text())==protocol:
            print('Already complete with matching protocol',flush=True); return
        raise RuntimeError('Refusing to overwrite incomplete or different run: '+str(out))
    out.mkdir(parents=True,exist_ok=True); write_json(out/'run_config.json',protocol)
    funcs=load_functions(); rows={'train':read_pairs(DATA/f'train_official{args.train_percent}.txt',funcs), 'valid':read_pairs(DATA/'valid_official10.txt',funcs)}
    if args.smoke:
        # Include both labels, but never read or evaluate the held-out test.
        rows={s: [r for r in x if r[2]==0][:8]+[r for r in x if r[2]==1][:8] for s,x in rows.items()}
    tokenizer=AutoTokenizer.from_pretrained(str(modelpath),local_files_only=True)
    if tokenizer.pad_token_id is None: tokenizer.pad_token=tokenizer.eos_token
    tokenizer.padding_side='right'
    tokens={}
    keys=sorted(funcs)
    for start in range(0,len(keys),256):
        subset=keys[start:start+256]; enc=tokenizer([' '.join(funcs[k].split()) for k in subset],truncation=True,max_length=400)
        tokens.update({k:ids for k,ids in zip(subset,enc['input_ids'])})
    print('Tokenized functions',len(tokens),'train pairs',len(rows['train']),'validation pairs',len(rows['valid']),flush=True)
    def collate(batch):
        ids=[ids for a,b,y in batch for ids in (a,b)]
        enc=tokenizer.pad({'input_ids':ids},padding=True,pad_to_multiple_of=8,return_tensors='pt')
        return enc['input_ids'],enc['attention_mask'],torch.tensor([y for a,b,y in batch],dtype=torch.long)
    model=PairModel(str(modelpath),attention).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=5e-5,weight_decay=0.0)
    loader=DataLoader(Pairs(rows['train'],tokens),batch_size=4,shuffle=True,collate_fn=collate,num_workers=0)
    epochs=1 if args.smoke else 2
    accum=4
    steps=math.ceil(len(loader)/accum)*epochs
    scheduler=get_linear_schedule_with_warmup(optimizer,max(1,round(steps*.5)),steps)
    def autocast(): return torch.autocast(device_type='cuda',dtype=torch.bfloat16)

    @torch.no_grad()
    def evaluate(pairs):
        model.eval()
        needed=sorted({x for a,b,y in pairs for x in (a,b)})
        embs={}
        for start in range(0,len(needed),16):
            ks=needed[start:start+16]
            enc=tokenizer.pad({'input_ids':[tokens[k] for k in ks]},padding=True,pad_to_multiple_of=8,return_tensors='pt')
            with autocast(): h=model.encode(enc['input_ids'].cuda(),enc['attention_mask'].cuda())
            if not torch.isfinite(h).all(): raise FloatingPointError('Nonfinite embeddings')
            embs.update({k:v.float().cpu() for k,v in zip(ks,h)})
        probs=[]
        for start in range(0,len(pairs),1024):
            batch=pairs[start:start+1024]
            features=torch.stack([torch.cat([embs[a],embs[b]]) for a,b,y in batch]).cuda()
            with autocast(): logits=model.head(features)
            if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite logits')
            probs.append(logits.float().softmax(-1)[:,1].cpu().numpy())
        return np.array([y for a,b,y in pairs]), np.concatenate(probs)

    started=time.perf_counter(); torch.cuda.reset_peak_memory_stats(); history=[]; best=-1; globalstep=0
    for epoch in range(epochs):
        model.train(); optimizer.zero_grad(set_to_none=True); loss_sum=0; epoch_start=time.perf_counter()
        for i,(ids,mask,y) in enumerate(loader):
            # Last partial accumulation uses its actual number of microbatches.
            group_size=min(accum,len(loader)-(i//accum)*accum)
            with autocast(): logits=model(ids.cuda(),mask.cuda()); loss=nn.functional.cross_entropy(logits.float(),y.cuda())
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            (loss/group_size).backward(); loss_sum+=loss.item()
            if (i+1)%accum==0 or i+1==len(loader):
                norm=nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True); globalstep+=1
                if globalstep%100==0 or args.smoke:
                    print(json.dumps({'epoch':epoch+1,'microbatch':i+1,'optimizer_step':globalstep,'loss':loss_sum/(i+1),'grad_norm':float(norm),'elapsed_s':round(time.perf_counter()-started,1)}),flush=True)
                if args.smoke and globalstep>=2: break
        y,p=evaluate(rows['valid']); metrics=binary_metrics(y,p,.5); grid=[binary_metrics(y,p,t/100) for t in range(1,100)]; select=max(grid,key=lambda x:x['f1'])
        history.append({'epoch':epoch+1,'loss':loss_sum/(i+1),'seconds':time.perf_counter()-epoch_start,'valid':metrics})
        write_json(out/'history.json',history); print('VALIDATION',json.dumps(history[-1]),flush=True)
        if select['f1']>best:
            best=select['f1']; torch.save(model.state_dict(),out/'best_weights.pt'); np.savez_compressed(out/'best_valid_predictions.npz',labels=y,probabilities=p)
    if args.smoke:
        write_json(out/'smoke_result.json',{'smoke_only':True,'test_evaluated':False,'optimizer_steps':globalstep,'validation':metrics})
        print('SMOKE PASSED; NO TEST EVALUATION',flush=True); return
    model.load_state_dict(torch.load(out/'best_weights.pt',map_location='cpu',weights_only=True))
    saved=np.load(out/'best_valid_predictions.npz'); y,p=saved['labels'],saved['probabilities']
    threshold=max((t/100 for t in range(1,100)),key=lambda t:binary_metrics(y,p,t)['f1'])
    # Threshold and checkpoint are fixed before loading/scoring the full test pairs.
    write_json(out/'selection.json',{'checkpoint_selection':'maximum validation F1 over thresholds 0.01 to 0.99','threshold_selection':'maximum validation binary F1 on grid 0.01-0.99; official test uses 0.5','threshold':threshold})
    test=read_pairs(DATA/'test.txt',funcs); eval_start=time.perf_counter(); labels,prob=evaluate(test)
    result={'protocol':protocol,'validation':binary_metrics(y,p,threshold),'test':binary_metrics(labels,prob,threshold),
            'test_threshold_0_5':binary_metrics(labels,prob,.5),'history':history,'total_seconds':time.perf_counter()-started,
            'test_seconds':time.perf_counter()-eval_start,'peak_reserved_gpu_gib':torch.cuda.max_memory_reserved()/1024**3,
            'parameters':sum(p.numel() for p in model.parameters()),'gpu':torch.cuda.get_device_name(0),
            'versions':{'torch':torch.__version__,'transformers':__import__('transformers').__version__}}
    np.savez_compressed(out/'test_predictions.npz',labels=labels,probabilities=prob)
    with (out/'predictions.txt').open('w',encoding='utf8') as f:
        for (a,b,_),p in zip(test,prob): f.write(f'{a}\t{b}\t{int(p>=threshold)}\n')
    # Run the pinned official evaluator before marking the run complete.
    import subprocess,sys
    official=subprocess.run([sys.executable,str(ROOT/'code/official_evaluator.py'),'-a',str(DATA/'test.txt'),'-p',str(out/'predictions.txt')],capture_output=True,text=True)
    (out/'official_evaluation.txt').write_text(official.stdout+official.stderr,encoding='utf8')
    if official.returncode: raise RuntimeError('Official evaluator failed: '+official.stderr)
    write_json(out/'metrics.json',result); print('COMPLETE',json.dumps(result['test']),flush=True)


if __name__=='__main__': main()
