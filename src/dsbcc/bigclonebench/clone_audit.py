"""Audit CodeXGLUE scores, endpoint overlap and symmetry with saved weights."""
import sys, json, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import f1_score
out=Path(__file__).resolve().parent
root=out.parent/'local_training'
sys.path.insert(0,str(root/'bcb/code'))
from train_bcb_stable import PairModel,AutoTokenizer,load_functions,DATA,read_pairs,select_threshold
torch.set_num_threads(4)
func=load_functions()
def pairs(name):
    return pd.read_csv(DATA/name,sep='\t',names=['a','b','y'],dtype={'a':str,'b':str})
tr,va,te=map(pairs,['train_official100.txt','valid_official10.txt','test.txt'])
def ids(d):return set(d.a)|set(d.b)
assert not (ids(tr)&ids(te) or ids(va)&ids(te) or ids(tr)&ids(va))
norm={k:' '.join(f.split()) for k,f in func.items()}
path=out.parent/'local_inputs_extracted/models/codebert-base'
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
keys=sorted(func)
tokens=dict(zip(keys,tok([norm[k] for k in keys],truncation=True,max_length=400)['input_ids']))
train_tokens={tuple(tokens[k]) for k in ids(tr)}
seen={k:tuple(tokens[k]) in train_tokens for k in ids(te)}
mask=(te.a.map(seen)|te.b.map(seen)).to_numpy()
y=te.y.to_numpy()
assert len(te)==len(ids(te))*(len(ids(te))-1)//2 and (te.a!=te.b).all()
assert len({tuple(sorted(p)) for p in zip(te.a,te.b)})==len(te)
info=dict(test_endpoints=len(ids(te)),seen_tokens=sum(seen.values()),pairs_exposed=int(mask.sum()),pairs_unexposed=int((~mask).sum()),positives=int(y.sum()),n_train=len(tr),n_val=len(va),n_test=len(te))
print(info)
(out/'bcb_overlap.json').write_text(json.dumps(info,indent=2))
@torch.inference_mode()
def evaluate(model):
    ks=sorted(ids(te))
    idx={k:i for i,k in enumerate(ks)}
    left,right=[torch.tensor(te[c].map(idx).values,device='cuda') for c in ['a','b']]
    h=[]
    for s in range(0,len(ks),16):
        x=tok.pad({'input_ids':[tokens[k] for k in ks[s:s+16]]},padding=True,pad_to_multiple_of=8,return_tensors='pt')
        with torch.autocast('cuda',dtype=torch.bfloat16):
            h.append(model.encode(x.input_ids.cuda(),x.attention_mask.cuda()).float())
    z=torch.cat(h)
    def pred(a,b):
        logits=[]
        for i in range(0,len(te),1024):
            f=torch.cat([z[a[i:i+1024]],z[b[i:i+1024]]],1)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                logits.append(model.head(f).float())
        return torch.cat(logits).softmax(-1)[:,1].cpu().numpy()
    return pred(left,right),pred(right,left)
rows=[]
variants=[]
original=tokens
rawids=dict(zip(keys,tok([norm[k] for k in keys],truncation=False,verbose=False).input_ids))
long=te.a.map(lambda k:len(rawids[k])>400).to_numpy()|te.b.map(lambda k:len(rawids[k])>400).to_numpy()
for seed in [42,123456,2025]:
    r=root/'runs'/f'stable_codebert_train100_seed{seed}'
    m=json.loads((r/'metrics.json').read_text(encoding='utf8'))
    for name,digest in m['protocol']['data_sha256'].items():assert hashlib.sha256((DATA/name).read_bytes()).hexdigest()==digest
    valid=np.load(r/'best_valid_predictions.npz')
    assert np.array_equal(valid['labels'],va.y)
    t,score=select_threshold(valid['labels'],valid['probabilities'])
    assert m['selection']['validation_threshold']==t and np.isclose(m['validation']['f1'],score)
    assert m['selection']['selected_epoch']==1+np.argmax([e['valid_selected_threshold']['f1'] for e in m['history']])
    model=PairModel(str(path),'sdpa')
    model.load_state_dict(torch.load(r/'best_weights.pt',weights_only=True,map_location='cpu'))
    tokens=original
    forward,reverse=evaluate(model.cuda().eval())
    for tag,cut in [('prefix',None),('ends',200),('tail',1)]:
        if cut:
            tokens={k:(s[:cut]+s[cut-400:] if len(s)>400 else s) for k,s in rawids.items()}
            f,_=evaluate(model)
        else:f=forward
        z=f>=t
        assert np.array_equal(z[~long],forward[~long]>=t)
        variants.append(dict(seed=seed,policy=tag,long_n=long.sum(),long_endpoints=sum(len(rawids[k])>400 for k in ids(te)),overall=f1_score(y,z),long_f1=f1_score(y[long],z[long]),no_match=f1_score(y[~mask],z[~mask]),changed=sum(z!=(forward>=t))))
    saved=np.load(r/'test_predictions.npz')
    print(seed,t,np.max(abs(saved['probabilities']-forward)))
    assert np.array_equal(y,saved['labels']) and np.allclose(forward,saved['probabilities'],atol=1e-6)
    np.savez_compressed(out/f'swap_{seed}.npz',reverse=reverse)
    for policy,thr,key,filename in [('selected',t,'test','predictions.txt'),('fixed',.5,'test_threshold_0_5','predictions_threshold_0_5.txt')]:
        p=forward>=thr
        q=reverse>=thr
        orig=pd.read_csv(r/filename,sep='\t',names=['a','b','p'],dtype={'a':str,'b':str})
        assert orig.a.equals(te.a) and orig.b.equals(te.b) and np.array_equal(orig.p,p)
        assert np.isclose(m[key]['f1'],f1_score(y,p))
        row=dict(seed=seed,policy=policy,threshold=thr,epoch=m['selection']['selected_epoch'],f1=f1_score(y,p),reverse=f1_score(y,q),flip=int((p!=q).sum()),flip_positive=int(((p!=q)&(y==1)).sum()),fp=int(((y==0)&p).sum()),fn=int(((y==1)&~p).sum()),no_train_match=f1_score(y[~mask],p[~mask]),flip_no_train_match=(p[~mask]!=q[~mask]).mean(),minutes=m['train_and_validation_seconds']/60,allocated=m['peak_allocated_gpu_gib'],reserved=m['peak_reserved_gpu_gib'])
        print(row)
        rows.append(row)
    del model
pd.DataFrame(rows).to_csv(out/'clone_checks.csv',index=False)
pd.DataFrame(variants).to_csv(out/'clone_windows.csv',index=False)

