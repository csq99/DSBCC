"""Test compositional change in F1 and dependence of pairs on endpoints."""
from pathlib import Path
import numpy as np,pandas as pd,json,sys
from transformers import AutoTokenizer
from sklearn.metrics import f1_score
O=Path(__file__).resolve().parent
root=O.parent/'local_training'
sys.path.insert(0,str(root/'bcb/code'))
from prepare_bcb import DATA,load_functions
def pairs(name):return pd.read_csv(DATA/name,sep='\t',names=['a','b','y'],dtype={'a':str,'b':str})
tr,va,te=map(pairs,['train_official100.txt','valid_official10.txt','test.txt'])
def ids(d):return set(d.a)|set(d.b)
func=load_functions()
ks=sorted(ids(te))
ix={k:i for i,k in enumerate(ks)}
a,b=[te[c].map(ix).values for c in ('a','b')]
y=te.y.values.astype(bool)
norm={k:' '.join(f.split()) for k,f in func.items()}
tok=AutoTokenizer.from_pretrained(O.parent/'local_inputs_extracted/models/codebert-base',local_files_only=True)
toks=dict(zip(func,map(tuple,tok(list(norm.values()),truncation=True,max_length=400)['input_ids'])))
def keep(mapping,source):
    train={mapping[k] for k in source}
    return np.array([mapping[k] not in train for k in ks])
filters={'all':np.ones(len(ks),bool),'verbatim':keep(func,ids(tr)),'whitespace':keep(norm,ids(tr)),'tokens':keep(toks,ids(tr)),'tokens_dev':keep(toks,ids(tr)|ids(va))}
assert np.all(filters['tokens']<=filters['whitespace'])
shared=~filters['tokens']
rows=[];preds=[]
for seed in [42,123456,2025]:
    d=root/'runs'/f'stable_codebert_train100_seed{seed}'
    prob=np.load(d/'test_predictions.npz')['probabilities']
    t=json.loads((d/'selection.json').read_text())['threshold']
    p=prob>=t
    preds.append(p)
    for name,v in filters.items():
        mask=v[a]&v[b]
        tp=(p&y&mask).sum();fp=(p&~y&mask).sum();fn=(~p&y&mask).sum()
        tpr=tp/(tp+fn);fpr=fp/((~y)&mask).sum();pi=y.mean()
        rows.append(dict(seed=seed,filter=name,endpoints=v.sum(),pairs=mask.sum(),positive=y[mask].mean(),TP=tp,FP=fp,FN=fn,precision=tp/(tp+fp),recall=tpr,fpr=fpr,f1=f1_score(y[mask],p[mask]),F1_at_full_prevalence=2*pi*tpr/(pi*(1+tpr)+(1-pi)*fpr)))
df=pd.DataFrame(rows)
df.to_csv(O/'clone_filters.csv',index=False)
print(df.groupby('filter').mean().T.round(6).to_string())
# Quadratic forms for within-sample induced pairs, sharing the same node weights across seeds.
rng=np.random.default_rng(20261214)
n=len(ks);m=2000
w=rng.multinomial(n,np.full(n,1/n),size=m).astype(float)
u=np.ones((m,n));u[np.arange(m)[:,None],np.argpartition(rng.random((m,n)),shared.sum(),axis=1)[:,:shared.sum()]]=0
weights=np.vstack([w,w*filters['tokens'],u])
def count(val):
    A=np.zeros((n,n))
    A[a,b]=val
    return np.sum((weights@A)*weights,1)
Y=count(y)
res=np.mean([2*count(y&p)/(Y+count(p)) for p in preds],axis=0)
base,trim,random=np.split(res,3)
delta=trim-base
report=dict(replicates=m,percentile_interval=np.quantile(delta,[.025,.975]).tolist(),random_deletion_interval=np.quantile(random,[.025,.975]).tolist(),random_deletion_mean=random.mean(),unique_full_inputs=len({toks[k] for k in ks}),unique_filtered_inputs=len({toks[k] for k in ks if toks[k] not in {toks[i] for i in ids(tr)}}))
print(report)
(O/'endpoint_bootstrap.json').write_text(json.dumps(report,indent=2))

