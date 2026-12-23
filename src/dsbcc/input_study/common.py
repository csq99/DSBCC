import os,sys,json,hashlib,time,csv
from pathlib import Path
import numpy as np
os.environ['HF_HUB_OFFLINE']='1'
os.environ['RAYON_NUM_THREADS']='6'
H=Path(__file__).resolve().parent
R=H.parent
L=R/'local_generalization'
I=R/'local_inputs_extracted'
F=R/'paper_rewrite/fresh'
B=I/'DSBCC/BCB/data'
C=H/'cache'
C.mkdir(exist_ok=True)
sys.path.insert(0,str(R/'local_training/bcb/code'))
names={'cb':'codebert-base','ds':'DeepSeek-R1-Distill-Qwen-1.5B'}
names2={'cb':'codebert_full','ds':'deepseek_lora'}
def save(p,**d):
    t=p.with_suffix('.tmp.npz')
    np.savez(t,**d)
    os.replace(t,p)
def write(p,rows):
    t=p.with_suffix('.temp')
    with t.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    os.replace(t,p)
def digest(s):return hashlib.sha256(s.encode()).digest()
def data(tag):
    if tag.startswith('bcb'):
        from prepare_bcb import load_functions
        func=load_functions()
        import pandas as pd
        p=B/({'bcb_test':'test','bcb_val':'valid_official10','bcb_train':'train_official100'}[tag]+'.txt')
        df=pd.read_csv(p,sep='\t',names=['a','b','y'],dtype={'a':str,'b':str})
        ks=sorted(set(df.a)|set(df.b))
        ix=dict(zip(ks,range(len(ks))))
        meta=dict(a=df.a.map(ix).values,b=df.b.map(ix).values,y=df.y.values,ident=np.array(ks))
        raw=[func[k] for k in ks]
        return raw,[' '.join(s.split()) for s in raw],meta
    if tag.startswith('poj'):
        sub=tag.split('_')[1]
        path=I/'DSBCC/data'/sub/'test_set.csv'
        with path.open(encoding='utf-8-sig',newline='') as f:rs=list(csv.reader(f))
        raw=[r[1] for r in rs]
        meta=dict(y=np.array([int(r[2]) for r in rs]),ident=np.array([r[0] for r in rs]))
        assert len(raw)==9966 and len(set(meta['y']))==104
        return raw,[s.strip() for s in raw],meta
    path=F/'inputs.csv' if tag=='fresh' else L/'codenet_author_disjoint/data'/(tag+'_set.csv')
    with path.open(encoding='utf-8-sig',newline='') as f:rs=list(csv.DictReader(f))
    raw=[r['code'] for r in rs]
    meta=dict(y=np.array([int(r['label']) for r in rs]),ident=np.array([r['id'] for r in rs]),user=np.array([r['user_id'] for r in rs]))
    return raw,[s.strip() for s in raw],meta
def load(tag,m):
    with np.load(C/f'{tag}_{m}.npz') as a:
        x=a['x'];offset=a['offset']
        return [x[i:j] for i,j in zip(offset,offset[1:])],{k:a[k] for k in a.files if k not in ('x','offset')}
def window(x,m,b,p):
    if len(x)<=b:return x
    if p=='prefix':
        return x[:b] if m=='ds' else np.r_[x[:b-1],x[-1:]]
    k=1 if p=='tail' else b//2
    assert p in ('tail','ends')
    return np.concatenate((x[:k],x[k-b:]))
def prepare(tag,m,tok):
    p=C/f'{tag}_{m}.npz'
    if p.exists():return
    raw,codes,d=data(tag)
    d.update(raw=np.array([digest(s) for s in raw],dtype='V32'),text=np.array([digest(s) for s in codes],dtype='V32'))
    chunks=[];lens=[]
    for i in range(0,len(codes),256):
        a=tok(codes[i:i+256],truncation=False,verbose=False,return_attention_mask=False).input_ids
        if not i or (i%4096)==0:
            refs=tok(codes[i:i+256],truncation=True,max_length=512,return_attention_mask=False).input_ids
            assert all(np.array_equal(window(np.asarray(xx),m,512,'prefix'),zz) for xx,zz in zip(a,refs))
        chunks.append(np.fromiter((k for s in a for k in s),dtype=np.int32))
        lens.extend(map(len,a))
    save(p,x=np.concatenate(chunks),offset=np.cumsum([0]+lens),**d)
    print(tag,m,len(codes),len(d['y']),sum(n>512 for n in lens),flush=True)
if __name__=='__main__':
    from transformers import AutoTokenizer
    ts={m:AutoTokenizer.from_pretrained(I/'models'/base,local_files_only=True) for m,base in names.items()}
    for tag in ['val','fresh','bcb_train','bcb_val','bcb_test','test','poj_raw','poj_clean','train']:
        for m,tok in ts.items():
            prepare(tag,m,tok)
