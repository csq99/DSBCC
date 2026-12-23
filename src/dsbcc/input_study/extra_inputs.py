"""Frozen interventions, independent of predictions and evaluation labels."""
from strategies import syntax, rep, stats
from common import *

O = H / 'followup'
O.mkdir(exist_ok=True)
groups = [('fresh','ds',(42,123,2025)), ('fresh','cb',(42,123,2025)),
          ('bcb_test','cb',(42,123456,2025))]
basic = ['prefix','ends','tail','anchor']
ablations = ['no_syntax','no_idf','no_repeat','syntax_only']
def native(tag):
    return 400 if tag=='bcb_test' else 512

def choices(tag,m,b):
    return O/f'choices_{tag}_{m}_{b}.npz'

def output(tag,m,s,b,p):
    if b==native(tag) and p in basic:
        return H/'pred'/f'{tag}_{m}_{s}_{p}.npz'
    return O/f'{tag}_{m}_{s}_{b}_{p}.npz'

def select(x,code,off,m,bc,st,budgets,ablate=False):
    z=x[1:-1] if m=='cb' else x[1:]
    idf,freq=st
    _,main,bad=syntax(code,off[1:1+len(z)],bc)
    a=main*3.
    w=np.minimum(idf[z],6)/6.
    r=rep(z,freq)/8.
    scores={'anchor':a+w-r}
    if ablate:scores.update(no_syntax=w-r,no_idf=a-r,no_repeat=a+w,syntax_only=a)
    results={}
    for p,score in scores.items():
        sums=np.r_[0,np.cumsum(score)]
        for b in budgets:
            if p!='anchor' and b!=(400 if bc else 512):continue
            size=b-len(x)+len(z)
            u=sums[size:]-sums[:-size]
            i=int(u.argmax()) if bc else len(u)-1-int(u[::-1].argmax())
            results[b,p]=np.concatenate((x[:1],z[i:i+size],x[-1:] if m=='cb' else x[:0]))
            assert len(results[b,p])==b
    return results,bad

def prepare_extra(tag,m):
    from transformers import AutoTokenizer
    mx=native(tag)
    bs=(128,256,mx)
    if all(choices(tag,m,b).exists() for b in bs):return
    xs,d=load(tag,m)
    _,codes,meta=data(tag)
    assert all(np.array_equal(d[k],meta[k]) for k in meta)
    assert all(bytes(v)==digest(code) for v,code in zip(d['text'],codes))
    tok=AutoTokenizer.from_pretrained(I/'models'/names[m],local_files_only=True)
    st=stats(m,tag=='bcb_test')
    idx={b:np.flatnonzero(np.array(list(map(len,xs)))>b) for b in bs}
    pieces={b:{p:[] for p in basic+(ablations if b==mx else [])} for b in bs}
    bad=[]
    for j in range(0,len(idx[128]),128):
        ii=idx[128][j:j+128]
        enc=tok([codes[i] for i in ii],return_offsets_mapping=True,truncation=False,verbose=False)
        for i,v,off in zip(ii,enc.input_ids,enc.offset_mapping):
            x=xs[i]
            assert np.array_equal(x,v)
            budgets=[b for b in bs if len(x)>b]
            out,warn=select(x,codes[i],off,m,tag=='bcb_test',st,budgets,mx in budgets)
            bad.append(warn)
            for b in budgets:
                for p,items in pieces[b].items():
                    items.append(out[b,p] if (b,p) in out else window(x,m,b,p))
    with np.load(C/f'choices_{tag}_{m}.npz') as old:
        assert np.array_equal(old['idx'],idx[mx])
        for p in basic:assert np.array_equal(old[p],pieces[mx][p]),p
    for b in bs:
        save(choices(tag,m,b),idx=idx[b],warnings=np.array(bad)[np.searchsorted(idx[128],idx[b])],
             **{p:np.stack(v) for p,v in pieces[b].items()})
        print(time.strftime('%H:%M:%S'),tag,m,b,len(idx[b]),'native replay passed',flush=True)

if __name__=='__main__':
    for tag,m,_ in groups:prepare_extra(tag,m)
