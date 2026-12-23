from common import *
from audit import measure,keys
from sklearn.metrics import f1_score
from collections import defaultdict
import itertools,pandas as pd
policies=['prefix','ends','tail','uniform','template','tfidf','slim','anchor']
P=H/'pred'
def groups():
    for tag,m,seeds in [('bcb_val','cb',[42]),('bcb_test','cb',[42,123456,2025]),('val','cb',[42]),('fresh','cb',[42,123,2025]),('val','ds',[42]),('fresh','ds',[42,123,2025])]:
        yield tag,m,seeds
def fname(tag,m,s,p):return P/f'{tag}_{m}_{s}_{p}.npz'
def vec(tag,m,s,p,d):
    with np.load(fname(tag,m,s,p)) as x:
        assert np.array_equal(x['y'],d['y'])
        return x['pred']
def report():
    rows=[];means=[]
    for tag,m,seeds in groups():
        xs,d=load(tag,m); y=d['y']
        bcb='a' in d
        z=np.load(C/f'choices_{tag}_{m}.npz')
        long=np.zeros(len(xs),bool);long[z['idx']]=True
        if bcb:
            long=long[d['a']]|long[d['b']]
            train=load('bcb_train',m)[1]
            matched=np.isin(d['raw'],train['raw'])
            clean=~(matched[d['a']]|matched[d['b']])
            if tag=='bcb_test':assert sum(clean)==308505
        labels,counts=np.unique(y,return_counts=True)
        weight=1/np.bincount(y)[y]/len(labels)
        pre=np.array([vec(tag,m,s,'prefix',d) for s in seeds if fname(tag,m,s,'prefix').exists()])
        for p in policies:
            if not all(fname(tag,m,s,p).exists() for s in seeds):continue
            x=xs.copy()
            for i,row in zip(z['idx'],z[p]):x[i]=row
            stats=measure(keys(x),d)
            metrics=[]
            for j,s in enumerate(seeds):
                guess=vec(tag,m,s,p,d)
                assert np.array_equal(guess[~long],pre[j,~long])
                ok=guess==y
                if bcb:
                    f=lambda mask:f1_score(y[mask],guess[mask])
                    score=f(slice(None));sub=f(long);extra=f(clean);mf=None
                else:
                    score=weight@ok;sub=ok[long].mean();extra=None
                    mf=f1_score(y,guess,labels=labels,average='macro',zero_division=0)
                row=dict(dataset=tag,model=m,seed=s,policy=p,primary=score,accuracy=ok.mean(),macro_f1=mf,long_score=sub,
                    no_overlap_f1=extra,corrected=int(((pre[j]!=y)&ok).sum()),lost=int(((pre[j]==y)&~ok).sum()),**stats)
                rows.append(row);metrics.append(row)
            rec=metrics[0].copy();rec['seed']=len(seeds)
            for k in ['primary','accuracy','macro_f1','long_score','no_overlap_f1','corrected','lost']:
                if rec[k] is not None:rec[k]=float(np.mean([r[k] for r in metrics]))
            rec['seed_sd']=float(np.std([r['primary'] for r in metrics],ddof=1)) if len(seeds)>1 else None
            rec['seeds']=rec.pop('seed')
            rec['difference_pp']=100*(rec['primary']-np.mean([r['primary'] for r in rows if r['dataset']==tag and r['model']==m and r['policy']=='prefix']))
            means.append(rec)
    write(H/'by_seed.csv',rows);write(H/'results.csv',means)
    print(pd.DataFrame(means)[['dataset','model','policy','primary','difference_pp','minimum_errors']].round(5).to_string(index=False))
def bootstrap():
    rows=[]
    for tag,m,seeds in groups():
        ps=['anchor','prefix','ends','tail','uniform','template','tfidf','slim']
        if len(seeds)<3 or not all(fname(tag,m,s,p).exists() for s in seeds for p in ps):continue
        xs,d=load(tag,m)
        y=d['y']
        rng=np.random.default_rng(20261215)
        count=5000
        store=C/f'boot_{tag}_{m}.npz'
        if not store.exists():
            def weights(n):
                return rng.multinomial(n,np.ones(n)/n,size=count).astype(float)
            if tag=='bcb_test':
                a,b=d['a'],d['b'];n=len(xs);w=weights(n)
                def total(vals):
                    mat=np.zeros((n,n));mat[a,b]=vals
                    return ((w@mat)*w).sum(1)
                pos=total(y)
                scores=[]
                for p in ps:
                    ss=[]
                    for seed in seeds:
                        pred=vec(tag,m,seed,p,d)
                        ss.append(2*total(pred*y)/(pos+total(pred)))
                    scores.append(np.mean(ss,axis=0))
            else:
                labels,g,ct=np.unique(y,return_inverse=True,return_counts=True)
                w=weights(len(labels))
                scores=[]
                for p in ps:
                    acc=np.mean([vec(tag,m,s,p,d)==y for s in seeds],axis=0)
                    scores.append(w@(np.bincount(g.ravel(),acc)/ct)/len(ct))
            save(store,rep=np.array(scores),ps=ps)
        with np.load(store) as t:
            assert list(t['ps'])==ps
            scores=t['rep']
        vals=pd.read_csv(H/'results.csv')
        base=vals[(vals.dataset==tag)&(vals.model==m)].set_index('policy').primary
        if not set(ps).issubset(base.index):continue
        for p,q in [('anchor',v) for v in ps[1:]]+[('tail','prefix'),('uniform','prefix'),('ends','prefix')]:
            delta=(scores[ps.index(p)]-scores[ps.index(q)])*100
            lo,hi=np.quantile(delta,[.025,.975])
            al,ah=np.quantile(delta,[.025/9,1-.025/9]) if p=='anchor' and q in ps[1:4] else ('','')
            rows.append(dict(dataset=tag,model=m,compare=p+' - '+q,delta_pp=(base[p]-base[q])*100,low=lo,high=hi,low_adj=al,high_adj=ah))
    if rows:write(H/'paired.csv',rows)
if __name__=='__main__':
    report()
    bootstrap()
