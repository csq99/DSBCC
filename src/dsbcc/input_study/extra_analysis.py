"""Check input identity and paired score changes for all supplemental interventions."""
from extra_inputs import *
from audit import keys,measure
from sklearn.metrics import f1_score
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.sparse import csr_matrix

def experiments():
    for tag,m,seeds in groups:
        for b in (128,256,native(tag)):
            for p in basic+(ablations if b==native(tag) else []):
                yield tag,m,seeds,b,p

def read(tag,m,s,b,p,d):
    with np.load(output(tag,m,s,b,p)) as r:
        assert np.array_equal(d['y'],r['y'])
        if 'a' in d:
            assert np.array_equal(r['pred'],r['prob']>=r['threshold'])
            with np.load(output(tag,m,s,400,'prefix')) as old:assert old['threshold']==r['threshold']
        else:
            assert np.all((r['pred']>=1)&(r['pred']<=1000))
        return r['pred']

def describe_inputs(xs,d,b,z,p):
    ix=z['idx']
    assert np.array_equal(ix,np.flatnonzero(np.array(list(map(len,xs)))>b))
    rows=z[p]
    assert rows.shape==(len(ix),b)
    selected=xs.copy()
    for i,row in zip(ix,rows):selected[i]=row
    h=keys(selected)
    stats=measure(h,d)
    if 'a' in d:return stats,None
    _,g=np.unique(h,return_inverse=True)
    y=d['y']
    labels,counts=np.unique(y,return_counts=True)
    weights=1./(np.bincount(y)[y]*len(labels))
    pairs,inv=np.unique(g*(1+int(y.max()))+y,return_inverse=True)
    best=np.zeros(g.max()+1)
    owner=pairs//(1+int(y.max()))
    np.maximum.at(best,owner,np.bincount(inv,weights=weights))
    stats['problem_ceiling']=min(1.,best.sum())
    conflict=np.bincount(owner)[g]>1
    assert conflict.sum()==stats['conflict_rows']
    return stats,conflict

def full():
    history=pd.read_csv(H/'by_seed.csv')
    both=np.logical_and.reduce([np.array(list(map(len,load('fresh',t)[0])))>512 for t in ('cb','ds')])
    assert np.array_equal(load('fresh','cb')[1]['ident'],load('fresh','ds')[1]['ident'])
    records=[]
    summary=[]
    for tag,m,seeds in groups:
        xs,d=load(tag,m)
        y=d['y']
        bc='a' in d
        if bc:
            assert len(y)==415416 and len(np.unique(d['a']*len(xs)+d['b']))==len(y)
            known=np.isin(d['raw'],load('bcb_train',m)[1]['raw'])
            clean=~(known[d['a']]|known[d['b']])
            assert clean.sum()==308505
        else:
            labels=np.unique(y)
            assert len(y)==8614 and len(labels)==996
            weights=1./(np.bincount(y)[y]*len(labels))
        def lift(t):return (t[d['a']]|t[d['b']]) if bc else t
        lens=np.array(list(map(len,xs)))
        fixed=lift(lens>native(tag))
        for b in [128,256,native(tag)]:
            with np.load(choices(tag,m,b)) as z:
                ix=z['idx']
                long=lift(lens>b)
                for p in basic+(ablations if b==native(tag) else []):
                    ref='anchor' if p in ablations else 'prefix'
                    all_stats,conflict=describe_inputs(xs,d,b,z,p)
                    if p=='prefix':
                        pre_conflict=conflict
                        pre_bound=all_stats.get('problem_ceiling',np.nan)
                    diff=np.zeros(len(xs),dtype=bool)
                    diff[ix]=np.any(z[ref]!=z[p],axis=1)
                    changed=lift(diff)
                    base=dict(dataset=tag,model=m,budget=b,policy=p,reference=ref,
                              long_n=int(long.sum()),fixed_long_n=int(fixed.sum()),
                              changed_units=int(diff.sum()),changed_n=int(changed.sum()),
                              parse_warnings=int(z['warnings'].sum()),**all_stats)
                    scores=[]
                    for s in seeds:
                        guess=read(tag,m,s,b,p,d)
                        before=read(tag,m,s,b,ref,d)
                        assert np.array_equal(guess[~changed],before[~changed])
                        assert np.array_equal(guess[~long],read(tag,m,s,native(tag),'prefix',d)[~long])
                        ok=guess==y
                        wins=(before!=y)&ok
                        losses=(before==y)&~ok
                        def metric(mask):
                            if not bc:return float(ok[mask].mean())
                            return 2*float(guess[mask]@y[mask])/(int(guess[mask].sum())+int(y[mask].sum()))
                        primary=metric(slice(None)) if bc else weights@ok
                        if b==native(tag) and p in basic:
                            prior=history.query('dataset==@tag and model==@m and policy==@p and seed==@s')
                            assert len(prior)==1 and abs(primary-prior.iloc[0].primary)<1e-10
                        if bc:
                            assert np.isclose(primary,f1_score(y,guess))
                        else:
                            assert primary<=all_stats['problem_ceiling']+1e-10
                            assert ok.mean()<=all_stats['acc_bound']+1e-10
                        score=dict(primary=primary,accuracy=ok.mean(),long_score=metric(long),
                                   fixed_long_score=metric(fixed),both_long_n=np.nan if bc else both.sum(),
                                   both_long_score=np.nan if bc else metric(both),
                                   corrected=wins.sum(),lost=losses.sum(),
                                   macro_f1=np.nan if bc else f1_score(y,guess,labels=labels,average='macro',zero_division=0),
                                   no_overlap_f1=metric(clean) if bc else np.nan,
                                   net_in_prefix_conflicts=np.nan if bc else wins[pre_conflict].sum()-losses[pre_conflict].sum(),
                                   net_outside_prefix_conflicts=np.nan if bc else wins[~pre_conflict].sum()-losses[~pre_conflict].sum(),
                                   gap_vs_prefix_ceiling_pp=100*(primary-pre_bound))
                        records.append(dict(**base,seed=s,**score))
                        scores.append(score)
                    summary.append(dict(**base,seeds=len(seeds),seed_sd=np.std([u['primary'] for u in scores],ddof=1),
                                        **{k:np.mean([u[k] for u in scores]) for k in scores[0]}))
                    print(tag,m,b,p,round(summary[-1]['primary'],6),flush=True)
    assert len(records)==144 and len(summary)==48
    for rows,name in [(records,'scores_by_seed'),(summary,'scores')]:
        pd.DataFrame(rows).to_csv(O/(name+'.csv'),encoding='utf-8-sig',index=False)
    return summary

def bootstrap(summary):
    # Same resampled problems or functions for all policies and seeds.
    final=[]
    across=[]
    for tag,m,seeds in groups:
        xs,d=load(tag,m)
        y=d['y']
        bc='a' in d
        if bc:
            n=len(xs)
            a,b=d['a'],d['b']
        else:
            label,g,ct=np.unique(y,return_inverse=True,return_counts=True)
            n=len(label)
        rng=np.random.default_rng(20261215)
        W=rng.multinomial(n,np.full(n,1/n),size=5000).astype(float)
        if bc:
            def total(mask):
                j=np.flatnonzero(mask)
                mat=csr_matrix((np.ones(len(j)),(a[j],b[j])),shape=(n,n))
                return ((mat@W.T).T*W).sum(axis=1)
            pos=total(y)
        reps={}
        rows=[r for r in summary if r['dataset']==tag and r['model']==m]
        point={(r['budget'],r['policy']):r['primary'] for r in rows}
        for budget,p in point:
            pred=[read(tag,m,s,budget,p,d) for s in seeds]
            if bc:
                scores=np.mean([2*total(t*y)/(total(t)+pos) for t in pred],axis=0)
            else:
                ok=np.mean([t==y for t in pred],axis=0)
                scores=W@(np.bincount(g,weights=ok)/ct)/n
            if budget==native(tag) and p in basic:
                with np.load(C/f'boot_{tag}_{m}.npz') as old:
                    assert np.allclose(scores,old['rep'][list(old['ps']).index(p)],atol=1e-11,rtol=0)
            reps[budget,p]=scores
        for budget,p in point:
            for ref in (['anchor'] if p in ablations else
                        ['prefix','tail'] if p=='anchor' else ['prefix'] if p!='prefix' else []):
                dif=100*(reps[budget,p]-reps[budget,ref])
                lo,hi=np.quantile(dif,[.025,.975])
                final.append(dict(dataset=tag,model=m,budget=budget,policy=p,reference=ref,
                                  delta_pp=100*(point[budget,p]-point[budget,ref]),lo95=lo,hi95=hi))
        for budget in (128,256):
            for p in basic:
                ref=native(tag),'prefix'
                dif=100*(reps[budget,p]-reps[ref])
                lo,hi=np.quantile(dif,[.025,.975])
                across.append(dict(dataset=tag,model=m,budget=budget,policy=p,
                                   reference_budget=ref[0],reference=ref[1],
                                   delta_pp=100*(point[budget,p]-point[ref]),lo95=lo,hi95=hi))
        print('resampled',tag,m,flush=True)
    assert len(final)==48
    write(O/'paired_exploratory.csv',final)
    write(O/'cross_budget_exploratory.csv',across)

if __name__=='__main__':
    with threadpool_limits(limits=3):
        bootstrap(full())
