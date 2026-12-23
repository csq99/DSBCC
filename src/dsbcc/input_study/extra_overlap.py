"""Exact input agreement and within-problem crossover controls. CPU only."""
from extra_inputs import *
from collections import defaultdict
def audit():
    rows=[]
    for tag,m,seeds in groups:
        for b in [128,256,native(tag)]:
            with np.load(choices(tag,m,b)) as z:
                n=len(z['idx'])
                for p in ['anchor']+(ablations if b==native(tag) else []):
                    for ref in ['prefix','tail','ends']:
                        equal=(z[p]==z[ref]).all(1)
                        for label,subset in [('all',np.ones(n,bool)),('warning',z['warnings']>0),('clean',z['warnings']==0)]:
                            if subset.any():
                                rows.append(dict(dataset=tag,model=m,budget=b,policy=p,reference=ref,
                                    group=label,n=int(subset.sum()),identical=int(equal[subset].sum()),
                                    proportion=float(equal[subset].mean())))
    write(O/'window_agreement.csv',rows)

def examples():
    # Show matching code fragments by token offsets, never publishing raw source or account IDs.
    rows=[]
    for tag,m,seeds in groups[:2]:
        xs,d=load(tag,m)
        y=d['y']
        prefix=defaultdict(list)
        for i,x in enumerate(xs):
            prefix[window(x,m,512,'prefix').tobytes()].append(i)
        pred={p:np.stack([np.load(output(tag,m,s,512,p))['pred'] for s in seeds]) for p in basic}
        for key,ix in prefix.items():
            if len(set(y[ix]))==1:continue
            n=min(len(xs[i]) for i in ix)
            stack=np.stack([xs[i][:n] for i in ix])
            first=np.flatnonzero(np.any(stack!=stack[0],axis=0))
            for p in basic:
                scores=(pred[p][:,ix]==y[ix]).sum(axis=1)
                rows.append(dict(model=m,group_hash=hashlib.sha256(key).hexdigest(),policy=p,
                         n=len(ix),distinct_labels=len(set(y[ix])),accounts=len(set(d['user'][ix])),
                         identical_initial_tokens=int(first[0]) if len(first) else n,min_length=n,
                         correct_42=int(scores[0]),correct_123=int(scores[1]),correct_2025=int(scores[2]),
                         predictions_agree_within_group=bool(np.all(pred[p][:,ix]==pred[p][:,ix[0],None]))))
    assert all(r['predictions_agree_within_group'] for r in rows if r['policy']=='prefix')
    write(O/'prefix_groups.csv',rows)

if __name__=='__main__':
    audit()
    examples()
