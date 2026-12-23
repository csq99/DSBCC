"""Audit identities and the first point at which distinct C++ submissions become indistinguishable."""
from common import *
from audit import keys
from collections import defaultdict, Counter
def run():
    rows=[]
    for tag in ['test','fresh','val']:
        for m in ['cb','ds']:
            xx,d=load(tag,m)
            y=d['y'];u=d['user']
            tok=keys(xx)
            assert all(len(np.unique(k))==len(y) for k in (d['raw'],d['text'],tok))
            for b in [128,256,512,1024,2048]:
                g=defaultdict(list)
                for i,x in enumerate(xx):g[window(x,m,b,'prefix').tobytes()].append(i)
                multi=[v for v in g.values() if len(set(y[v]))>1]
                same=[v for v in multi if len(set(u[v]))==1]
                diff=[v for v in multi if len(set(u[v]))>1]
                minimum=lambda gg:sum(len(v)-max(Counter(y[v]).values()) for v in gg)
                rows.append(dict(tag=tag,model=m,budget=b,distinct_source=len(y),
                    conflicts=sum(map(len,multi)),single_account_groups=len(same),multiple_account_groups=len(diff),
                    single_account_rows=sum(map(len,same)),multiple_account_rows=sum(map(len,diff)),
                    single_account_minimum_errors=minimum(same),multiple_account_minimum_errors=minimum(diff)))
    write(H/'account_groups.csv',rows)
if __name__=='__main__':run()
