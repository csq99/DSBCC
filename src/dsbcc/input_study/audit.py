from common import *
from collections import Counter
def measure(key,d):
    _,g=np.unique(key,return_inverse=True)
    g=g.ravel()
    y=d['y']
    pair='a' in d
    if pair:g=g[d['a']]*np.int64(len(key))+g[d['b']]
    uniq,inv=np.unique(g,return_inverse=True)
    size=np.bincount(inv)
    K=int(max(y))+1
    labels,counts=np.unique(inv*K+y,return_counts=True)
    best=np.zeros(len(uniq),np.int64)
    np.maximum.at(best,labels//K,counts)
    multi=(best<size)
    err=len(y)-sum(map(int,best))
    return dict(n=len(y),unique_inputs=len(uniq),multi_groups=int(multi.sum()),
                conflict_rows=int(size[multi].sum()),minimum_errors=err,acc_bound=1-err/len(y))
def keys(xs):
    return np.array([hashlib.sha256(a.tobytes()).digest() for a in xs],dtype='V32')
def audit():
    rows=[]
    for tag in ['val','test','fresh','poj_raw','poj_clean','bcb_val','bcb_test']:
        for m in names:
            x,d=load(tag,m)
            if tag=='poj_raw':
                c=load('poj_clean',m)[1]
                assert np.array_equal(c['ident'],d['ident']) and np.array_equal(c['y'],d['y'])
            lens=np.array(list(map(len,x)))
            def add(p,b,k):
                rows.append(dict(dataset=tag,model=m,policy=p,budget=b,units=len(x),long=int(sum(lens>b)) if b else 0,**measure(k,d)))
            add('source',0,d['raw']);add('normalized',0,d['text']);add('full',0,keys(x))
            for b in ([128,256,400,512,1024,2048] if 'a' in d else [128,256,512,1024,2048]):
                for p in ['prefix','ends','tail']:
                    add(p,b,keys(window(a,m,b,p) for a in x))
            print(tag,m,flush=True)
            write(H/'audit.csv',rows)
if __name__=='__main__':audit()
