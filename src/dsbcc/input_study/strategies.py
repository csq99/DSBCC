from common import *
from collections import Counter
import re
sys.path.insert(0,str(H/'vendor'))
import tree_sitter as ts, tree_sitter_java,tree_sitter_cpp
cpp=ts.Parser(ts.Language(tree_sitter_cpp.language()))
java=ts.Parser(ts.Language(tree_sitter_java.language()))
new=['uniform','template','tfidf','slim','anchor']
policies=['prefix','ends','tail']+new
def eight(x):
    # unsigned rolling hash of eight adjacent subwords
    z=x.astype('uint64')
    return sum((z[i:i+len(z)-7]*np.uint64(pow(16777619,7-i,1<<64)) for i in range(8)),start=np.zeros(len(z)-7,dtype='uint64'))
def stats(m,bc):
    t='bcb_train' if bc else 'train'
    p=C/f'stats_{t}_{m}.npz'
    if not p.exists():
        xs,_=load(t,m)
        df=np.zeros(160000,dtype=int)
        # 2-pass counting: hash buckets reject unique n-grams, exact hash counts for survivors.
        buckets=np.zeros(1<<24,dtype='uint32')
        for x in xs:
            df[np.unique(x)]+=1
            if len(x)>=8:
                h=eight(x);buckets[np.unique(h&0xffffff)]+=1
        limit=5 if bc else 10
        cnt=Counter()
        for x in xs:
            if len(x)<8:continue
            h=eight(x);cnt.update(np.unique(h[buckets[h&0xffffff]>=limit]).tolist())
        freq=np.array([k for k,n in cnt.items() if n>=limit],dtype='uint64')
        save(p,idf=1+np.log((len(xs)+1)/(df+1)),freq=np.sort(freq))
    with np.load(p) as a:return a['idf'],a['freq']
def rep(x,freq):
    h=eight(x)
    ix=freq.searchsorted(h).clip(max=len(freq)-1)
    return np.convolve((freq[ix]==h).astype(int),np.ones(8,dtype=int),'full')
def syntax(code,off,bc):
    buf=code.encode()
    tree=(java if bc else cpp).parse(buf)
    f=np.zeros(len(buf)+1,dtype=np.uint8)
    anchor=np.zeros_like(f)
    stack=[tree.root_node]
    while stack:
        n=stack.pop()
        a,b=n.start_byte,n.end_byte
        if n.type in ('function_definition','method_declaration','constructor_declaration'):
            body=n.child_by_field_name('body')
            if body is not None:
                f[a:body.start_byte]|=1
                if bc:anchor[a:body.start_byte+1]=1
                elif re.search(rb'\bmain\s*\(',buf[a:body.start_byte]):anchor[a:b]=1
        if n.type.endswith('identifier'):f[a:b]|=2
        if n.type in ('if_statement','for_statement','while_statement','switch_statement','switch_expression','do_statement','enhanced_for_statement','for_range_loop'):f[a:b]|=4
        if n.type in ('method_invocation','call_expression','object_creation_expression'):f[a:b]|=8
        stack.extend(n.named_children)
    pos=np.array([max(i,j-1) for i,j in off])
    if len(buf)!=len(code):
        pos=np.cumsum([0]+[len(c.encode()) for c in code])[pos]
    bits=f[pos]; ident=bits&2>0; control=bits&4>0; invoke=bits&8>0
    sym=np.array([bool(re.fullmatch(r'[\s\W]+',code[i:j])) for i,j in off])
    rank=np.select([sym,ident&control,ident&invoke,ident,control,invoke,bits&1>0],[8,2,3,4,6,5,1],default=7)
    return rank,anchor[pos],int(tree.root_node.has_error)
def policies_for(x,code,off,m,bc,st,b):
    # All policies retain special tokens and source order.
    z=x[1:-1] if m=='cb' else x[1:]
    budget=b-(len(x)-len(z))
    out={};timing={}
    def add(name,ix):
        nonlocal start
        ix=np.sort(ix)
        assert len(ix)==budget and (np.diff(ix)>0).all() and ix[0]>=0 and ix[-1]<len(z)
        out[name]=np.concatenate((x[:1],z[ix],x[-1:] if m=='cb' else x[:0]))
        timing[name]=time.perf_counter()-start
        start=time.perf_counter()
    start=time.perf_counter()
    widths=np.full(8,budget//8);widths[:budget%8]+=1
    add('uniform',np.concatenate([np.arange(i,i+w) for i,w in zip(np.cumsum(widths)-widths+np.rint(np.linspace(0,len(z)-budget,8)).astype(int),widths)]))
    idf,freq=st
    repeat=rep(z,freq)
    add('template',np.argsort(repeat,kind='stable')[:budget])
    _,back,counts=np.unique(z,return_inverse=True,return_counts=True)
    tf=idf[z]*(1+np.log(counts[back.ravel()]))
    blocks=np.arange(len(z))//16
    values=np.bincount(blocks,tf)/np.bincount(blocks)
    add('tfidf',np.argsort(-values[blocks],kind='stable')[:budget])
    rank,main,bad=syntax(code,off[1:1+len(z)],bc)
    add('slim',np.argsort(rank,kind='stable')[:budget])
    # Structure-guided contiguous span; discount exact shared 8-grams.
    # Average lexical IDF per position capped to reduce influence of unusual identifiers.
    score=main*3.+np.minimum(idf[z],6)/6.-repeat/8.
    sums=np.r_[0,np.cumsum(score)]
    utility=sums[budget:]-sums[:-budget]
    i=int(utility.argmax()) if bc else len(utility)-1-int(utility[::-1].argmax())
    add('anchor',np.arange(i,i+budget))
    timing['anchor']+=timing['slim']+timing['template']
    return out,timing,bad,int(main.any())
def build(tag,m,tok,st):
    b=400 if tag.startswith('bcb') else 512
    xs,d=load(tag,m); codes=data(tag)[1]
    inds=np.array([i for i,x in enumerate(xs) if len(x)>b])
    arr={k:[] for k in policies}
    timings=Counter();bad=det=0
    for j in range(0,len(inds),128):
        chunk=inds[j:j+128]
        enc=tok([codes[i] for i in chunk],truncation=False,verbose=False,return_offsets_mapping=True)
        for i,v,off in zip(chunk,enc.input_ids,enc.offset_mapping):
            x=xs[i];assert np.array_equal(x,v)
            out,t,err,hit=policies_for(x,codes[i],off,m,b==400,st,b)
            for k in arr:arr[k].append(out[k] if k in out else window(x,m,b,k))
            timings.update(t);bad+=err;det+=hit
    save(C/f'choices_{tag}_{m}.npz',idx=inds,**{k:np.stack(a) for k,a in arr.items()})
    return dict(tag=tag,model=m,long=len(inds),parse_warnings=bad,anchor_found=det,**dict(timings))
if __name__=='__main__':
    from transformers import AutoTokenizer
    logs=[]
    for bc,m in [(True,'cb'),(False,'cb'),(False,'ds')]:
        tok=AutoTokenizer.from_pretrained(I/'models'/names[m],local_files_only=True)
        st=stats(m,bc)
        print(bc,m,'frequent',len(st[1]),flush=True)
        for tag in (['bcb_val','bcb_test'] if bc else ['val','fresh']):
            logs.append(build(tag,m,tok,st))
            print(logs[-1],flush=True)
            write(H/'selection_seconds.csv',logs)
