"""Paired long-input inference timings on one local GPU."""
from extra_run import *
from transformers import AutoTokenizer
import itertools,platform

@torch.inference_mode()
def benchmark(tag,m):
    bc=tag=='bcb_test'
    mx=native(tag)
    model,t=bcb_model(42) if bc else (netload(m,42),None)
    tok=AutoTokenizer.from_pretrained(I/'models'/names[m],local_files_only=True)
    st=stats(m,bc)
    xs,d=load(tag,m)
    codes=data(tag)[1]
    rng=np.random.default_rng(20261215)
    with np.load(choices(tag,m,mx)) as z:
        ix=z['idx']
        if bc:
            pool=np.flatnonzero(np.isin(d['a'],ix)&np.isin(d['b'],ix))
            selected=rng.choice(pool,48,replace=False)
            ii=np.stack([d['a'][selected],d['b'][selected]],axis=1).ravel()
        else:
            selected=rng.choice(ix,96,replace=False)
            ii=selected
        policies=('prefix','tail','anchor')
        expected={p:z[p][np.searchsorted(ix,ii)] for p in policies}
    save(O/f'cost_sample_{tag}_{m}.npz',rows=selected,functions_or_submissions=ii)
    N=16 if m=='cb' else 8
    def step(p,indices,check=False):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        enc_ms=0
        sel_ms=0
        yy=[]
        for i in range(0,len(indices),N):
            cur=indices[i:i+N]
            texts=[codes[k] for k in cur]
            q=time.perf_counter()
            enc=tok(texts,truncation=p=='prefix',max_length=mx if p=='prefix' else None,
                    return_offsets_mapping=p=='anchor',return_attention_mask=False,verbose=False)
            u=time.perf_counter()
            enc_ms+=1000*(u-q)
            arr=[]
            for j,v in enumerate(enc.input_ids):
                x=np.array(v,dtype=np.int32)
                if p=='anchor':
                    result,_=select(x,texts[j],enc.offset_mapping[j],m,bc,st,[mx])
                    arr.append(result[mx,p])
                else:arr.append(window(x,m,mx,p))
            sel_ms+=1000*(time.perf_counter()-u)
            if check:assert np.array_equal(arr,expected[p][i:i+len(cur)])
            ids,mask=batch_tensors(arr,m)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if bc:
                    logits=model(ids,mask).float()
                    pred=logits.softmax(-1)[:,1]>=t
                else:
                    logits=model(input_ids=ids,attention_mask=mask).logits
                    pred=logits.argmax(1)+1
            yy.append(pred.cpu().numpy())
        torch.cuda.synchronize()
        ms=1000*(time.perf_counter()-start)
        guess=np.concatenate(yy)
        assert np.isfinite(logits.float().cpu().numpy()).all()
        return dict(dataset=tag,model=m,policy=p,seed=42,budget=mx,inputs=len(indices),decisions=len(guess),
                    batch_inputs=N,tokenize_ms=enc_ms,select_ms=sel_ms,wall_ms=ms,
                    ms_per_decision=ms/len(guess),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20),guess
    refs={}
    for p in policies:
        _,refs[p]=step(p,ii,True)
        original=read_pred(tag,m,42,mx,p,d['y'])[selected]
        msg('cost replay',tag,m,p,'different predictions',sum(refs[p]!=original),'of',len(original))
        assert np.array_equal(refs[p],original)
    result=[]
    for j,order in enumerate(itertools.permutations(policies)):
        for k,p in enumerate(order):
            row,guess=step(p,ii)
            assert np.array_equal(guess,refs[p])
            result.append(dict(round=j+1,position=k+1,**row))
        msg('cost',tag,m,'round',j+1)
    return result

if __name__=='__main__':
    assert all(output(tag,m,s,b,p).exists() for tag,m,seeds in groups for s in seeds
               for b,pol in tasks(tag) for p in pol), 'Finish inference first'
    (O/'device.json').write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,
        cuda=torch.version.cuda,os=platform.platform(),python=platform.python_version(),cpu=platform.processor(),
        rayon_threads=os.environ['RAYON_NUM_THREADS'],torch_threads=torch.get_num_threads()),indent=2))
    table=[]
    for tag,m,seeds in groups[::-1]:
        part=O/f'cost_{tag}_{m}.csv'
        if not part.exists():
            write(part,benchmark(tag,m))
            clear()
        with part.open(encoding='utf-8-sig') as f:table.extend(csv.DictReader(f))
    assert len(table)==54
    write(O/'cost.csv',table)
    msg('TIMING COMPLETE')
