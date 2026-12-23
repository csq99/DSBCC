"""Select and score the pre-specified unused-author sample. Offline inference only."""
from pathlib import Path
import csv, json, tarfile, hashlib, collections, sys, gc
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
O=Path(__file__).resolve().parent
R=O.parent
L=R/'local_generalization'
I=R/'local_inputs_extracted'
F=O/'fresh'
F.mkdir(exist_ok=True)
B=O/'pool'
prior=I/'DSBCC/codenet_official_data'
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def select():
    assert (B/'archive.sha256').is_file()
    old=pd.concat([pd.read_csv(f,keep_default_na=False) for f in prior.glob('*_set.csv')])
    ids=set(old.id)
    users=set(old.user_id)
    hashes=set(old.code.map(lambda s:h(s.strip())))
    assert len(ids)==120000 and len(users)==19974
    mapping=json.loads((prior/'dataset_info.json').read_text())['label_map']
    candidates={}
    for pid in mapping:
        with (B/'metadata'/f'{pid}.csv').open(encoding='utf-8-sig',newline='') as fp:
            for row in csv.DictReader(fp):
                uid=row['user_id'].strip()
                sid=row['submission_id']
                if row['status']=='Accepted' and uid and uid not in users and sid not in ids:
                    candidates[sid]=(pid,uid)
    print('eligible in metadata',len(candidates))
    rows=[]; byhash=collections.defaultdict(set); prior_count=0
    with tarfile.open(B/'derived/benchmarks/Project_CodeNet_C++1000.tar.gz','r|gz') as archive:
        for item in archive:
            archive.members.clear()
            if not item.name.endswith('.cpp'):continue
            pid,sid=item.name.split('/')[-2:]
            sid=sid[:-4]
            if sid in ids:prior_count+=1
            if sid not in candidates:continue
            p,u=candidates[sid]
            assert pid==p
            code=archive.extractfile(item).read().decode('utf8','replace').strip()
            d=h(code)
            if not code or d in hashes:continue
            byhash[d].add(pid)
            rows.append((h('20261214:'+sid),sid,pid,u,mapping[pid],d,code))
    assert prior_count==120000
    used=set();counts=collections.Counter();chosen=[];unique=set()
    for _,sid,pid,u,label,d,s in sorted(rows):
        if len(byhash[d])>1 or d in unique or (pid,u) in used or counts[pid]>=10:continue
        unique.add(d);used.add((pid,u));counts[pid]+=1
        chosen.append((sid,pid,u,label,d,s))
    df=pd.DataFrame(chosen,columns=['id','problem_id','user_id','label','sha','code']).sort_values(['label','id']).reset_index(drop=True)
    assert not set(df.user_id)&users and not set(df.sha)&hashes and not set(df.id)&ids
    df.drop(columns='code').to_csv(F/'manifest.csv',index=False)
    df.to_csv(F/'inputs.csv',index=False)
    info=dict(n=len(df),authors=df.user_id.nunique(),problems=len(counts),histogram=dict(collections.Counter(counts.get(p,0) for p in mapping)),old_authors=len(users),manifest_sha256=hashlib.sha256((F/'manifest.csv').read_bytes()).hexdigest(),protocol_sha256=hashlib.sha256((O/'holdout_protocol.md').read_bytes()).hexdigest())
    print(info)
    (F/'cohort.json').write_text(json.dumps(info,indent=2))
    return df
def infer(df,check=False):
    import torch
    from transformers import AutoModelForSequenceClassification,AutoTokenizer
    from peft import PeftModel
    torch.set_num_threads(4)
    ref=pd.read_csv(L/'codenet_author_disjoint/data/test_set.csv')
    scores=[]; contrasts=[]
    for model,directory in [('CodeBERT','codebert_full'),('DeepSeek LoRA','deepseek_lora')]:
        diff=[]
        for seed in [42,123,2025]:
            run=L/'runs_author_disjoint'/f'author_disjoint_{directory}_seed{seed}'
            saved=run/'best_model'
            tok=AutoTokenizer.from_pretrained(saved,local_files_only=True)
            tok.padding_side='right'
            base=saved if model=='CodeBERT' else I/'models/DeepSeek-R1-Distill-Qwen-1.5B'
            net=AutoModelForSequenceClassification.from_pretrained(base,local_files_only=True,num_labels=1000,dtype=torch.float32,attn_implementation='sdpa')
            net.config.pad_token_id=tok.pad_token_id
            net.config.use_cache=False
            if model!='CodeBERT':net=PeftModel.from_pretrained(net,saved,local_files_only=True)
            net.cuda().eval()
            bs=16 if model=='CodeBERT' else 8
            @torch.inference_mode()
            def pred(ss):
                out=[]
                for i in range(0,len(ss),bs):
                    enc=tok(ss[i:i+bs],truncation=True,max_length=512,padding=True,pad_to_multiple_of=8,return_tensors='pt').to('cuda')
                    with torch.autocast('cuda',dtype=torch.bfloat16):y=net(**enc).logits
                    assert torch.isfinite(y).all()
                    out.extend((y.argmax(-1)+1).tolist())
                return np.array(out)
            prev=pd.read_csv(run/'test_predictions.csv')
            chk=pred(ref.code.str.strip()[:64].tolist())
            print(model,seed,'replay',(chk==prev.pred_label_1based[:64]).sum())
            assert np.array_equal(chk,prev.pred_label_1based[:64])
            if not check:
                y=pred(df.code.tolist())
                df[['id','label','sha']].assign(pred=y).to_csv(F/f'{directory}_{seed}.csv',index=False)
                if seed==42:
                    full=tok(df.code.tolist(),truncation=False,verbose=False).input_ids
                    idx=[i for i,x in enumerate(full) if len(x)>512]
                    assert all(full[i][0]==tok.bos_token_id for i in idx)
                for tag,cut in [('ends',256),('tail',1)]:
                    z=y.copy()
                    with torch.inference_mode():
                        for j in range(0,len(idx),bs):
                            ii=idx[j:j+bs]
                            x=torch.tensor([full[i][:cut]+full[i][cut-512:] for i in ii],device='cuda')
                            with torch.autocast('cuda',dtype=torch.bfloat16):
                                logits=net(input_ids=x,attention_mask=torch.ones_like(x)).logits
                            assert torch.isfinite(logits).all()
                            z[ii]=logits.argmax(1).cpu().numpy()+1
                    df[['id','label','sha']].assign(pred=z,length=list(map(len,full))).to_csv(F/f'{tag}_{directory}_{seed}.csv',index=False)
                now=(df.label==y).groupby(df.label).mean()
                before=(ref.label==prev.pred_label_1based).groupby(ref.label).mean().loc[now.index]
                diff.append((now-before).values)
                scores.append(dict(model=model,seed=seed,accuracy=(df.label==y).mean(),macro_f1=f1_score(df.label,y,labels=now.index,average='macro',zero_division=0),old_balanced=before.mean(),new_balanced=now.mean(),gap=diff[-1].mean()))
                print(scores[-1])
            del net
            gc.collect();torch.cuda.empty_cache()
        if not check:
            vec=np.mean(diff,axis=0)
            rng=np.random.default_rng(20261214)
            lo,hi=np.quantile(vec[rng.integers(len(vec),size=(5000,len(vec)))].mean(1),[.025,.975])
            contrasts.append(dict(model=model,gap=vec.mean(),lo=lo,hi=hi))
    if not check:
        pd.DataFrame(scores).to_csv(F/'scores.csv',index=False)
        pd.DataFrame(contrasts).to_csv(F/'contrasts.csv',index=False)
if __name__=='__main__':
    if '--check' in sys.argv:infer(None,True)
    else:infer(select())

