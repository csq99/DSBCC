import pandas as pd, numpy as np,hashlib,json,sys
from pathlib import Path
from transformers import AutoTokenizer
O=Path(__file__).resolve().parent
R=O.parent
L=R/'local_generalization'
I=R/'local_inputs_extracted'
sys.path.insert(0,str(L/'code'))
import train_codenet_fixed as tr
v=pd.read_csv(O/'runs_verified.csv')
results=[]
for name,m in [('CodeBERT','codebert-base'),('DeepSeek','DeepSeek-R1-Distill-Qwen-1.5B')]:
    tok=AutoTokenizer.from_pretrained(I/'models'/m,local_files_only=True)
    assert tok.truncation_side=='right'
    def features(codes):
        for i in range(0,len(codes),512):
            x=codes[i:i+512]
            s=tok(x,truncation=False,verbose=False).input_ids
            t=tok(x,truncation=True,max_length=512).input_ids
            for a,b in zip(s,t):
                yield len(a),hashlib.sha256(np.asarray(b,dtype='<i4').tobytes()).hexdigest()
    for task,base in [('CodeNet',I/'DSBCC/codenet_official_data'),('POJ',I/'DSBCC/legacy_data')]:
        tr.NUM_LABELS=1000 if task=='CodeNet' else 104
        frame=[]
        for split in ['train','val','test']:
            rows=tr.read_split(base/f'{split}_set.csv',strict=split!='test')
            codes,labels=zip(*rows)
            d=pd.DataFrame(dict(label=np.array(labels)+1,full_sha=[hashlib.sha256(c.encode()).hexdigest() for c in codes],split=split))
            d['length'],d['input_sha']=zip(*features(codes))
            frame.append(d)
        merged=pd.concat(frame,ignore_index=True)
        assert merged.full_sha.is_unique or task=='POJ'
        merged.to_csv(O/f'{task}_{name}_tokens.csv',index=False)
        for k in ([task,'Global'] if task=='CodeNet' else [task]):
            if k==task:train,val,test=frame
            else:
                def splitset(s):
                    codes=tr.read_split(L/'codenet_author_disjoint/data'/f'{s}_set.csv')
                    return merged.set_index('full_sha',drop=False).loc[[hashlib.sha256(c.encode()).hexdigest() for c,_ in codes]].reset_index(drop=True)
                train,val,test=map(splitset,['train','val','test'])
            collision=test.input_sha.isin(train.input_sha)
            multi=test.input_sha.isin(merged.groupby('input_sha').label.nunique().loc[lambda x:x>1].index)
            multi_test=test.input_sha.isin(test.groupby('input_sha').label.nunique().loc[lambda x:x>1].index)
            ceiling=test.groupby(['input_sha','label']).size().groupby(level=0).max().sum()/len(test)
            for r in v[(v.dataset==k)&v.model.str.startswith(name)].itertuples():
                p=pd.read_csv(R/r.run/'test_predictions.csv')
                assert np.array_equal(p.code_sha256,test.full_sha)
                ok=(p.true_label_1based==p.pred_label_1based).values
                for group,cond in [('all',test.length>0),('short',test.length<=512),('truncated',test.length>512),('train_input_match',collision),('conflict_any',multi),('conflict_test',multi_test),('unmatched',~collision)]:
                    results.append(dict(dataset=k,model=r.model,seed=r.seed,group=group,n=cond.sum(),accuracy=ok[cond].mean() if cond.any() else None,mistakes=(~ok[cond]).sum(),empirical_ceiling=ceiling))
            print(k,name,len(test),sum(test.length>512),collision.sum(),multi.sum(),multi_test.sum(),ceiling,flush=True)
pd.DataFrame(results).to_csv(O/'input_overlap.csv',index=False)

