"""Offline verification of holdout identities and independently recomputed scores."""
import csv, hashlib, json, collections
from pathlib import Path
import numpy as np
import pandas as pd
O=Path(__file__).resolve().parent
F=O/'fresh'
R=O.parent
L=R/'local_generalization'
def digest(x):return hashlib.sha256(x).hexdigest()
def codehash(s):return digest(s.strip().encode('utf-8'))
def read(path):
    with path.open(encoding="utf-8-sig",newline='') as f:yield from csv.DictReader(f)
def check(x,y):assert abs(float(x)-float(y))<1e-10,(x,y)
c=json.loads((F/'cohort.json').read_text())
assert digest((F/'manifest.csv').read_bytes())==c['manifest_sha256']
assert digest((O/'holdout_protocol.md').read_bytes())==c['protocol_sha256']
fresh=list(read(F/'manifest.csv'))
codes=list(read(F/'inputs.csv'))
assert len(codes)==len(fresh)==c['n']
for a,b in zip(fresh,codes):
    assert codehash(b.pop('code'))==a['sha'] and a==b
prior=R/'local_inputs_extracted/DSBCC/codenet_official_data'
mapping=json.loads((prior/'dataset_info.json').read_text())['label_map']
assert all(mapping[r['problem_id']]==int(r['label']) for r in fresh)
assert len(set((r['user_id'],r['label']) for r in fresh))==len(fresh)
assert max(collections.Counter(r['label'] for r in fresh).values())<=10
report={'missing_problems':sorted(set(mapping)-{r['problem_id'] for r in fresh}),'cohorts':{},'predictions':{}}
for folder in [prior,L/'codenet_author_disjoint/data']:
    u=set();s=set();h=set()
    for k in ['train','val','test']:
        for r in read(folder/f'{k}_set.csv'):
            u.add(r['user_id']);s.add(r['id']);h.add(codehash(r['code']))
    assert len(u)==19974 and len(s)==len(h)==120000
    stats={}
    for key,old in [('user_id',u),('id',s),('sha',h)]:
        new={r[key] for r in fresh}
        assert new.isdisjoint(old) and len(new)==(c['authors'] if key=='user_id' else c['n'])
        stats[key]=dict(previous=len(old),fresh=len(new),intersection=len(new&old))
    report['cohorts'][folder.relative_to(R).as_posix()]=stats
truth=np.array([int(r['label']) for r in fresh])
support=np.bincount(truth,minlength=1001)
labels=np.flatnonzero(support)
assert len(labels)==c['problems']
expected={(r['model'],r['seed'],r['policy']):r for r in read(F/'windows.csv')}
assert len(expected)==18
for name,run in [('CodeBERT','codebert_full'),('DeepSeek LoRA','deepseek_lora')]:
    for seed in ['42','123','2025']:
        for p,tag in [('Prefix',''),('Ends','ends_'),('Tail','tail_')]:
            path=F/f'{tag}{run}_{seed}.csv'
            records=list(read(path))
            assert len(records)==len(fresh)
            assert all(a[k]==b[k] for a,b in zip(fresh,records) for k in ['id','sha','label'])
            pred=np.array([int(x['pred']) for x in records])
            assert 1<=min(pred)<=max(pred)<=1000
            if p=='Prefix':base=pred
            else:
                short=np.array([int(r['length'])<=512 for r in records])
                assert np.array_equal(pred[short],base[short])
            correct=truth==pred
            tp=np.bincount(truth[correct],minlength=1001)
            cnt=np.bincount(pred,minlength=1001)
            row=expected[name,seed,p]
            check(correct.mean(),row['accuracy'])
            check(np.mean(tp[labels]/support[labels]),row['balanced'])
            check(np.mean(2*tp[labels]/(cnt[labels]+support[labels])),row['macro_f1'])
            if tag:check(correct[~short].mean(),row['long_accuracy'])
            report['predictions'][path.name]=digest(path.read_bytes())
df=pd.read_csv(F/'windows.csv')
df.groupby(['model','policy'])[['accuracy','balanced','macro_f1','long_accuracy']].agg(['mean','std']).round(8).to_csv(F/'verified_summary.csv')
report['verified_rows']=len(report['predictions'])*len(fresh)
report['prediction_files']=len(report['predictions'])
(F/'verification.json').write_text(json.dumps(report,indent=2))
print(report['verified_rows'],report['missing_problems'])
print(df.groupby(['model','policy']).balanced.agg(['mean','std']))

