"""Audit the pinned CodeXGLUE BCB files and make fixed 10% pilot subsets."""
import collections
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3] / 'local_inputs_extracted/DSBCC/BCB'
DATA = ROOT / 'data'


def load_functions():
    funcs = {}
    with (DATA / 'data.jsonl').open(encoding='utf8') as f:
        for line in f:
            obj = json.loads(line)
            key = str(obj['idx'])
            if key in funcs:
                raise ValueError('Duplicate function ID: ' + key)
            funcs[key] = obj['func']
    return funcs


def read_pairs(path, funcs):
    rows = []
    with path.open(encoding='utf8') as f:
        for i, line in enumerate(f, 1):
            a, b, label = line.split()
            if a not in funcs or b not in funcs or label not in ('0', '1'):
                raise ValueError(f'{path}:{i}: missing function or invalid label')
            rows.append((a, b, int(label)))
    return rows


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def main():
    manifest = json.loads((DATA / 'download_manifest.json').read_text())
    for item in manifest['files']:
        raw = (ROOT / item['file']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raise ValueError('Download fingerprint changed: ' + item['file'])
    funcs = load_functions()
    splits = {s: read_pairs(DATA / f'{s}.txt', funcs) for s in ('train', 'valid', 'test')}
    expected = {'train': 901028, 'valid': 415416, 'test': 415416}
    if {s: len(x) for s, x in splits.items()} != expected:
        raise ValueError('Counts differ from official README')
    hashes = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in funcs.items()}
    report = {'source': manifest, 'functions': len(funcs), 'splits': {}, 'overlaps': {},
              'protocol': 'Fixed seed42 stratified 10% train and 10% validation; full official test. '
                          'Independent fine-tuning from pretrained weights, not POJ/CodeNet checkpoints.',
              'notes': 'Official pair split retained. Shared functions or text across splits are audited, '
                       'not claimed to be function-disjoint or project-disjoint. Clone types not supplied.'}
    idsets, pairsets, hashpairsets = {}, {}, {}
    for split, rows in splits.items():
        idsets[split] = {x for a, b, y in rows for x in (a, b)}
        ps = collections.defaultdict(set)
        hs = collections.defaultdict(set)
        for a, b, y in rows:
            ps[tuple(sorted((a, b)))].add(y)
            hs[tuple(sorted((hashes[a], hashes[b])))].add(y)
        pairsets[split], hashpairsets[split] = set(ps), set(hs)
        report['splits'][split] = {'pairs': len(rows), 'labels': dict(collections.Counter(y for a,b,y in rows)),
                                  'functions': len(idsets[split]), 'unordered_unique_pairs': len(ps),
                                  'conflicting_id_pairs': sum(len(y)>1 for y in ps.values()),
                                  'same_text_pairs': sum(hashes[a]==hashes[b] for a,b,y in rows)}
        if any(len(y)>1 for y in ps.values()):
            raise ValueError('Conflicting pair labels in ' + split)
        if split != 'test':
            rng = random.Random(42)
            selected = []
            for label in (0,1):
                indices = [i for i,row in enumerate(rows) if row[2]==label]
                selected.extend(rng.sample(indices, round(len(indices)*.1)))
            selected.sort()
            with (DATA / f'{split}_10pct.txt').open('w', encoding='utf8') as f:
                for i in selected:
                    a,b,y = rows[i]
                    f.write(f'{a}\t{b}\t{y}\n')
            write_json(DATA / f'{split}_selection.json', {'seed':42, 'indices':selected,
                'source_sha256':hashlib.sha256((DATA/f'{split}.txt').read_bytes()).hexdigest()})
            report['splits'][split]['pilot_pairs'] = len(selected)
    for a,b in (('train','valid'),('train','test'),('valid','test')):
        report['overlaps'][a+'_'+b] = {'function_ids':len(idsets[a]&idsets[b]),
            'unordered_id_pairs':len(pairsets[a]&pairsets[b]),
            'unordered_text_hash_pairs':len(hashpairsets[a]&hashpairsets[b])}
        if pairsets[a]&pairsets[b]:
            raise ValueError('Identical pair leakage across official splits; protocol review required')
    write_json(DATA / 'audit.json', report)
    print(json.dumps({k:report[k] for k in ('functions','splits','overlaps')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
