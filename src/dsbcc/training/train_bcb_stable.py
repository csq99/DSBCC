"""Predeclared BCB stability follow-up; never selects settings using test scores.

Full official train, one frozen official-10% validation subset, full official test.
Preserves the aligned model/input/batch recipe, with lower LR and validation-only
early stopping (at most three epochs). Both threshold policies are exported.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from prepare_bcb import ROOT, DATA, load_functions, read_pairs, write_json
from train_bcb_aligned import PairModel, Pairs, binary_metrics


def select_threshold(labels, probabilities):
    candidates = np.arange(1, 100, dtype=np.float64) / 100
    scores = [f1_score(labels, probabilities >= t, zero_division=0) for t in candidates]
    k = int(np.argmax(scores))
    return float(candidates[k]), float(scores[k])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model', choices=['codebert'], default='codebert')
    ap.add_argument('--gpu', type=int, required=True)
    ap.add_argument('--train-percent', type=int, choices=[100], default=100)
    ap.add_argument('--seed', type=int, choices=[42, 123456, 2025], required=True)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--patience', type=int, default=1)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    if args.lr != 1e-5 or args.epochs != 3 or args.patience != 1:
        ap.error('This frozen follow-up uses lr=1e-5, max epochs=3, patience=1.')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one visible CUDA GPU')
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    modelpath = ROOT.parents[1] / 'models/codebert-base'
    out = Path(__file__).resolve().parents[2] / 'runs' / f'stable_codebert_train100_seed{args.seed}{"_smoke" if args.smoke else ""}'
    source_paths = [Path(__file__), Path(__file__).with_name('train_bcb_aligned.py'), Path(__file__).with_name('prepare_bcb.py'), Path(__file__).with_name('official_evaluator.py')]
    protocol = {
        'model': 'codebert', 'model_path': str(modelpath), 'seed': args.seed,
        'training': 'full', 'followup': 'validation-only stability repair, not untouched-test confirmation',
        'train_file': 'train_official100.txt', 'valid_file': 'valid_official10.txt', 'test_file': 'test.txt',
        'epochs': 3, 'early_stopping_patience': 1, 'minimum_improvement': 0.0,
        'batch_pairs': 4, 'gradient_accumulation': 4, 'eval_function_batch': 16,
        'max_tokens_per_function': 400, 'learning_rate': args.lr, 'weight_decay': 0.0,
        'warmup_steps': 'one effective-batch epoch, as in the CodeXGLUE CodeBERT recipe',
        'scheduler': 'linear, budget computed for all 3 epochs; no rescheduling after early stop',
        'max_grad_norm': 1.0, 'pooling': 'CLS',
        'head': 'ordered concatenation, dropout 0.1, Linear(2h,h), tanh, dropout, Linear(h,2)',
        'preprocessing': 'official-style whitespace collapse before tokenization; frozen across seeds',
        'attention': 'sdpa', 'parameter_dtype': 'fp32', 'autocast': 'bf16',
        'execution': 'local Windows RTX 5070 Ti follow-up; separately reported from server runs',
        'checkpoint_selection': 'maximum validation binary F1 on threshold grid .01-.99; first maximum wins',
        'threshold_comparison': '>=', 'threshold_primary': 'selected on validation only',
        'secondary_threshold': 0.5, 'smoke': args.smoke,
        'data_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (DATA / 'data.jsonl', DATA / 'train_official100.txt', DATA / 'valid_official10.txt', DATA / 'test.txt', DATA / 'audit.json')},
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
    }
    if out.exists() and any(out.iterdir()):
        marker = out / ('smoke_result.json' if args.smoke else 'metrics.json')
        if marker.exists() and json.loads((out / 'run_config.json').read_text()) == protocol:
            print('ALREADY COMPLETE, matching protocol:', out, flush=True)
            return
        raise RuntimeError('Will not overwrite incomplete/different run: ' + str(out))
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'run_config.json', protocol)
    funcs = load_functions()
    train = read_pairs(DATA / protocol['train_file'], funcs)
    valid = read_pairs(DATA / protocol['valid_file'], funcs)
    if args.smoke:
        train = [r for y in (0, 1) for r in [x for x in train if x[2] == y][:16]]
        valid = [r for y in (0, 1) for r in [x for x in valid if x[2] == y][:16]]
    print('PAIRS', len(train), len(valid), 'OUT', out, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(modelpath), local_files_only=True)
    tokenizer.padding_side = 'right'
    tokens = {}
    keys = sorted(funcs)
    for start in range(0, len(keys), 256):
        ks = keys[start:start + 256]
        enc = tokenizer([' '.join(funcs[k].split()) for k in ks], truncation=True, max_length=400)
        tokens.update(zip(ks, enc['input_ids']))

    def collate(batch):
        enc = tokenizer.pad({'input_ids': [v for a, b, y in batch for v in (a, b)]}, padding=True, pad_to_multiple_of=8, return_tensors='pt')
        return enc['input_ids'], enc['attention_mask'], torch.tensor([y for a, b, y in batch], dtype=torch.long)

    model = PairModel(str(modelpath), 'sdpa').cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    loader = DataLoader(Pairs(train, tokens), batch_size=4, shuffle=True, collate_fn=collate, num_workers=0)
    epochs = 1 if args.smoke else args.epochs
    accum = 4
    total_steps = math.ceil(len(loader) / accum) * epochs
    warmup_steps = max(1, math.ceil(len(loader) / accum))
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    def autocast():
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)

    @torch.no_grad()
    def evaluate(pairs):
        model.eval()
        needed = sorted({k for a, b, y in pairs for k in (a, b)})
        embs = {}
        for start in range(0, len(needed), 16):
            ks = needed[start:start + 16]
            enc = tokenizer.pad({'input_ids': [tokens[k] for k in ks]}, padding=True, pad_to_multiple_of=8, return_tensors='pt')
            with autocast():
                h = model.encode(enc['input_ids'].cuda(), enc['attention_mask'].cuda())
            if not torch.isfinite(h).all():
                raise FloatingPointError('Nonfinite evaluation embedding')
            embs.update({k: v.float().cpu() for k, v in zip(ks, h)})
        probs = []
        for start in range(0, len(pairs), 1024):
            batch = pairs[start:start + 1024]
            features = torch.stack([torch.cat([embs[a], embs[b]]) for a, b, y in batch]).cuda()
            with autocast():
                logits = model.head(features)
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Nonfinite evaluation logits')
            probs.append(logits.float().softmax(-1)[:, 1].cpu().numpy())
        return np.array([y for a, b, y in pairs]), np.concatenate(probs)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    history, best, bad_epochs, globalstep, best_epoch = [], -1, 0, 0, None
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, epoch_start = 0.0, time.perf_counter()
        for i, (ids, mask, y) in enumerate(loader):
            # Weight the last accumulation group by its actual number of examples.
            group_start = (i // accum) * accum * loader.batch_size
            group_n = min(accum * loader.batch_size, len(train) - group_start)
            with autocast():
                logits = model(ids.cuda(), mask.cuda())
                loss = nn.functional.cross_entropy(logits.float(), y.cuda())
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training loss')
            (loss * len(y) / group_n).backward()
            loss_sum += loss.item()
            if (i + 1) % accum == 0 or i + 1 == len(loader):
                norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                globalstep += 1
                if globalstep % 100 == 0 or args.smoke:
                    print(json.dumps({'epoch': epoch + 1, 'microbatch': i + 1, 'optimizer_step': globalstep,
                        'loss': loss_sum / (i + 1), 'grad_norm': float(norm), 'lr': scheduler.get_last_lr()[0],
                        'elapsed_s': round(time.perf_counter() - started, 1)}), flush=True)
        y, p = evaluate(valid)
        threshold, score = select_threshold(y, p)
        fixed = binary_metrics(y, p, 0.5)
        selected = binary_metrics(y, p, threshold)
        row = {'epoch': epoch + 1, 'loss': loss_sum / (i + 1), 'seconds': time.perf_counter() - epoch_start,
            'valid': fixed, 'valid_selected_threshold': selected, 'probability_std': float(np.std(p)),
            'positive_fraction_0_5': float(np.mean(p >= .5)), 'optimizer_step': globalstep,
            'learning_rate_after_epoch': scheduler.get_last_lr()[0]}
        history.append(row)
        write_json(out / 'history.json', history)
        print('VALIDATION', json.dumps(row), flush=True)
        if score > best:
            best, best_epoch, bad_epochs = score, epoch + 1, 0
            torch.save(model.state_dict(), out / 'best_weights.pt')
            np.savez_compressed(out / 'best_valid_predictions.npz', labels=y, probabilities=p)
        else:
            bad_epochs += 1
        if bad_epochs >= args.patience:
            print('EARLY STOP, validation did not improve', flush=True)
            break
    if args.smoke:
        write_json(out / 'smoke_result.json', {'smoke_only': True, 'test_evaluated': False,
            'optimizer_steps': globalstep, 'validation': selected, 'finite_gradients': True})
        print('SMOKE PASSED; no held-out test evaluation', flush=True)
        return
    train_and_valid_seconds = time.perf_counter() - started
    model.load_state_dict(torch.load(out / 'best_weights.pt', map_location='cpu', weights_only=True))
    saved = np.load(out / 'best_valid_predictions.npz')
    y, p = saved['labels'], saved['probabilities']
    threshold, _ = select_threshold(y, p)
    selection = {'checkpoint_selection': protocol['checkpoint_selection'], 'selected_epoch': best_epoch,
        'validation_threshold': threshold, 'threshold': threshold, 'comparison': '>=',
        'primary_official_predictions': 'predictions.txt uses validation-selected threshold',
        'secondary_official_predictions': 'predictions_threshold_0_5.txt uses fixed 0.5',
        'test_used_for_selection': False}
    write_json(out / 'selection.json', selection)
    test = read_pairs(DATA / 'test.txt', funcs)
    eval_start = time.perf_counter()
    labels, prob = evaluate(test)
    result = {'protocol': protocol, 'selection': selection, 'validation': binary_metrics(y, p, threshold),
        'test': binary_metrics(labels, prob, threshold), 'test_threshold_0_5': binary_metrics(labels, prob, .5),
        'history': history, 'train_and_validation_seconds': train_and_valid_seconds,
        'test_seconds': time.perf_counter() - eval_start, 'total_seconds': time.perf_counter() - started,
        'peak_reserved_gpu_gib': torch.cuda.max_memory_reserved() / 1024 ** 3,
        'peak_allocated_gpu_gib': torch.cuda.max_memory_allocated() / 1024 ** 3,
        'parameters': sum(p.numel() for p in model.parameters()), 'gpu': torch.cuda.get_device_name(0),
        'versions': {'torch': torch.__version__, 'transformers': __import__('transformers').__version__}}
    np.savez_compressed(out / 'test_predictions.npz', labels=labels, probabilities=prob)
    for name, t, metrics in [('predictions', threshold, result['test']), ('predictions_threshold_0_5', .5, result['test_threshold_0_5'])]:
        prediction_path = out / f'{name}.txt'
        with prediction_path.open('w', encoding='utf8') as f:
            for (a, b, _), p in zip(test, prob):
                f.write(f'{a}\t{b}\t{int(p >= t)}\n')
        official = subprocess.run([sys.executable, str(Path(__file__).with_name('official_evaluator.py')),
            '-a', str(DATA / 'test.txt'), '-p', str(prediction_path)], capture_output=True, text=True, check=True)
        official_path = out / ('official_evaluation.txt' if name == 'predictions' else 'official_evaluation_threshold_0_5.txt')
        official_path.write_text(official.stdout + official.stderr, encoding='utf8')
        scores = ast.literal_eval(official.stdout.strip())
        for key, target in [('F1', 'f1'), ('Precision', 'precision'), ('Recall', 'recall')]:
            if abs(scores[key] - metrics[target]) > 1e-10:
                raise ValueError('Official evaluator disagrees with saved metrics')
    write_json(out / 'metrics.json', result)
    print('COMPLETE', json.dumps(result['test']), flush=True)


if __name__ == '__main__':
    main()
