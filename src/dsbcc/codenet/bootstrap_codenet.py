#!/usr/bin/env python3
"""Paired row bootstrap for the existing three-seed CodeNet predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


SEEDS = (42, 123, 2025)
MODELS = {
    "DeepSeek": "deepseek_codenet_full_seed{}",
    "Qwen2.5-Math": "qwen_math_codenet_full_seed{}",
    "Qwen2.5-Coder": "qwen_coder_codenet_full_seed{}",
}


def read_predictions(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    identity = [(r["valid_row_index"], r["code_sha256"], r["true_label_1based"]) for r in rows]
    truth = np.asarray([int(r["true_label_1based"]) - 1 for r in rows], dtype=np.int32)
    prediction = np.asarray([int(r["pred_label_1based"]) - 1 for r in rows], dtype=np.int32)
    return identity, truth, prediction


def scores(truth, prediction, weights, n_classes):
    total = weights.sum()
    correct = np.bincount(truth, weights=weights * (truth == prediction), minlength=n_classes)
    support = np.bincount(truth, weights=weights, minlength=n_classes)
    predicted = np.bincount(prediction, weights=weights, minlength=n_classes)
    f1_denominator = support + predicted
    per_class_f1 = np.divide(2 * correct, f1_denominator,
                             out=np.zeros(n_classes, dtype=np.float64), where=f1_denominator > 0)
    return float(correct.sum() / total), float(per_class_f1.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    predictions = {model: [] for model in MODELS}
    reference = None
    truth = None
    for seed in SEEDS:
        for model, pattern in MODELS.items():
            current_identity, current_truth, current_prediction = read_predictions(
                args.runs / pattern.format(seed) / "test_predictions.csv")
            if reference is None:
                reference, truth = current_identity, current_truth
            elif current_identity != reference or not np.array_equal(current_truth, truth):
                raise ValueError(f"Sample identity/order mismatch for {model}, seed {seed}")
            predictions[model].append(current_prediction)

    n_classes = int(truth.max()) + 1
    n = len(truth)
    observed = {}
    for model in MODELS:
        observed[model] = [scores(truth, p, np.ones(n), n_classes) for p in predictions[model]]

    rng = np.random.default_rng(args.seed)
    comparisons = {}
    for baseline in ("Qwen2.5-Math", "Qwen2.5-Coder"):
        bootstrap_accuracy = np.empty(args.replicates, dtype=np.float64)
        bootstrap_macro_f1 = np.empty(args.replicates, dtype=np.float64)
        for replicate in range(args.replicates):
            weights = np.bincount(rng.integers(0, n, size=n), minlength=n).astype(np.float64)
            accuracy_differences = []
            f1_differences = []
            for seed_index in range(len(SEEDS)):
                ds_accuracy, ds_f1 = scores(truth, predictions["DeepSeek"][seed_index], weights, n_classes)
                base_accuracy, base_f1 = scores(truth, predictions[baseline][seed_index], weights, n_classes)
                accuracy_differences.append(ds_accuracy - base_accuracy)
                f1_differences.append(ds_f1 - base_f1)
            bootstrap_accuracy[replicate] = np.mean(accuracy_differences)
            bootstrap_macro_f1[replicate] = np.mean(f1_differences)
        comparisons[baseline] = {
            "observed_mean_accuracy_difference": float(np.mean([
                observed["DeepSeek"][i][0] - observed[baseline][i][0] for i in range(3)])),
            "accuracy_difference_95pct_ci": np.quantile(bootstrap_accuracy, [0.025, 0.975]).tolist(),
            "accuracy_difference_97_5pct_ci_bonferroni_two_comparisons": np.quantile(
                bootstrap_accuracy, [0.0125, 0.9875]).tolist(),
            "observed_mean_macro_f1_difference": float(np.mean([
                observed["DeepSeek"][i][1] - observed[baseline][i][1] for i in range(3)])),
            "macro_f1_difference_95pct_ci": np.quantile(bootstrap_macro_f1, [0.025, 0.975]).tolist(),
            "macro_f1_difference_97_5pct_ci_bonferroni_two_comparisons": np.quantile(
                bootstrap_macro_f1, [0.0125, 0.9875]).tolist(),
            "seed_level_differences": [{
                "seed": seed,
                "accuracy": observed["DeepSeek"][i][0] - observed[baseline][i][0],
                "macro_f1": observed["DeepSeek"][i][1] - observed[baseline][i][1],
            } for i, seed in enumerate(SEEDS)],
        }

    result = {
        "n_test_rows": n,
        "classes": n_classes,
        "seeds": list(SEEDS),
        "bootstrap_replicates": args.replicates,
        "bootstrap_unit": "test row, paired across all models and seeds",
        "seed_aggregation": "mean of the three seed-specific metric differences per resample",
        "model_metrics_by_seed": {
            model: [{"seed": seed, "accuracy": values[0], "macro_f1": values[1]}
                    for seed, values in zip(SEEDS, observed[model])]
            for model in MODELS
        },
        "comparisons": comparisons,
        "interpretation": "Exploratory sample-level uncertainty on this fixed test set; seed variation is reported separately and is not replaced by bootstrap resampling.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
