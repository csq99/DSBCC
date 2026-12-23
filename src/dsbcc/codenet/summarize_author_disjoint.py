#!/usr/bin/env python3
"""Summarize completed author-disjoint runs and same-seed historical references."""

import csv
import json
import statistics
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = HERE / "runs_author_disjoint"
REFERENCE = ROOT / "paper_evidence_20261130_112930" / "DSBCC" / "codenet_official_runs"
SEEDS = (42, 123, 2025)
MODELS = {
    "CodeBERT full fine-tuning": ("author_disjoint_codebert_full_seed{}", "codebert_codenet_full_seed{}"),
    "DeepSeek LoRA": ("author_disjoint_deepseek_lora_seed{}", "deepseek_codenet_lora_seed{}"),
}


def read_metric(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mean_sd(values):
    if not values:
        return "pending"
    mean = statistics.mean(values)
    if len(values) == 1:
        return f"{mean:.5f} (single seed)"
    return f"{mean:.5f} ± {statistics.stdev(values):.5f}"


def main():
    report_rows = []
    for model_name, (run_template, reference_template) in MODELS.items():
        current = []
        reference = []
        for seed in SEEDS:
            result_path = RUNS / run_template.format(seed) / "metrics.json"
            if result_path.is_file():
                current.append((seed, read_metric(result_path)))
            reference_path = REFERENCE / reference_template.format(seed) / "metrics.json"
            if reference_path.is_file():
                reference.append((seed, read_metric(reference_path)))
        current_by_seed = dict(current)
        reference_by_seed = dict(reference)
        paired_delta_f1 = [current_by_seed[s]["test"]["macro_f1"] -
                           reference_by_seed[s]["test"]["macro_f1"]
                           for s in SEEDS if s in current_by_seed and s in reference_by_seed]
        report_rows.append({
            "model": model_name,
            "runs_complete": len(current),
            "accuracy": mean_sd([r["test"]["accuracy"] for _, r in current]),
            "macro_f1": mean_sd([r["test"]["macro_f1"] for _, r in current]),
            "mcc": mean_sd([r["test"]["mcc"] for _, r in current]),
            "train_hours": mean_sd([r["train_seconds"] / 3600 for _, r in current]),
            "peak_allocated_gib": mean_sd([r["peak_allocated_gpu_gib"] for _, r in current]),
            "historical_random_split_f1": mean_sd([r["test"]["macro_f1"] for _, r in reference]),
            "paired_f1_difference_vs_historical": mean_sd(paired_delta_f1),
        })

    csv_path = HERE / "author_disjoint_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)

    lines = [
        "# CodeNet 作者隔离训练结果",
        "",
        "完整结果按三种子均值 ± 样本标准差汇总。历史随机划分只作参考，因为当前作者隔离划分重用了此前已评估的样本，且测试样本组成发生变化。",
        "",
        "| 模型 | 完成运行 | Accuracy | Macro-F1 | MCC | 训练时间（小时） | 峰值分配显存（GiB） | 历史随机划分 Macro-F1 | 同 seed 差值（作者隔离减历史） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in report_rows:
        lines.append("| {model} | {runs_complete}/3 | {accuracy} | {macro_f1} | {mcc} | {train_hours} | {peak_allocated_gib} | {historical_random_split_f1} | {paired_f1_difference_vs_historical} |".format(**row))
    lines.extend([
        "",
        "该实验使用既有 CSV 重划分，适合判断本地训练是否能适配新作者划分。正式泛化结论仍需从未进入旧 CSV 的 CodeNet 提交和作者构造独立测试数据。",
        "",
    ])
    (HERE / "author_disjoint_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
