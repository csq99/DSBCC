#!/usr/bin/env python3
"""Create a global author-disjoint diagnostic split from existing CodeNet CSVs."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


SPLIT_ORDER = ("train", "val", "test")
THRESHOLDS = (70, 85, 100)


def bucket_for(author, seed):
    digest = hashlib.sha256(f"{seed}:{author}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    rows = []
    source_hashes = {}
    for source_split in SPLIT_ORDER:
        path = args.data / f"{source_split}_set.csv"
        source_hashes[source_split] = hashlib.sha256(path.read_bytes()).hexdigest()
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"code", "label", "user_id", "problem_id"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Missing required metadata columns in {path}")
            for row_index, row in enumerate(reader):
                author = row["user_id"].strip()
                if not author:
                    raise ValueError(f"Empty user_id in {path}, row {row_index + 2}")
                rows.append({
                    "source_split": source_split,
                    "source_row": row_index,
                    "id": row["id"],
                    "code": row["code"],
                    "label": int(row["label"]),
                    "path": row["path"],
                    "problem_id": row["problem_id"],
                    "user_id": author,
                    "code_sha256": row["code_sha256"],
                })

    author_bucket = {}
    for row in rows:
        author_bucket.setdefault(row["user_id"], bucket_for(row["user_id"], args.seed))
    output_split = {}
    for author, bucket in author_bucket.items():
        output_split[author] = "train" if bucket < THRESHOLDS[0] else (
            "val" if bucket < THRESHOLDS[1] else "test")
    by_split = {split: [] for split in SPLIT_ORDER}
    for row in rows:
        row["author_split"] = output_split[row["user_id"]]
        by_split[row["author_split"]].append(row)

    labels = set(row["label"] for row in rows)
    class_counts = {split: Counter(row["label"] for row in split_rows)
                    for split, split_rows in by_split.items()}
    missing = {split: sorted(labels - set(class_counts[split])) for split in SPLIT_ORDER}
    if any(missing.values()):
        raise RuntimeError(f"Some labels are absent after global author split: {missing}")

    target = args.output / "data"
    target.mkdir(parents=True, exist_ok=False)
    manifest_rows = []
    for split, split_rows in by_split.items():
        with (target / f"{split}_set.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("id", "code", "label", "path", "problem_id", "user_id", "code_sha256"))
            writer.writerows((r["id"], r["code"], r["label"], r["path"], r["problem_id"],
                              r["user_id"], r["code_sha256"]) for r in split_rows)
        for row in split_rows:
            manifest_rows.append((row["source_split"], row["source_row"], split,
                                  row["user_id"], row["label"], row["id"]))
    with (args.output / "sample_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("original_split", "original_row", "author_split", "user_id", "label", "id"))
        writer.writerows(manifest_rows)

    author_sets = {split: {row["user_id"] for row in split_rows}
                   for split, split_rows in by_split.items()}
    overlaps = {f"{left}_{right}": len(author_sets[left] & author_sets[right])
                for left, right in (("train", "val"), ("train", "test"), ("val", "test"))}
    report = {
        "dataset": "Existing selected Project CodeNet C++1000 accepted-only CSV sample",
        "purpose": "Exploratory global-author-disjoint diagnostic split; source samples were used in previous experiments",
        "seed": args.seed,
        "source_csv_sha256": source_hashes,
        "rows": {split: len(split_rows) for split, split_rows in by_split.items()},
        "authors": {split: len(author_sets[split]) for split in SPLIT_ORDER},
        "author_overlap_pairs": overlaps,
        "label_counts": {split: len(class_counts[split]) for split in SPLIT_ORDER},
        "minimum_samples_per_class": {split: min(class_counts[split].values()) for split in SPLIT_ORDER},
        "samples_from_each_original_split": {
            split: Counter(row["source_split"] for row in split_rows)
            for split, split_rows in by_split.items()
        },
        "split_method": "Deterministic SHA-256 hash of seed and global user_id, bucket thresholds 70/15/15",
        "test_reuse_note": "This is a pilot only. All source rows belong to the previously evaluated selected sample, so obtain new CodeNet submissions for a formal untouched test.",
    }
    (args.output / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2, default=dict))


if __name__ == "__main__":
    main()
