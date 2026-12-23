#!/usr/bin/env python3
"""Sample fresh CodeNet C++1000 submissions from authors absent in prior CSVs."""

import argparse
import collections
import csv
import hashlib
import json
import random
import tarfile
from pathlib import Path


def read_prior_authors(csv_dir):
    authors = set()
    for split in ("train", "val", "test"):
        with (csv_dir / f"{split}_set.csv").open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                author = row.get("user_id", "").strip()
                if author:
                    authors.add(author)
    return authors


def author_split(author, seed):
    digest = hashlib.sha256(f"{seed}:{author}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    return "train" if bucket < 70 else ("val" if bucket < 85 else "test")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True,
                        help="Extracted Project_CodeNet root containing metadata/ and derived/.")
    parser.add_argument("--existing-csv-dir", type=Path, required=True,
                        help="Prior codenet_official_data directory with user_id columns.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-class", type=int, default=60)
    parser.add_argument("--minimum-per-class", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()

    archive = args.root / "derived/benchmarks/Project_CodeNet_C++1000.tar.gz"
    old_info = json.loads((args.existing_csv_dir / "dataset_info.json").read_text(encoding="utf-8"))
    label_map = old_info["label_map"]
    old_authors = read_prior_authors(args.existing_csv_dir)
    print(f"Prior authors excluded: {len(old_authors)}", flush=True)

    by_problem = collections.defaultdict(list)
    with tarfile.open(archive, "r:gz") as source:
        for member in source:
            if not member.isfile() or not member.name.endswith(".cpp"):
                continue
            parts = Path(member.name).parts
            if len(parts) == 3 and parts[1] in label_map:
                by_problem[parts[1]].append(member.name)
    if set(by_problem) != set(label_map):
        raise RuntimeError(f"Archive problem list differs from saved labels: {len(by_problem)} found")

    selected = {}
    eligibility = {}
    for problem_id in sorted(label_map):
        names = by_problem[problem_id]
        member_by_id = {Path(name).stem: name for name in names}
        member_ids = set(member_by_id)
        metadata_path = args.root / "metadata" / f"{problem_id}.csv"
        eligible = []
        with metadata_path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                submission_id = row.get("submission_id", "")
                user_id = row.get("user_id", "").strip()
                if (submission_id in member_ids and row.get("status") == "Accepted"
                        and user_id and user_id not in old_authors):
                    eligible.append((submission_id, user_id))
        eligibility[problem_id] = len(eligible)
        if len(eligible) < args.minimum_per_class:
            raise RuntimeError(f"{problem_id} has only {len(eligible)} fresh accepted authors/submissions")
        chosen_count = min(args.per_class, len(eligible))
        rng = random.Random(f"{args.seed}:{problem_id}")
        for submission_id, user_id in rng.sample(sorted(eligible), chosen_count):
            member_name = member_by_id[submission_id]
            label = int(label_map[problem_id])
            selected[member_name] = (label, problem_id, user_id)
    print(f"Selected {len(selected)} fresh submissions; extracting source", flush=True)

    rows = {name: [] for name in ("train", "val", "test")}
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            metadata = selected.get(member.name)
            if metadata is None:
                continue
            raw = source.extractfile(member).read()
            code = raw.decode("utf-8", errors="replace")
            if not code.strip():
                continue
            label, problem_id, user_id = metadata
            digest = hashlib.sha256(code.encode("utf-8")).hexdigest()
            split = author_split(user_id, args.seed)
            rows[split].append((Path(member.name).stem, code, label, member.name,
                                problem_id, user_id, digest))
    if sum(len(group) for group in rows.values()) != len(selected):
        raise RuntimeError("Some selected archive members were not extracted")

    hash_labels = collections.defaultdict(set)
    for split_rows in rows.values():
        for row in split_rows:
            hash_labels[row[-1]].add(row[2])
    conflicts = {digest for digest, labels in hash_labels.items() if len(labels) > 1}
    seen = set()
    removed = {}
    for split in ("train", "val", "test"):
        clean = []
        removed[split] = 0
        for row in sorted(rows[split], key=lambda item: (item[2], item[0])):
            if row[-1] in conflicts or row[-1] in seen:
                removed[split] += 1
                continue
            seen.add(row[-1])
            clean.append(row)
        rows[split] = clean

    labels = set(int(value) for value in label_map.values())
    for split, split_rows in rows.items():
        present = {row[2] for row in split_rows}
        if present != labels:
            missing = sorted(labels - present)
            raise RuntimeError(f"{split} is missing {len(missing)} labels after split/dedup: {missing[:20]}")

    output_data = args.output / "data"
    output_data.mkdir(parents=True, exist_ok=False)
    for split, split_rows in rows.items():
        with (output_data / f"{split}_set.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("id", "code", "label", "path", "problem_id", "user_id", "code_sha256"))
            writer.writerows(split_rows)

    author_sets = {split: {row[5] for row in split_rows} for split, split_rows in rows.items()}
    report = {
        "dataset": "Project CodeNet C++1000 fresh-author Accepted-only subset",
        "seed": args.seed,
        "per_class_cap": args.per_class,
        "minimum_fresh_accepted_submissions_per_class": args.minimum_per_class,
        "prior_authors_excluded": len(old_authors),
        "eligible_fresh_by_class": eligibility,
        "rows": {split: len(split_rows) for split, split_rows in rows.items()},
        "authors": {split: len(author_sets[split]) for split in rows},
        "classes": {split: len({row[2] for row in split_rows}) for split, split_rows in rows.items()},
        "exact_duplicates_removed": removed,
        "author_overlap": {
            f"{left}_{right}": len(author_sets[left] & author_sets[right])
            for left, right in (("train", "val"), ("train", "test"), ("val", "test"))
        },
        "source_archive": str(archive),
        "notes": "All authors were absent from the previously used CodeNet CSVs. Split assignment is global by author. Exact duplicate code is removed across splits.",
    }
    (args.output / "dataset_info.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in
                      ("prior_authors_excluded", "rows", "authors", "classes",
                       "exact_duplicates_removed", "author_overlap")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
