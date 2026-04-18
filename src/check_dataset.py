"""Inspect the SAIR equational theories benchmark schema.

Run this before running the evaluator. The evaluator can infer common field
shapes, but this script is the place to confirm the actual split and column
names before setting any overrides.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset


DATASET_NAME = "SAIRfoundation/equational-theories-benchmark"
DEFAULT_CONFIG = "cells"


def shorten(value: Any, max_chars: int = 160) -> str:
    """Return a compact one-line preview for terminal output."""
    if isinstance(value, (dict, list, tuple)):
        text = json.dumps(value, ensure_ascii=False, default=str)
    else:
        text = str(value)
    text = " ".join(text.split())
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def value_looks_like_equation(value: Any) -> bool:
    return isinstance(value, str) and "=" in value


def value_looks_like_label(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int) and value in {0, 1}:
        return True
    if isinstance(value, str):
        return value.strip().upper() in {"TRUE", "FALSE", "YES", "NO", "1", "0"}
    return False


def print_split_summary(name: str, dataset: Dataset, examples: int) -> None:
    print(f"\nSplit: {name}")
    print(f"Rows: {dataset.num_rows}")
    print(f"Columns: {dataset.column_names}")
    print("Features:")
    print(dataset.features)

    sample_count = min(examples, dataset.num_rows)
    if sample_count == 0:
        return

    samples = [dataset[i] for i in range(sample_count)]
    equation_like_columns = []
    label_like_columns = []

    for column in dataset.column_names:
        values = [sample.get(column) for sample in samples]
        if any(value_looks_like_equation(value) for value in values):
            equation_like_columns.append(column)
        if any(value_looks_like_label(value) for value in values):
            label_like_columns.append(column)

    print(f"Equation-like columns from first {sample_count}: {equation_like_columns}")
    print(f"Label-like columns from first {sample_count}: {label_like_columns}")
    print("Sample rows:")
    for i, sample in enumerate(samples):
        print(f"  [{i}]")
        for column, value in sample.items():
            print(f"    {column}: {shorten(value)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the SAIR benchmark dataset.")
    parser.add_argument("--dataset", default=DATASET_NAME, help="Hugging Face dataset name")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Dataset config name")
    parser.add_argument("--split", default=None, help="Optional single split to inspect")
    parser.add_argument("--examples", type=int, default=3, help="Rows to preview per split")
    args = parser.parse_args()

    loaded = (
        load_dataset(args.dataset, args.config, split=args.split)
        if args.split
        else load_dataset(args.dataset, args.config)
    )

    if isinstance(loaded, DatasetDict):
        print(f"Dataset: {args.dataset}")
        print(f"Config: {args.config}")
        print(f"Available splits: {list(loaded.keys())}")
        for split_name, split_dataset in loaded.items():
            print_split_summary(split_name, split_dataset, args.examples)
        return

    if isinstance(loaded, Dataset):
        split_name = args.split or "selected"
        print(f"Dataset: {args.dataset}")
        print(f"Config: {args.config}")
        print_split_summary(split_name, loaded, args.examples)
        return

    if isinstance(loaded, Mapping):
        print(f"Dataset: {args.dataset}")
        print(f"Config: {args.config}")
        print(f"Available splits: {list(loaded.keys())}")
        for split_name, split_dataset in loaded.items():
            print_split_summary(split_name, split_dataset, args.examples)
        return

    raise TypeError(f"Unexpected dataset object: {type(loaded)!r}")


if __name__ == "__main__":
    main()
