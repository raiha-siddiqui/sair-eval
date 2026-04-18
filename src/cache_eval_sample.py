"""Cache a small local JSONL sample from the SAIR benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset


DATASET_NAME = "SAIRfoundation/equational-theories-benchmark"
DEFAULT_CONFIG = "cells"
DEFAULT_SPLIT = "train"
DEFAULT_OUTPUT = "data/cells_train_sample.jsonl"


def make_json_safe(value: Any) -> Any:
    """Convert dataset values to JSON-serializable Python objects."""
    if isinstance(value, dict):
        return {key: make_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    if hasattr(value, "item"):
        return value.item()
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache a local SAIR evaluation JSONL sample.")
    parser.add_argument("--dataset", default=DATASET_NAME)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--split", default=DEFAULT_SPLIT)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.limit <= 0:
        raise ValueError("--limit must be greater than 0.")

    split_expr = f"{args.split}[:{args.limit}]"
    print(
        f"Loading HF dataset: {args.dataset} config={args.config} split={split_expr}",
        flush=True,
    )
    dataset = load_dataset(args.dataset, args.config, split=split_expr)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Writing {dataset.num_rows} examples to {output_path}", flush=True)

    with output_path.open("w", encoding="utf-8") as output_file:
        for index, example in enumerate(dataset, start=1):
            print(f"Caching example {index}/{dataset.num_rows}", flush=True)
            output_file.write(json.dumps(make_json_safe(example), ensure_ascii=False) + "\n")

    print(f"Done: {output_path}", flush=True)


if __name__ == "__main__":
    main()
