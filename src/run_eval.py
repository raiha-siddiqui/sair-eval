"""Run Gemini evaluation on the SAIR equational theories benchmark."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Iterable

from datasets import Dataset, load_dataset
from dotenv import load_dotenv
from google import genai
from google.genai import types


DATASET_NAME = "SAIRfoundation/equational-theories-benchmark"
DEFAULT_CONFIG = "cells"
DEFAULT_PROMPT_FILE = "prompts/final_sair_stage1_cheatsheet.md"
DEFAULT_OUTPUT = "results/eval_results.jsonl"
Example = dict[str, Any]
Examples = Dataset | list[Example]
LINE_VERDICT_RE = re.compile(
    r"""
    ^\s*
    (?:[-*]\s*)?
    (?:[`*_]+\s*)?
    VERDICT
    (?:\s*[`*_]+)?
    \s*[:：-]\s*
    (?:[`*_]+\s*)?
    (TRUE|FALSE)
    (?:\s*[`*_]+)?
    \s*[.!]?
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)
INLINE_VERDICT_RE = re.compile(
    r"\bVERDICT\b\s*[:：-]\s*(?:[`*_]+\s*)?(TRUE|FALSE)\b",
    re.IGNORECASE,
)


def parse_verdict(text: str) -> bool | None:
    """Extract a verdict while tolerating small markdown/spacing variations."""
    if not text:
        return None

    matches: list[bool] = []
    for line in text.splitlines():
        match = LINE_VERDICT_RE.match(line.strip())
        if match:
            matches.append(match.group(1).upper() == "TRUE")

    if not matches:
        matches = [match.group(1).upper() == "TRUE" for match in INLINE_VERDICT_RE.finditer(text)]

    unique_matches = set(matches)
    if len(unique_matches) != 1:
        return None
    return matches[0]


def parse_label(value: Any) -> bool:
    """Normalize common boolean label encodings."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in {0, 1}:
        return bool(value)
    if isinstance(value, float) and value in {0.0, 1.0}:
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized in {"TRUE", "YES", "1"}:
            return True
        if normalized in {"FALSE", "NO", "0"}:
            return False
    raise ValueError(f"Cannot parse label value as boolean: {value!r}")


def looks_like_equation(value: Any) -> bool:
    return isinstance(value, str) and "=" in value


def looks_like_label(value: Any) -> bool:
    try:
        parse_label(value)
        return True
    except ValueError:
        return False


def score_name(name: str, keywords: tuple[str, ...]) -> int:
    lowered = name.lower().replace("-", "_")
    return sum(5 for keyword in keywords if keyword in lowered)


def example_count(examples: Examples) -> int:
    if isinstance(examples, Dataset):
        return examples.num_rows
    return len(examples)


def example_columns(examples: Examples) -> list[str]:
    if isinstance(examples, Dataset):
        return list(examples.column_names)
    if not examples:
        raise ValueError("Input JSONL contains no examples.")
    return list(examples[0].keys())


def get_example(examples: Examples, index: int) -> Example:
    return dict(examples[index])


def iter_examples(examples: Examples) -> Iterable[Example]:
    for index in range(example_count(examples)):
        yield get_example(examples, index)


def limit_examples(examples: Examples, limit: int | None) -> Examples:
    if limit is None:
        return examples
    count = min(limit, example_count(examples))
    if isinstance(examples, Dataset):
        return examples.select(range(count))
    return examples[:count]


def load_jsonl(path: Path) -> list[Example]:
    rows: list[Example] = []
    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            value = json.loads(stripped)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object.")
            rows.append(value)
    return rows


def infer_columns(examples: Examples, sample_size: int = 25) -> tuple[str, str, str]:
    """Infer columns from data shape without baking in this dataset's final schema.

    Prefer setting SAIR_EQUATION1_FIELD, SAIR_EQUATION2_FIELD, and
    SAIR_LABEL_FIELD in .env after running check_dataset.py. This inference is
    only a convenience for obvious schemas.
    """
    columns = example_columns(examples)
    sample_count = min(sample_size, example_count(examples))
    samples = [get_example(examples, i) for i in range(sample_count)]

    equation_scores: list[tuple[int, str]] = []
    label_scores: list[tuple[int, str]] = []

    for column in columns:
        values = [sample.get(column) for sample in samples]
        equation_hits = sum(1 for value in values if looks_like_equation(value))
        label_hits = sum(1 for value in values if looks_like_label(value))

        if equation_hits:
            name_bonus = score_name(
                column,
                (
                    "equation",
                    "eq",
                    "law",
                    "premise",
                    "assumption",
                    "hypothesis",
                    "target",
                    "conclusion",
                    "consequent",
                ),
            )
            equation_scores.append((equation_hits * 10 + name_bonus, column))

        if label_hits:
            name_bonus = score_name(column, ("label", "answer", "verdict", "target", "gold"))
            label_scores.append((label_hits * 10 + name_bonus, column))

    equation_columns = [column for _, column in sorted(equation_scores, reverse=True)]
    label_columns = [column for _, column in sorted(label_scores, reverse=True)]

    if len(equation_columns) < 2 or not label_columns:
        raise ValueError(
            "Could not infer equation/label columns. Run src/check_dataset.py, then set "
            "SAIR_EQUATION1_FIELD, SAIR_EQUATION2_FIELD, and SAIR_LABEL_FIELD in .env."
        )

    first_keywords = ("equation1", "eq1", "law1", "premise", "assumption", "hypothesis", "antecedent")
    second_keywords = ("equation2", "eq2", "law2", "target", "conclusion", "consequent")

    equation1 = max(equation_columns, key=lambda name: score_name(name, first_keywords))
    remaining = [name for name in equation_columns if name != equation1]
    equation2 = max(remaining, key=lambda name: score_name(name, second_keywords))

    label_field = label_columns[0]
    return equation1, equation2, label_field


def resolve_columns(examples: Examples) -> tuple[str, str, str]:
    """Use .env overrides when present, otherwise infer from the loaded split."""
    override_names = (
        os.getenv("SAIR_EQUATION1_FIELD"),
        os.getenv("SAIR_EQUATION2_FIELD"),
        os.getenv("SAIR_LABEL_FIELD"),
    )
    if all(override_names):
        columns = example_columns(examples)
        missing = [name for name in override_names if name not in columns]
        if missing:
            raise ValueError(f"Configured field(s) not found in dataset columns: {missing}")
        return override_names  # type: ignore[return-value]

    if any(override_names):
        raise ValueError(
            "Set all three field overrides or none: SAIR_EQUATION1_FIELD, "
            "SAIR_EQUATION2_FIELD, SAIR_LABEL_FIELD."
        )

    return infer_columns(examples)


def load_environment() -> bool:
    """Load .env from the current working directory."""
    env_path = Path(".env")
    return load_dotenv(dotenv_path=env_path, override=False)


def resolve_api_key() -> tuple[str, str]:
    """Read and lightly validate the Gemini API key without printing it."""
    env_path = Path(".env")
    for variable_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        raw_value = os.getenv(variable_name)
        if raw_value is None:
            continue

        api_key = raw_value.strip().strip("\"'")
        if not api_key:
            continue
        if api_key in {"...", "YOUR_API_KEY", "your-api-key", "replace-me"}:
            raise ValueError(f"{variable_name} is still a placeholder.")
        if len(api_key) < 20:
            raise ValueError(f"{variable_name} is too short to be a valid Gemini API key.")

        return api_key, variable_name

    env_hint = ""
    if env_path.exists():
        env_hint = f" The local .env file exists but no non-empty key was loaded from it ({env_path.stat().st_size} bytes)."
    raise ValueError(
        "Set GEMINI_API_KEY or GOOGLE_API_KEY in your environment or .env file." + env_hint
    )


def is_api_key_error(error: Exception) -> bool:
    message = str(error)
    return "API_KEY_INVALID" in message or "API key not valid" in message


def call_gemini_with_retries(
    client: genai.Client,
    model: str,
    prompt: str,
    max_retries: int,
    retry_sleep_seconds: float,
    max_output_tokens: int,
) -> str:
    """Call Gemini, retrying transient API failures with a simple backoff."""
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    max_output_tokens=max_output_tokens,
                    thinking_config=types.ThinkingConfig(thinking_budget=0),
                ),
            )
            return response.text or ""
        except Exception as exc:  # The SDK can raise transport or API-specific errors.
            last_error = exc
            if is_api_key_error(exc):
                break
            if attempt == max_retries:
                break
            time.sleep(retry_sleep_seconds * attempt)
    raise RuntimeError(f"Gemini API call failed after {max_retries} attempts: {last_error}")


def build_prompt(template: str, equation1: str, equation2: str) -> str:
    return template.replace("{{ equation1 }}", equation1).replace("{{ equation2 }}", equation2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Gemini on the SAIR benchmark.")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--prompt-file", default=DEFAULT_PROMPT_FILE)
    parser.add_argument("--split", default="train")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--input-jsonl",
        default=None,
        help="Read evaluation examples from a local JSONL file instead of Hugging Face.",
    )
    parser.add_argument("--model", default=None, help="Gemini model ID, or set SAIR_MODEL in .env")
    parser.add_argument(
        "--debug-output",
        action="store_true",
        help="Print raw model output for each example to help diagnose parsing.",
    )
    args = parser.parse_args()

    print("Loading env", flush=True)
    env_loaded = load_environment()

    model = args.model or os.getenv("SAIR_MODEL")
    if not model:
        raise ValueError("Pass a Gemini model ID with --model, or set SAIR_MODEL in .env.")

    prompt_template = Path(args.prompt_file).read_text(encoding="utf-8")
    if args.input_jsonl:
        input_path = Path(args.input_jsonl)
        print(f"Loading local JSONL: {input_path}", flush=True)
        examples = load_jsonl(input_path)
    else:
        print(
            f"Loading HF dataset: {DATASET_NAME} config={args.config} split={args.split}",
            flush=True,
        )
        examples = load_dataset(DATASET_NAME, args.config, split=args.split)

    examples = limit_examples(examples, args.limit)
    equation1_field, equation2_field, label_field = resolve_columns(examples)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Initializing Gemini", flush=True)
    api_key, api_key_source = resolve_api_key()
    client = genai.Client(api_key=api_key)
    max_retries = int(os.getenv("SAIR_MAX_RETRIES", "3"))
    retry_sleep_seconds = float(os.getenv("SAIR_RETRY_SLEEP_SECONDS", "2"))
    request_sleep_seconds = float(os.getenv("SAIR_REQUEST_SLEEP_SECONDS", "1"))
    max_output_tokens = int(os.getenv("SAIR_MAX_OUTPUT_TOKENS", "64"))

    total = example_count(examples)
    parsed = 0
    failed_parses = 0
    correct = 0

    print(f"Dataset: {DATASET_NAME}")
    print(f"Config: {args.config}")
    print(f"Split: {args.split}")
    print(f"Input JSONL: {args.input_jsonl or '(none; using Hugging Face)'}")
    print(f"Model: {model}")
    print(f".env loaded: {env_loaded}")
    print(f"API key source: {api_key_source} (length={len(api_key)})")
    print(
        "Fields: "
        f"equation1={equation1_field!r}, equation2={equation2_field!r}, label={label_field!r}"
    )
    print(f"Writing results to: {output_path}")

    with output_path.open("w", encoding="utf-8") as output_file:
        for index, example in enumerate(iter_examples(examples)):
            print(f"Processing example {index + 1}/{total}", flush=True)
            equation1 = str(example[equation1_field])
            equation2 = str(example[equation2_field])
            label = parse_label(example[label_field])
            prompt = build_prompt(prompt_template, equation1, equation2)

            raw_output = ""
            prediction: bool | None = None
            api_error: str | None = None
            parse_error: str | None = None

            try:
                raw_output = call_gemini_with_retries(
                    client=client,
                    model=model,
                    prompt=prompt,
                    max_retries=max_retries,
                    retry_sleep_seconds=retry_sleep_seconds,
                    max_output_tokens=max_output_tokens,
                )
                prediction = parse_verdict(raw_output)
                if prediction is None:
                    parse_error = "Missing strict verdict line: VERDICT: TRUE or VERDICT: FALSE"
            except Exception as exc:
                if is_api_key_error(exc):
                    raise RuntimeError(
                        "Gemini rejected the configured API key. Update GEMINI_API_KEY in .env "
                        "or your shell environment before rerunning."
                    ) from exc
                api_error = str(exc)

            if prediction is None:
                failed_parses += 1
                is_correct = False
            else:
                parsed += 1
                is_correct = prediction == label
                if is_correct:
                    correct += 1

            result = {
                "index": index,
                "equation1": equation1,
                "equation2": equation2,
                "label": label,
                "prediction": prediction,
                "correct": is_correct if prediction is not None else None,
                "parsed": prediction is not None,
                "api_error": api_error,
                "parse_error": parse_error,
                "model_output": raw_output,
            }
            output_file.write(json.dumps(result, ensure_ascii=False) + "\n")

            if args.debug_output or parse_error:
                preview = " ".join(raw_output.split())
                print(
                    f"[{index}] label={label} prediction={prediction} parsed={prediction is not None} "
                    f"raw={preview[:300]!r}"
                )

            if index < total - 1 and request_sleep_seconds > 0:
                time.sleep(request_sleep_seconds)

    accuracy = correct / parsed if parsed else 0.0
    overall_accuracy = correct / total if total else 0.0
    parse_rate = parsed / total if total else 0.0
    print("\nSummary")
    print(f"Total examples: {total}")
    print(f"Parsed examples: {parsed}")
    print(f"Failed parses: {failed_parses}")
    print(f"Correct predictions: {correct}")
    print(f"Parse rate: {parse_rate:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Overall accuracy counting failed parses as wrong: {overall_accuracy:.4f}")


if __name__ == "__main__":
    main()
