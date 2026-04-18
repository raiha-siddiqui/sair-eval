## SAIR evaluation

This project evaluates Gemini on the Hugging Face dataset
`SAIRfoundation/equational-theories-benchmark` using the prompt template in
`prompts/final_sair_stage1_cheatsheet.md`.

Install dependencies:

```bash
uv sync
```

First inspect the dataset schema:

```bash
uv run python src/check_dataset.py --config cells
```

After confirming the split and columns, create `.env` from `.env.example` and
set your Gemini API key, model ID, and dataset field names:

```bash
GEMINI_API_KEY=...
SAIR_MODEL=gemini-flash-latest
SAIR_EQUATION1_FIELD=equation1
SAIR_EQUATION2_FIELD=equation2
SAIR_LABEL_FIELD=answer
```

Run a small evaluation:

```bash
uv run python src/cache_eval_sample.py \
  --limit 100 \
  --output data/cells_train_sample.jsonl
```

```bash
uv run python src/run_eval.py \
  --config cells \
  --prompt-file prompts/final_sair_stage1_cheatsheet.md \
  --split train \
  --limit 5 \
  --output results/eval_results.jsonl \
  --input-jsonl data/cells_train_sample.jsonl \
  --model gemini-flash-latest
```

The evaluator writes one JSON object per example and prints total examples,
parsed examples, failed parses, correct predictions, parse rate, parsed accuracy,
and overall accuracy.
