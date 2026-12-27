# stardeep — tiny code + safety model

A from-scratch, ~49.6k-parameter character-level Transformer in PyTorch that
classifies short Python snippets as `safe` / `unsafe` and generates short
snippets. Built as a first end-to-end language-model project, not a real
security tool.

## Layout

- `stardeep/tokenizer.py` — char tokenizer with special tokens
- `stardeep/dataset.py` — deterministic paired safe/unsafe snippets (10 families)
- `stardeep/model.py` — tiny decoder-only Transformer with tied LM head
- `stardeep/train.py` — joint training loop + checkpoint I/O
- `stardeep/evaluate.py` — classification metrics
- `stardeep/generate.py` — label-conditioned generation
- `stardeep/__main__.py` — CLI

## Setup

```bash
pip install -r requirements.txt
```

(On this CPU-only machine, `pip install --user --break-system-packages` was
used because `python3-venv` was unavailable.)

## Tests (run on this machine)

```bash
python3 -m pytest -v
```

This runs the test suite only. Per project constraint, the full training CLI is
**not** run on this machine.

## On the training machine

Run from the repo root after installing requirements:

```bash
# train (auto-uses CUDA if available; saves best checkpoint)
python3 -m stardeep train \
  --steps 600 --batch-size 16 --lr 0.003 \
  --device auto --checkpoint checkpoints/model.pt --seed 0

# evaluate on the validation split
python3 -m stardeep evaluate \
  --checkpoint checkpoints/model.pt --device auto

# generate safe code
python3 -m stardeep generate \
  --checkpoint checkpoints/model.pt --device auto \
  --label safe --max-new-tokens 120 --temperature 0.8 --top-k 20 --seed 0

# export dataset for inspection
python3 -m stardeep export-data --out data.jsonl
```

## Notes

- Model budget is capped at 50,000 parameters (`tests/test_model.py`).
- Classification uses `<bos> <code> <eos>` and predicts the label as the next
  token, so the label never leaks into the input.
- Generation is conditioned on `<bos> <safe|unsafe> ...`.
