# stardeep

A compact, from-scratch character-level Transformer for **code safety analysis and generation**. `stardeep` is designed as a transparent first language-model project: small enough to understand end to end, yet complete enough to cover tokenization, training, evaluation, checkpointing, and inference.

> **Status:** Research/educational prototype. Not a production security tool.

![stardeep design comparison](docs/assets/model-size-comparison.svg)

## Highlights

- **Tiny by design:** 49,600 trainable parameters on the built-in dataset vocabulary — under the 50,000-parameter budget.
- **Two tasks, one model:** shared weights perform both safe/unsafe classification and label-conditioned code generation.
- **No label leakage:** classification reads `<bos> <code> <eos>` and predicts the safety label as the next token; the answer never appears in the input.
- **Reproducible data:** deterministic paired safe/unsafe snippets across 10 common Python safety patterns.
- **Portable training:** runs on CPU out of the box and automatically uses CUDA when available.

## Safety Pattern Coverage

The dataset pairs safe and unsafe implementations across:

| Family | Safe example | Unsafe example |
|---|---|---|
| SQL injection | Parameterized query | String-built query |
| Secret handling | Environment lookup | Hardcoded secret |
| Dynamic evaluation | `int(...)` / `json.loads(...)` | `eval(...)` |
| Shell execution | Argument list | `shell=True` / `os.system` |
| Password hashing | SHA-256 / PBKDF2 | MD5 |
| Authentication | Explicit permission check | Missing auth |
| Path traversal | Validated/real path | Unsanitized path join |
| HTML escaping | `html.escape` / `jinja2.escape` | Raw string concatenation |
| Exception handling | Specific exception | Bare `except` |
| Authorization | Explicit permission check | `assert`-based auth |

## Architecture

```text
stardeep/
├── tokenizer.py   # Character-level tokenizer with special tokens
├── dataset.py     # Deterministic paired safe/unsafe dataset
├── model.py       # Decoder-only Transformer with tied LM head
├── train.py       # Joint training loop and checkpoint I/O
├── evaluate.py    # Classification metrics
├── generate.py    # Label-conditioned sampling
└── __main__.py    # Command-line interface
```

**Model configuration (default):**

| Parameter | Value |
|---|---|
| Architecture | Decoder-only Transformer |
| Layers | 3 |
| Model width | 40 |
| Attention heads | 4 |
| Feed-forward width | 80 |
| Context length | 160 tokens |
| Dropout | 0.1 |
| Trainable parameters (vocab 85) | 49,600 |
| Max parameter budget | 50,000 |

**Sequence formats:**

- **Generation:** `<bos> <safe|unsafe> <code> <eos>`
- **Classification:** `<bos> <code> <eos>` → next token predict `<safe>` or `<unsafe>`

## Installation

Requires Python 3.10+ and PyTorch.

```bash
pip install -r requirements.txt
```

## Quickstart

### Train

```bash
python3 -m stardeep train \
  --steps 600 \
  --batch-size 16 \
  --lr 0.003 \
  --device auto \
  --checkpoint checkpoints/model.pt \
  --seed 0
```

`--device auto` selects CUDA when available and falls back to CPU. The best validation checkpoint is saved to the configured path.

### Evaluate

```bash
python3 -m stardeep evaluate \
  --checkpoint checkpoints/model.pt \
  --device auto
```

Outputs accuracy and per-class recall for the safe/unsafe classifier.

### Generate

```bash
python3 -m stardeep generate \
  --checkpoint checkpoints/model.pt \
  --device auto \
  --label safe \
  --max-new-tokens 120 \
  --temperature 0.8 \
  --top-k 20 \
  --seed 0
```

Use `--label unsafe` to sample from the unsafe distribution.

### Export Dataset

```bash
python3 -m stardeep export-data --out data.jsonl
```

Writes one JSON object per line with keys `code`, `label`, `family`, and `pair_id`.

## Training Experiments on GitHub Actions

The `Training experiment` workflow (`.github/workflows/training.yml`) runs a
manual, CPU-only training job with configurable steps, batch size, learning
rate, and seed. Trigger it from the **Actions** tab or with the GitHub CLI:

```bash
gh workflow run training.yml -f steps=120 -f batch_size=16 -f lr=0.003 -f seed=0
```

The trained checkpoint is uploaded as a workflow artifact and kept for 14 days.

## Testing

```bash
python3 -m pytest -v
```

The suite covers tokenizer round-trips, dataset pairing and label isolation, parameter budget, causal masking, context truncation, checkpoint round-trips, overfit learning, generation limits, evaluation metrics, and CLI behavior.

## Training Details

- **Objective:** joint cross-entropy over generation and classification tasks, weighted equally at the task level.
- **Optimizer:** AdamW.
- **Data:** generated deterministically from paired templates; split by template pair so both variants stay in the same split.
- **Checkpoint contents:** model weights, tokenizer vocabulary, and full architecture configuration.

## Limitations

- Not a general-purpose code assistant and not a substitute for security review.
- Learns only the narrow safety patterns present in its dataset.
- Classification reports safe/unsafe pattern recognition, not formal verification.
- 49,600 parameters and a small character vocabulary limit generalization and open-ended text generation.
- No instruction tuning, chat format, or natural-language explanation capability.

## Responsible Use

Use this project for learning, experimentation, and research on small language models. Do not rely on its outputs to secure production systems. Always review generated code and security decisions with qualified humans and established tooling.

## License

No license has been declared yet. Add one before external distribution.
