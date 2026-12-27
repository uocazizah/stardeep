# Tiny Code + Safety Model — Design

Date: 2026-12-27
Status: proposed (awaiting user approval)

## Intent and why

Build a first, from-scratch AI model in Python to learn the full language-model
pipeline end to end: dataset -> tokenizer -> transformer -> training loop ->
evaluation -> sampling. The model is tiny (about 50,000 parameters), runs on a
CPU-only machine, and focuses narrowly on two jobs:

1. **Safety-aware behavior (A):** read a short Python snippet and say whether
   it is `safe` or `unsafe`.
2. **Safety-conscious generation (B):** generate short Python snippets that
   follow safe coding patterns (parameterized SQL, input validation, password
   hashing, auth checks, path-traversal prevention, secret handling,
   escaping).

The point is a real, trainable model that is understandable line by line — not
a general coding assistant.

## Goals

- A reproducible, CPU-trainable character-level Transformer implemented in
  PyTorch, with a total parameter count **<= 50,000** (target ~45,000).
- One shared model that does both classification and conditioned generation.
- A small, curated, reproducible dataset of paired safe/unsafe Python snippets
  covering common safety patterns.
- A training run that completes in minutes on the target machine and reports
  loss and validation accuracy.
- A CLI to train, evaluate, and generate samples.
- Tests covering tokenizer round-trip, parameter budget, tensor shapes, and a
  small-batch overfit check.

## Non-goals

- Not a general-purpose coding model or a usable security scanner.
- No external datasets, no GPU training, no large pretrained weights.
- No RLHF, no instruction tuning, no long-context code understanding.
- Not a guarantee of secure code; the model only learns patterns present in
  its tiny dataset.

## Anti-goals

- Do not imply the model is a real safety tool.
- Do not grow the parameter count past 50,000.
- Do not hardcode evaluation answers into the classifier (no label leakage).

## Constraints

- Machine: CPU only, ~3.6 GB RAM, Python 3.14, PyTorch 2.16 CPU wheel.
- Repository currently empty. Code lives in `stardeep/`.
- Deterministic training seed for reproducibility.
- **Training happens on another machine (future).** On this machine we build
  the code and run the test suite only; we do not run the full training CLI
  here. The training entry point must therefore be portable (CPU/GPU,
  configurable paths, no machine-specific assumptions) so it can be copied or
  cloned and run elsewhere later. (Optional/forward-looking requirement.)

## Approaches considered

1. **Tiny decoder-only Transformer (chosen).** The real modern LLM
   architecture at toy scale. Supports both classification and generation via
   one shared set of weights. More code than an RNN, but teaches tokenization,
   attention, masking, and sampling.
2. **Tiny character RNN (GRU/LSTM).** Simpler to debug, weaker generation, and
   less representative of current models.
3. **MLP/bigram classifier.** Easiest, but cannot generate code, so it misses
   goal B.

The user chose approach 1 and agreed to install PyTorch CPU.

## Design

### Repository layout

```
stardeep/
  __init__.py
  tokenizer.py     # char-level tokenizer
  dataset.py       # dataset builder / loader (template-generated pairs)
  model.py         # TinyTransformerLM
  train.py         # joint training loop + CLI
  evaluate.py      # accuracy, per-class recall, sample output
  generate.py      # conditioned sampling CLI
  __main__.py      # `python -m stardeep ...` entry point
tests/
  test_tokenizer.py
  test_model.py
  test_dataset.py
scripts/           # optional helper scripts
docs/superpowers/specs/
README.md
requirements.txt
```

### Tokenizer

- Character-level vocabulary built from the dataset plus special tokens:
  `<pad>`, `<bos>`, `<eos>`, `<safe>`, `<unsafe>`.
- Maps each character to an integer id; supports `encode`, `decode`, and
  serialization of the vocabulary with the checkpoint.

### Sequence format (single model, two tasks)

- **Generation training example:** `<bos> <label> <code> <eos>`, where
  `<label>` is `<safe>` or `<unsafe>`. The model learns next-token prediction.
  At inference, prompt with `<bos> <safe> ` and sample until `<eos>`.
- **Classification example:** `<bos> <code> <eos>`. The label is *not* in the
  input. The training target is the next token after `<eos>`, so the shared
  LM head produces a probability over `<safe>`/`<unsafe>`. This avoids label
  leakage because the answer token never appears in the input context.
- **Loss:** cross-entropy with `ignore_index` masking. Generation examples
  train on all code tokens; classification examples train only on the final
  label position. A batch mixes both example types.
- No separate classifier parameters are needed; reusing the LM head keeps the
  budget under 50k.

### Model

- Decoder-only Transformer: token embedding, learned positional embedding,
  `n_layers` blocks of causal multi-head self-attention + feed-forward, final
  LayerNorm, LM head tied to the token embedding.
- Initial configuration target: `d_model=40`, `n_heads=4`, `n_layers=3`,
  `d_ff=80`, `max_seq_len=160`, vocabulary ~90 chars. Exact count verified in
  a test to be `<= 50,000`.
- Dropout small (0.1) for regularization on the tiny dataset.

### Dataset

- `dataset.py` deterministically generates **paired** snippets from a library
  of templates: each template yields one safe and one unsafe variant in the
  same pattern family.
- Pattern families: SQL injection vs parameterized query; hardcoded secret vs
  environment lookup; `eval` vs safe parsing; `shell=True` vs argument list;
  MD5 vs `hashlib` strong hash; missing auth check vs auth check; unsanitized
  file path join vs validated path; missing HTML escaping vs escaped output;
  bare `except` vs specific handling; `assert`-based auth vs explicit check.
- Each snippet is short (a few lines, fits comfortably under 160 chars) with
  matching labels. Split train/validation by template instance, not by family,
  so both splits contain all pattern families; optionally hold out a family
  for a generalization note.
- Dataset is generated in code (no external downloads) and can also be
  exported to JSONL for inspection.

### Training

- Optimizer: AdamW, small learning rate (~3e-3), batch size ~32, a few hundred
  to ~1,000 steps depending on convergence; seed fixed.
- Validation evaluation every N steps (classification accuracy + loss).
- Saves best checkpoint to `checkpoints/model.pt` including weights and
  vocabulary (paths configurable via CLI flags).
- Joint loss weights generation and classification losses equally by default
  (configurable flag).
- Device selection is automatic (`cuda` if available, else CPU) with an
  override flag, so the same command works on the future training machine.
- The full training CLI is **not** run on this machine; only the automated
  tests run here. The small-batch overfit test remains as a fast test-only
  check that the training loop learns.

### Evaluation and generation

- `evaluate.py`: validation accuracy, safe/unsafe recall, confusion counts,
  parameter count, plus a few generated samples and their decoded text.
- `generate.py`: prompt `<bos> <safe> ` (and optionally `<unsafe>`),
  temperature/top-k sampling, stop at `<eos>`, print result.

### Testing

- Tokenizer encodes/decodes round-trip on sample snippets.
- Model forward pass returns logits of expected shape.
- Parameter count is <= 50,000.
- Dataset pairs are balanced and non-empty; labels valid.
- Short overfit run on a handful of examples reaches high training accuracy
  (fast, seed-fixed) to prove the training loop learns.

### CLI

- `python -m stardeep train`
- `python -m stardeep evaluate`
- `python -m stardeep generate --label safe --prompt "..."`
- `python -m stardeep export-data`

### Dependencies

- `torch` (CPU), `pytest` for tests. Nothing else required.

## What is left to the builder

- Fill in concrete template snippets and tune the exact model dimensions to hit
  ~45k parameters.
- Choose exact training steps/learning rate based on observed convergence.
- Implement and run the tests; report final parameter count.
- Leave the full training/evaluation/generation run for the future training
  machine; document the exact commands in the README instead of running them
  here.
