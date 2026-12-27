# Tiny Code + Safety Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a from-scratch ~45k-parameter char-level Transformer in PyTorch that classifies short Python snippets as safe/unsafe and generates safe Python snippets, ready to train on another machine.

**Architecture:** One decoder-only Transformer with a tied LM head handles both tasks. Generation examples use `<bos> <label> <code> <eos>`; classification examples use `<bos> <code> <eos>` and predict the label as the next token, avoiding label leakage. A deterministic template generator makes paired safe/unsafe snippets.

**Tech Stack:** Python 3.14, PyTorch 2.16 (CPU), pytest.

**Spec:** `docs/superpowers/specs/2026-12-27-tiny-code-safety-model-design.md`

## Global Constraints

- Total model parameters must be `<= 50,000` (asserted in tests).
- Character-level vocabulary; special tokens `<pad>`, `<bos>`, `<eos>`, `<safe>`, `<unsafe>`.
- Training runs on another machine: **do not run the full training CLI on this machine**; run only the test suite here.
- Device auto-selects `cuda` if available else `cpu`, overridable with `--device`.
- Checkpoint and data paths configurable via CLI flags.
- Deterministic seed default `0`.
- Model defaults: `d_model=40`, `n_heads=4`, `n_layers=3`, `d_ff=80`, `max_seq_len=160`, `dropout=0.1`.

## Review Focus

- Unknown/empty input: encoding an unseen character or empty code should not crash the tokenizer or model.
- Generation must stop at `<eos>` and never exceed `max_new_tokens`; prompt without a closing angle bracket/label must still work.
- Classification should not see the label token (leakage check) and should handle code shorter than `max_seq_len`.
- Checkpoint round-trip: saved vocabulary and weights reload and produce identical logits.
- Over-length sequences: sequences longer than `max_seq_len` must be handled (truncated) rather than crashing positional embeddings.
- CLI paths: train/evaluate/generate must honor custom checkpoint paths and `--device`.

---

### Task 1: Project scaffolding + character tokenizer

**Files:**
- Create: `stardeep/__init__.py`, `stardeep/tokenizer.py`, `requirements.txt`, `tests/test_tokenizer.py`

**Interfaces:**
- Produces `CharTokenizer`:
  - `SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<safe>", "<unsafe>"]`
  - `CharTokenizer(vocab: list[str])`, `CharTokenizer.from_texts(texts: list[str]) -> CharTokenizer`
  - `.vocab_size: int`, `.pad_id`, `.bos_id`, `.eos_id`, `.safe_id`, `.unsafe_id`
  - `.encode(text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]`
  - `.decode(ids: list[int], skip_special: bool = True) -> str`
  - `.to_dict() -> dict`, `CharTokenizer.from_dict(data: dict) -> CharTokenizer`

- [ ] **Step 1: Write failing tests** in `tests/test_tokenizer.py`:
  - round-trip `decode(encode("x = 1\n")) == "x = 1\n"`.
  - `from_texts(["print(1)"])` includes specials and all chars; ids are unique.
  - unknown char encodes to `pad_id` (never raises); empty string gives `[]` (or only requested specials).
  - `to_dict()`/`from_dict()` round-trip preserves encode output.
- [ ] **Step 2: Run `pytest tests/test_tokenizer.py -v`** — expect import failure.
- [ ] **Step 3: Implement** `stardeep/tokenizer.py` and `requirements.txt` (`torch`, `pytest`). Sort characters for deterministic vocab; specials first.
- [ ] **Step 4: Run tests** — expect PASS.
- [ ] **Step 5: Commit** with message `add char tokenizer`.

---

### Task 2: Paired safe/unsafe dataset

**Files:**
- Create: `stardeep/dataset.py`, `tests/test_dataset.py`

**Interfaces:**
- `@dataclass(frozen=True) class Example: code: str; label: str; family: str; pair_id: int`
- `build_examples() -> list[Example]` — deterministic; >= 10 families, each with paired safe and unsafe snippets covering: SQL parameterization, secret handling, `eval`, `shell=True`, MD5 vs strong hash, auth check, path traversal, HTML escaping, bare `except`, `assert` auth. All snippets <= 150 chars, no trailing newline.
- `split_examples(examples: list[Example], val_ratio: float = 0.2) -> tuple[list[Example], list[Example]]` — splits by `pair_id` so both variants stay together; both splits contain both labels.
- `encode_generation(tokenizer, ex: Example) -> list[int]` — `<bos> <label> <code> <eos>`.
- `encode_classification(tokenizer, ex: Example) -> tuple[list[int], int]` — input `<bos> <code> <eos>`, target = `safe_id` or `unsafe_id`.
- `collate_batch(sequences: list[tuple[list[int], list[int]]], pad_id: int) -> tuple[Tensor, Tensor]` where input/target are same-length next-token shifted tensors, with `-100` ignored where target is padding or not a supervised position. For `encode_generation`, all positions after `<bos>` are supervised; for `encode_classification`, only the final predicted label position is supervised.

- [ ] **Step 1: Write failing tests** in `tests/test_dataset.py`:
  - `build_examples()` deterministic (`build_examples() == build_examples()`), balanced safe/unsafe counts, every family has both labels, all `len(code) <= 150`.
  - split has no shared `pair_id`; both splits have safe and unsafe examples.
  - classification input contains no label token; target is in `{safe_id, unsafe_id}`.
  - `collate_batch` masks padding and classification-example non-target positions with `-100`, and generation examples are fully supervised after `<bos>`.
- [ ] **Step 2: Run `pytest tests/test_dataset.py -v`** — expect failure.
- [ ] **Step 3: Implement** `stardeep/dataset.py` with explicit template snippet pairs.
- [ ] **Step 4: Run tests** — expect PASS.
- [ ] **Step 5: Commit** with message `add paired safe/unsafe dataset`.

---

### Task 3: Tiny Transformer model

**Files:**
- Create: `stardeep/model.py`, `tests/test_model.py`

**Interfaces:**
- `class TinyTransformerLM(nn.Module)`:
  - `__init__(self, vocab_size: int, d_model: int = 40, n_heads: int = 4, n_layers: int = 3, d_ff: int = 80, max_seq_len: int = 160, dropout: float = 0.1)`
  - `forward(self, input_ids: Tensor) -> Tensor` returning logits `[B, T, vocab_size]`; sequences longer than `max_seq_len` are truncated to the last `max_seq_len` tokens.
  - `count_parameters(self) -> int` (trainable params only).
  - Tied token embedding / LM head, causal mask, LayerNorm, GELU FFN.

- [ ] **Step 1: Write failing tests** in `tests/test_model.py`:
  - with `vocab_size=95`, logits shape `[2, 12, 95]`.
  - `count_parameters() <= 50_000` for the default config and a realistic vocab size.
  - input of length `> max_seq_len` returns logits with `T == max_seq_len`.
  - causal check: changing a later token does not change earlier-position logits.
  - state dict save/load produces identical logits (with `torch.no_grad`).
- [ ] **Step 2: Run `pytest tests/test_model.py -v`** — expect failure.
- [ ] **Step 3: Implement** `stardeep/model.py`.
- [ ] **Step 4: Run tests** — expect PASS.
- [ ] **Step 5: Commit** with message `add tiny transformer with tied head`.

---

### Task 4: Training loop, checkpoint, and tests

**Files:**
- Create: `stardeep/train.py`, `tests/test_train.py`

**Interfaces:**
- `set_seed(seed: int = 0) -> None`
- `train_model(model, tokenizer, train_examples, val_examples, steps: int = 600, batch_size: int = 16, lr: float = 3e-3, device: str = "cpu", checkpoint_path: str = "checkpoints/model.pt", seed: int = 0, log_every: int = 50) -> dict` — mixes generation + classification losses, validation accuracy, saves best checkpoint containing `{"model_state": ..., "tokenizer": ..., "config": ...}` with `torch.save`.
- `load_checkpoint(path: str, device: str = "cpu") -> tuple[TinyTransformerLM, CharTokenizer]`
- `main(argv: list[str] | None = None) -> None` for CLI; `--steps`, `--batch-size`, `--lr`, `--device`, `--checkpoint`, `--seed`, `--val-ratio`.
- Do **not** run full training here.

- [ ] **Step 1: Write failing tests** in `tests/test_train.py`:
  - `train_model` on 4 examples for ~40 steps reduces loss / reaches >= 75% train classification accuracy (CPU, fast).
  - checkpoint file saves and `load_checkpoint` restores model + tokenizer; identical logits on a sample input.
  - training does not modify the input examples and accepts `device="cpu"`.
- [ ] **Step 2: Run `pytest tests/test_train.py -v`** — expect failure.
- [ ] **Step 3: Implement** `stardeep/train.py`.
- [ ] **Step 4: Run tests** — expect PASS.
- [ ] **Step 5: Commit** with message `add training loop and checkpoints`.

---

### Task 5: Evaluation, generation, CLI, README

**Files:**
- Create: `stardeep/evaluate.py`, `stardeep/generate.py`, `stardeep/__main__.py`, `stardeep/__init__.py` (exports if needed), `README.md`, `tests/test_inference.py`

**Interfaces:**
- `evaluate_classification(model, tokenizer, examples, device="cpu") -> dict` with `accuracy`, `safe_recall`, `unsafe_recall`, `count`.
- `generate_code(model, tokenizer, label: str = "safe", max_new_tokens: int = 120, temperature: float = 1.0, top_k: int = 0, seed: int | None = None) -> str` — starts from `<bos> <label> ` tokens, stops at `<eos>`, never exceeds `max_new_tokens`, handles `label` invalid by raising `ValueError`.
- `python -m stardeep {train,evaluate,generate,export-data}` with flags `--checkpoint`, `--device`, `--label`, `--max-new-tokens`, `--temperature`, `--top-k`, `--seed`, `--out`; `export-data --out data.jsonl` writes examples.
- README documents setup, test command, and the exact commands to run later on the training machine.

- [ ] **Step 1: Write failing tests** in `tests/test_inference.py`:
  - generation returns a string, never contains `<eos>`, and completes within max length using a tiny untrained model (stub or freshly initialized).
  - invalid label raises `ValueError`.
  - evaluate on a tiny set returns keys and values in `[0, 1]`.
  - `python -m stardeep --help` exits 0 and lists subcommands; `export-data --out <tmp>` writes one JSON object per line with keys `code`, `label`, `family`, `pair_id`.
- [ ] **Step 2: Run `pytest tests/test_inference.py -v`** — expect failure.
- [ ] **Step 3: Implement** evaluation, generation, CLI, README.
- [ ] **Step 4: Run full test suite `pytest -v`** — expect ALL PASS.
- [ ] **Step 5: Commit** with message `add CLI, evaluation, generation and README`.

---

## Final verification

- [ ] Run `pytest -v` and record the passing count.
- [ ] Do not run the training CLI on this machine.
- [ ] Report parameter count, test results, and the README commands for the training machine.
