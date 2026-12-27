import json
import subprocess
import sys

import pytest

from stardeep.dataset import build_examples
from stardeep.evaluate import evaluate_classification
from stardeep.generate import generate_code
from stardeep.model import TinyTransformerLM
from stardeep.tokenizer import CharTokenizer


def _setup():
    examples = build_examples()[:4]
    tok = CharTokenizer.from_texts([e.code for e in examples])
    model = TinyTransformerLM(vocab_size=tok.vocab_size)
    return examples, tok, model


def test_generation_respects_max_length_and_hides_eos():
    _, tok, model = _setup()
    out = generate_code(model, tok, label="safe", max_new_tokens=5, seed=0)
    assert isinstance(out, str)
    assert "<eos>" not in out
    assert len(out) <= 5


def test_generation_rejects_invalid_label():
    _, tok, model = _setup()
    with pytest.raises(ValueError):
        generate_code(model, tok, label="dangerous")


def test_evaluate_returns_expected_keys_and_ranges():
    examples, tok, model = _setup()
    result = evaluate_classification(model, tok, examples)
    assert set(result) >= {"accuracy", "safe_recall", "unsafe_recall", "count"}
    assert result["count"] == len(examples)
    for key in ("accuracy", "safe_recall", "unsafe_recall"):
        assert 0.0 <= result[key] <= 1.0


def test_cli_help_lists_subcommands():
    proc = subprocess.run(
        [sys.executable, "-m", "stardeep", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for name in ("train", "evaluate", "generate", "export-data"):
        assert name in proc.stdout


def test_export_data_writes_jsonl(tmp_path):
    out = tmp_path / "data.jsonl"
    proc = subprocess.run(
        [sys.executable, "-m", "stardeep", "export-data", "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines
    assert set(lines[0]) == {"code", "label", "family", "pair_id"}
