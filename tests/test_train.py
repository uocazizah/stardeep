import copy

import torch

torch.set_num_threads(1)

from stardeep.dataset import build_examples, encode_classification
from stardeep.model import TinyTransformerLM
from stardeep.tokenizer import CharTokenizer
from stardeep.train import load_checkpoint, set_seed, train_model


def _tiny_setup():
    examples = build_examples()[:4]  # 2 safe, 2 unsafe
    tok = CharTokenizer.from_texts([e.code for e in examples])
    set_seed(0)
    model = TinyTransformerLM(vocab_size=tok.vocab_size)
    return examples, tok, model


def test_train_model_learns_and_does_not_mutate_examples(tmp_path):
    examples, tok, model = _tiny_setup()
    before = copy.deepcopy(examples)
    ckpt = tmp_path / "model.pt"

    result = train_model(
        model,
        tok,
        examples,
        examples,
        steps=80,
        batch_size=4,
        lr=1e-2,
        device="cpu",
        checkpoint_path=str(ckpt),
        seed=0,
        log_every=1000,
    )

    assert examples == before
    assert ckpt.exists()
    assert result["losses"][-1] < result["losses"][0]
    assert result["best_val_accuracy"] >= 0.75


def test_checkpoint_round_trip_produces_same_logits(tmp_path):
    examples, tok, model = _tiny_setup()
    ckpt = tmp_path / "model.pt"
    train_model(
        model,
        tok,
        examples,
        examples,
        steps=5,
        batch_size=4,
        device="cpu",
        checkpoint_path=str(ckpt),
        seed=0,
        log_every=1000,
    )
    loaded_model, loaded_tok = load_checkpoint(str(ckpt), device="cpu")
    assert loaded_tok.vocab == tok.vocab
    ids = torch.tensor([[tok.bos_id, tok.safe_id]], dtype=torch.long)
    loaded_model.eval()
    model.eval()
    with torch.no_grad():
        assert torch.allclose(loaded_model(ids), model(ids), atol=1e-6)


def test_train_model_handles_overlength_example(tmp_path):
    from stardeep.dataset import Example

    long_code = "x = 1\n" * 60
    examples = [
        Example(long_code, "safe", "long", 0),
        Example(long_code + "eval(s)", "unsafe", "long", 1),
    ]
    tok = CharTokenizer.from_texts([e.code for e in examples])
    model = TinyTransformerLM(vocab_size=tok.vocab_size, max_seq_len=32)
    ckpt = tmp_path / "long.pt"
    result = train_model(
        model,
        tok,
        examples,
        examples,
        steps=2,
        batch_size=2,
        device="cpu",
        checkpoint_path=str(ckpt),
        seed=0,
        log_every=1000,
    )
    assert ckpt.exists()
    assert result["steps"] == 2


def test_checkpoint_preserves_non_default_config(tmp_path):
    examples, tok, _ = _tiny_setup()
    model = TinyTransformerLM(
        vocab_size=tok.vocab_size,
        d_model=16,
        n_heads=2,
        n_layers=1,
        d_ff=32,
        dropout=0.0,
    )
    ckpt = tmp_path / "custom.pt"
    train_model(
        model,
        tok,
        examples,
        examples,
        steps=2,
        batch_size=2,
        device="cpu",
        checkpoint_path=str(ckpt),
        seed=0,
        log_every=1000,
    )
    loaded, _ = load_checkpoint(str(ckpt), device="cpu")
    assert loaded.d_model == 16
    assert loaded.n_heads == 2
    assert loaded.n_layers == 1
    assert loaded.d_ff == 32
    assert loaded.dropout == 0.0


def test_default_training_setup_under_budget():
    examples = build_examples()
    tok = CharTokenizer.from_texts([e.code for e in examples])
    model = TinyTransformerLM(vocab_size=tok.vocab_size)
    assert model.count_parameters() <= 50_000
    ids, target = encode_classification(tok, examples[0])
    assert target in {tok.safe_id, tok.unsafe_id}
