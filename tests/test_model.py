import copy

import torch

from stardeep.model import TinyTransformerLM


def _model(**overrides):
    cfg = dict(vocab_size=95)
    cfg.update(overrides)
    return TinyTransformerLM(**cfg)


def test_logits_shape():
    model = _model()
    ids = torch.randint(0, 95, (2, 12))
    logits = model(ids)
    assert logits.shape == (2, 12, 95)


def test_parameter_count_under_budget():
    model = _model()
    assert model.count_parameters() <= 50_000


def test_sequences_longer_than_context_are_truncated():
    model = _model(max_seq_len=16)
    ids = torch.randint(0, 95, (1, 30))
    logits = model(ids)
    assert logits.shape == (1, 16, 95)


def test_causality_future_tokens_do_not_change_past_logits():
    model = _model().eval()
    ids = torch.randint(0, 95, (1, 8))
    changed = ids.clone()
    changed[0, 5:] = (changed[0, 5:] + 1) % 95
    with torch.no_grad():
        a = model(ids)
        b = model(changed)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6)


def test_state_dict_round_trip_produces_same_logits():
    model = _model().eval()
    clone = _model().eval()
    clone.load_state_dict(copy.deepcopy(model.state_dict()))
    ids = torch.randint(0, 95, (1, 10))
    with torch.no_grad():
        assert torch.allclose(model(ids), clone(ids))
