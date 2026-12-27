import torch

from stardeep.dataset import (
    build_examples,
    collate_batch,
    encode_classification,
    encode_generation,
    split_examples,
)
from stardeep.tokenizer import CharTokenizer


def _tokenizer(examples):
    return CharTokenizer.from_texts([e.code for e in examples])


def test_build_examples_is_deterministic_balanced_and_short():
    examples = build_examples()
    assert examples == build_examples()
    labels = [e.label for e in examples]
    assert labels.count("safe") == labels.count("unsafe")
    families = {e.family for e in examples}
    assert len(families) >= 10
    for family in families:
        fam_labels = {e.label for e in examples if e.family == family}
        assert fam_labels == {"safe", "unsafe"}
    assert all(len(e.code) <= 150 for e in examples)
    assert all(not e.code.endswith("\n") for e in examples)


def test_split_keeps_pairs_together_and_both_splits_balanced():
    examples = build_examples()
    train, val = split_examples(examples, val_ratio=0.2)
    assert train and val
    assert not ({e.pair_id for e in train} & {e.pair_id for e in val})
    assert {e.label for e in train} == {"safe", "unsafe"}
    assert {e.label for e in val} == {"safe", "unsafe"}


def test_classification_input_never_contains_label_token():
    examples = build_examples()
    tok = _tokenizer(examples)
    for ex in examples[:20]:
        ids, target = encode_classification(tok, ex)
        assert tok.safe_id not in ids
        assert tok.unsafe_id not in ids
        assert target in {tok.safe_id, tok.unsafe_id}
        assert ids == [tok.bos_id] + tok.encode(ex.code) + [tok.eos_id]


def test_generation_sequence_starts_with_label_token():
    examples = build_examples()
    tok = _tokenizer(examples)
    ex = examples[0]
    ids = encode_generation(tok, ex)
    expected_label = tok.safe_id if ex.label == "safe" else tok.unsafe_id
    assert ids[:3] == [tok.bos_id, expected_label, tok.encode(ex.code)[0]]
    assert ids[-1] == tok.eos_id


def test_collate_pads_and_masks_correctly():
    examples = build_examples()
    tok = _tokenizer(examples)
    ex = examples[0]
    gen_seq = encode_generation(tok, ex)
    gen_in, gen_tgt = gen_seq[:-1], gen_seq[1:]

    cls_in, label_id = encode_classification(tok, ex)
    cls_tgt = [-100] * len(cls_in)
    cls_tgt[-1] = label_id

    inputs, targets = collate_batch(
        [(gen_in, gen_tgt), (cls_in, cls_tgt)], pad_id=tok.pad_id
    )
    assert inputs.shape == targets.shape
    assert inputs.shape[0] == 2
    assert inputs.shape[1] == max(len(gen_in), len(cls_in))

    # Generation row is fully supervised (no -100 until padding).
    n_gen = len(gen_in)
    assert torch.all(targets[0, :n_gen] != -100)
    if n_gen < inputs.shape[1]:
        assert torch.all(targets[0, n_gen:] == -100)
        assert torch.all(inputs[0, n_gen:] == tok.pad_id)

    # Classification row only supervises the last position.
    n_cls = len(cls_in)
    assert torch.all(targets[1, : n_cls - 1] == -100)
    assert targets[1, n_cls - 1] == label_id
    if n_cls < inputs.shape[1]:
        assert torch.all(targets[1, n_cls:] == -100)
