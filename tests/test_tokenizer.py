from stardeep.tokenizer import CharTokenizer, SPECIAL_TOKENS


def test_round_trip_preserves_text():
    tok = CharTokenizer.from_texts(["x = 1\n"])
    ids = tok.encode("x = 1\n")
    assert tok.decode(ids) == "x = 1\n"


def test_from_texts_includes_specials_and_chars_with_unique_ids():
    tok = CharTokenizer.from_texts(["print(1)"])
    assert tok.vocab[: len(SPECIAL_TOKENS)] == SPECIAL_TOKENS
    for ch in "print(1":
        assert ch in tok.vocab
    assert len(set(tok.encode("print(1)"))) == len("print(1)")


def test_unknown_char_maps_to_pad_and_empty_is_empty():
    tok = CharTokenizer.from_texts(["abc"])
    ids = tok.encode("a?b")
    assert ids == [tok.encode("a")[0], tok.pad_id, tok.encode("b")[0]]
    assert tok.encode("") == []


def test_special_tokens_added_on_request():
    tok = CharTokenizer.from_texts(["abc"])
    assert tok.encode("a", add_bos=True, add_eos=True) == [
        tok.bos_id,
        tok.encode("a")[0],
        tok.eos_id,
    ]


def test_to_dict_from_dict_round_trip():
    tok = CharTokenizer.from_texts(["x = 1\nprint(x)"])
    restored = CharTokenizer.from_dict(tok.to_dict())
    assert restored.vocab == tok.vocab
    assert restored.encode("x = 1\nprint(x)") == tok.encode("x = 1\nprint(x)")
