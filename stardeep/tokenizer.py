"""Character-level tokenizer with special tokens."""

from __future__ import annotations

from typing import Iterable

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<safe>", "<unsafe>"]


class CharTokenizer:
    def __init__(self, vocab: list[str]):
        self.vocab = list(vocab)
        self._stoi = {token: i for i, token in enumerate(self.vocab)}
        self._special = set(SPECIAL_TOKENS)

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> "CharTokenizer":
        chars = sorted({ch for text in texts for ch in text})
        return cls(SPECIAL_TOKENS + chars)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_id(self) -> int:
        return self._stoi["<pad>"]

    @property
    def bos_id(self) -> int:
        return self._stoi["<bos>"]

    @property
    def eos_id(self) -> int:
        return self._stoi["<eos>"]

    @property
    def safe_id(self) -> int:
        return self._stoi["<safe>"]

    @property
    def unsafe_id(self) -> int:
        return self._stoi["<unsafe>"]

    def encode(
        self, text: str, add_bos: bool = False, add_eos: bool = False
    ) -> list[int]:
        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        ids.extend(self._stoi.get(ch, self.pad_id) for ch in text)
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        out: list[str] = []
        for i in ids:
            token = self.vocab[int(i)]
            if skip_special and token in self._special:
                continue
            out.append(token)
        return "".join(out)

    def to_dict(self) -> dict:
        return {"vocab": self.vocab}

    @classmethod
    def from_dict(cls, data: dict) -> "CharTokenizer":
        return cls(data["vocab"])
