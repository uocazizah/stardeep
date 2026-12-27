"""Classification evaluation metric reporting."""

from __future__ import annotations

import torch

from .dataset import Example, encode_classification
from .model import TinyTransformerLM
from .tokenizer import CharTokenizer


@torch.no_grad()
def evaluate_classification(
    model: TinyTransformerLM,
    tokenizer: CharTokenizer,
    examples: list[Example],
    device: str = "cpu",
) -> dict:
    model.to(device)
    model.eval()
    counts = {"safe": [0, 0], "unsafe": [0, 0]}  # [correct, total]
    for ex in examples:
        ids, target = encode_classification(tokenizer, ex)
        logits = model(torch.tensor([ids], dtype=torch.long, device=device))[0, -1]
        pred_safe = logits[tokenizer.safe_id] >= logits[tokenizer.unsafe_id]
        true_safe = target == tokenizer.safe_id
        counts[ex.label][1] += 1
        if bool(pred_safe) == bool(true_safe):
            counts[ex.label][0] += 1

    total = sum(c[1] for c in counts.values())
    correct = sum(c[0] for c in counts.values())
    return {
        "accuracy": correct / total if total else 0.0,
        "safe_recall": counts["safe"][0] / counts["safe"][1]
        if counts["safe"][1]
        else 0.0,
        "unsafe_recall": counts["unsafe"][0] / counts["unsafe"][1]
        if counts["unsafe"][1]
        else 0.0,
        "count": total,
    }
