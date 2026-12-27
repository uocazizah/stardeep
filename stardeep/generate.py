"""Label-conditioned generation for the tiny code model."""

from __future__ import annotations

import torch

from .model import TinyTransformerLM
from .tokenizer import CharTokenizer


@torch.no_grad()
def generate_code(
    model: TinyTransformerLM,
    tokenizer: CharTokenizer,
    label: str = "safe",
    max_new_tokens: int = 120,
    temperature: float = 1.0,
    top_k: int = 0,
    seed: int | None = None,
) -> str:
    if label not in {"safe", "unsafe"}:
        raise ValueError(f"label must be 'safe' or 'unsafe', got {label!r}")
    if seed is not None:
        torch.manual_seed(seed)
    device = next(model.parameters()).device
    model.eval()
    label_id = tokenizer.safe_id if label == "safe" else tokenizer.unsafe_id
    ids = [tokenizer.bos_id, label_id]
    generated: list[int] = []

    for _ in range(max_new_tokens):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(x)[0, -1]
        if temperature <= 0:
            next_id = int(torch.argmax(logits).item())
        else:
            logits = logits / temperature
            if top_k and top_k > 0:
                k = min(top_k, logits.size(-1))
                values, indices = torch.topk(logits, k)
                logits = torch.full_like(logits, float("-inf"))
                logits[indices] = values
            probs = torch.softmax(logits, dim=-1)
            next_id = int(torch.multinomial(probs, 1).item())
        if next_id == tokenizer.eos_id:
            break
        generated.append(next_id)
        ids.append(next_id)

    return tokenizer.decode(generated, skip_special=True)
