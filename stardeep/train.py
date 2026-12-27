"""Training loop and checkpoint I/O."""

from __future__ import annotations

import argparse
import os
import random

import torch
import torch.nn.functional as F

from .dataset import (
    Example,
    build_examples,
    collate_batch,
    encode_classification,
    encode_generation,
    split_examples,
)
from .model import TinyTransformerLM
from .tokenizer import CharTokenizer


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _build_pairs(
    tokenizer: CharTokenizer, examples: list[Example]
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    gen_pairs: list[tuple[list[int], list[int]]] = []
    cls_pairs: list[tuple[list[int], list[int]]] = []
    for ex in examples:
        seq = encode_generation(tokenizer, ex)
        gen_pairs.append((seq[:-1], seq[1:]))
        ids, target = encode_classification(tokenizer, ex)
        cls_target = [-100] * (len(ids) - 1) + [target]
        cls_pairs.append((ids, cls_target))
    return gen_pairs, cls_pairs


@torch.no_grad()
def classification_accuracy(
    model: TinyTransformerLM,
    tokenizer: CharTokenizer,
    examples: list[Example],
    device: str = "cpu",
) -> float:
    if not examples:
        return 0.0
    model.eval()
    correct = 0
    for ex in examples:
        ids, target = encode_classification(tokenizer, ex)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(x)[0, -1]
        pred = logits[tokenizer.safe_id] >= logits[tokenizer.unsafe_id]
        want_safe = target == tokenizer.safe_id
        correct += int(bool(pred) == bool(want_safe))
    return correct / len(examples)


def _save_checkpoint(
    path: str,
    model: TinyTransformerLM,
    tokenizer: CharTokenizer,
) -> None:
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "tokenizer": tokenizer.to_dict(),
        "config": {
            "vocab_size": model.vocab_size,
            "d_model": model.d_model,
            "n_heads": model.n_heads,
            "n_layers": model.n_layers,
            "d_ff": model.d_ff,
            "max_seq_len": model.max_seq_len,
            "dropout": model.dropout,
        },
    }
    torch.save(payload, path)


def load_checkpoint(
    path: str, device: str = "cpu"
) -> tuple[TinyTransformerLM, CharTokenizer]:
    payload = torch.load(path, map_location=device, weights_only=False)
    tokenizer = CharTokenizer.from_dict(payload["tokenizer"])
    cfg = payload["config"]
    model = TinyTransformerLM(
        vocab_size=cfg["vocab_size"],
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"],
        d_ff=cfg["d_ff"],
        max_seq_len=cfg["max_seq_len"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, tokenizer


def train_model(
    model: TinyTransformerLM,
    tokenizer: CharTokenizer,
    train_examples: list[Example],
    val_examples: list[Example],
    steps: int = 600,
    batch_size: int = 16,
    lr: float = 3e-3,
    device: str = "cpu",
    checkpoint_path: str = "checkpoints/model.pt",
    seed: int = 0,
    log_every: int = 50,
) -> dict:
    set_seed(seed)
    device = resolve_device(device)
    model.to(device)
    gen_pairs, cls_pairs = _build_pairs(tokenizer, train_examples)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    rng = random.Random(seed)

    def _loss(pairs: list[tuple[list[int], list[int]]], n: int) -> torch.Tensor:
        idxs = [rng.randrange(len(pairs)) for _ in range(min(n, len(pairs)))]
        inputs, targets = collate_batch([pairs[i] for i in idxs], tokenizer.pad_id)
        # Match the model's left-truncation to the last max_seq_len tokens.
        limit = model.max_seq_len
        inputs = inputs[:, -limit:]
        targets = targets[:, -limit:]
        logits = model(inputs.to(device))
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            targets.to(device).reshape(-1),
            ignore_index=-100,
        )

    losses: list[float] = []
    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    half = max(1, batch_size // 2)

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad()
        loss = _loss(gen_pairs, half) + _loss(cls_pairs, half)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

        if step % max(log_every, 1) == 0 or step == steps:
            val_acc = classification_accuracy(model, tokenizer, val_examples, device)
            if val_acc >= best_val:
                best_val = val_acc
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

    model.load_state_dict(best_state)
    _save_checkpoint(checkpoint_path, model, tokenizer)
    return {
        "losses": losses,
        "best_val_accuracy": best_val,
        "checkpoint": checkpoint_path,
        "steps": steps,
        "device": device,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train tiny code+safety model")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args(argv)

    examples = build_examples()
    train_examples, val_examples = split_examples(examples, args.val_ratio)
    tokenizer = CharTokenizer.from_texts([e.code for e in examples])
    set_seed(args.seed)
    model = TinyTransformerLM(vocab_size=tokenizer.vocab_size)
    result = train_model(
        model,
        tokenizer,
        train_examples,
        val_examples,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        checkpoint_path=args.checkpoint,
        seed=args.seed,
    )
    print(
        f"params={model.count_parameters()} steps={result['steps']} "
        f"best_val_acc={result['best_val_accuracy']:.3f} "
        f"checkpoint={result['checkpoint']}"
    )


if __name__ == "__main__":
    main()
