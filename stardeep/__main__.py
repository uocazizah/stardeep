"""Command line entry point: `python -m stardeep ...`."""

from __future__ import annotations

import argparse
import json
import os

from .dataset import build_examples, split_examples
from .evaluate import evaluate_classification
from .generate import generate_code
from .model import TinyTransformerLM
from .tokenizer import CharTokenizer
from .train import load_checkpoint, resolve_device, set_seed, train_model


def _cmd_train(args) -> None:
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


def _cmd_evaluate(args) -> None:
    device = resolve_device(args.device)
    model, tokenizer = load_checkpoint(args.checkpoint, device=device)
    examples = build_examples()
    _, val_examples = split_examples(examples, args.val_ratio)
    metrics = evaluate_classification(model, tokenizer, val_examples, device=device)
    print(json.dumps(metrics))


def _cmd_generate(args) -> None:
    device = resolve_device(args.device)
    model, tokenizer = load_checkpoint(args.checkpoint, device=device)
    print(
        generate_code(
            model,
            tokenizer,
            label=args.label,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed,
        )
    )


def _cmd_export_data(args) -> None:
    parent = os.path.dirname(args.out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for ex in build_examples():
            f.write(json.dumps(ex.__dict__) + "\n")
    print(f"wrote {len(build_examples())} examples to {args.out}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m stardeep")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="train the model")
    p_train.add_argument("--steps", type=int, default=600)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--lr", type=float, default=3e-3)
    p_train.add_argument("--device", default="auto")
    p_train.add_argument("--checkpoint", default="checkpoints/model.pt")
    p_train.add_argument("--seed", type=int, default=0)
    p_train.add_argument("--val-ratio", type=float, default=0.2)
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("evaluate", help="evaluate classification accuracy")
    p_eval.add_argument("--checkpoint", default="checkpoints/model.pt")
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--val-ratio", type=float, default=0.2)
    p_eval.set_defaults(func=_cmd_evaluate)

    p_gen = sub.add_parser("generate", help="generate a code snippet")
    p_gen.add_argument("--checkpoint", default="checkpoints/model.pt")
    p_gen.add_argument("--device", default="auto")
    p_gen.add_argument("--label", default="safe", choices=["safe", "unsafe"])
    p_gen.add_argument("--max-new-tokens", type=int, default=120)
    p_gen.add_argument("--temperature", type=float, default=1.0)
    p_gen.add_argument("--top-k", type=int, default=0)
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.set_defaults(func=_cmd_generate)

    p_exp = sub.add_parser("export-data", help="write dataset as JSONL")
    p_exp.add_argument("--out", default="data.jsonl")
    p_exp.set_defaults(func=_cmd_export_data)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
