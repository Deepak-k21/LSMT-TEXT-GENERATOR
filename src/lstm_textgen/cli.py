"""Command-line interface: `lstm-textgen train | generate | serve`."""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields

from lstm_textgen.config import TrainConfig


def _str2bool(v: str) -> bool:
    if v.lower() in {"1", "true", "yes", "y"}:
        return True
    if v.lower() in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean, got {v!r}")


def _add_train_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="YAML/JSON config file; CLI flags override it")
    p.add_argument("--resume", help="Checkpoint to resume training from")
    for f in fields(TrainConfig):
        kind = {"bool": _str2bool, "int": int, "float": float}.get(str(f.type), str)
        p.add_argument(f"--{f.name.replace('_', '-')}", dest=f.name, type=kind, default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lstm-textgen", description="Train and sample from an LSTM language model.")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="Train a model on a text corpus")
    _add_train_args(t)

    g = sub.add_parser("generate", help="Generate text from a checkpoint")
    g.add_argument("--checkpoint", default="checkpoints/best.pt")
    g.add_argument("--prompt", default="")
    g.add_argument("--length", type=int, default=300, help="Number of tokens to generate")
    g.add_argument("--temperature", type=float, default=0.8, help="0 = greedy; higher = more random")
    g.add_argument("--top-k", type=int, default=0)
    g.add_argument("--top-p", type=float, default=1.0)
    g.add_argument("--num-samples", type=int, default=1)
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--device", default="auto")

    s = sub.add_parser("serve", help="Run the web demo (FastAPI)")
    s.add_argument("--checkpoint", default="checkpoints/best.pt")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "train":
        from lstm_textgen.train import train

        config = TrainConfig.from_file(args.config) if args.config else TrainConfig()
        overrides = {f.name: getattr(args, f.name) for f in fields(TrainConfig)}
        config = config.update(**overrides)
        train(config, resume=args.resume)
        return 0

    if args.command == "generate":
        from lstm_textgen.generate import TextGenerator

        gen = TextGenerator.from_checkpoint(args.checkpoint, device=args.device)
        for i in range(args.num_samples):
            seed = None if args.seed is None else args.seed + i
            text = gen.generate(args.prompt, args.length, args.temperature, args.top_k, args.top_p, seed)
            if args.num_samples > 1:
                print(f"=== Sample {i + 1} ===")
            print(text)
            print()
        return 0

    if args.command == "serve":
        import os

        import uvicorn

        os.environ["LSTM_TEXTGEN_CHECKPOINT"] = args.checkpoint
        uvicorn.run("lstm_textgen.app:app", host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
