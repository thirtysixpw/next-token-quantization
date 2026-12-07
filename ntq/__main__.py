import argparse
import fcntl
from pathlib import Path

from .metrics import export
from .run import infer, prepare
from .validate import validate


def main():
    parser = argparse.ArgumentParser(description="Next-token quantization experiment")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "infer", "export", "validate"):
        p = commands.add_parser(name)
        p.add_argument("--run-dir", type=Path, required=True)
        if name == "prepare":
            p.add_argument("--max-docs", type=int)
            p.add_argument("--max-tokens", type=int, default=1025)
        if name == "export":
            p.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    root = args.run_dir
    if args.command == "prepare":
        if not 2 <= args.max_tokens <= 1025 or (
            args.max_docs is not None and args.max_docs < 2
        ):
            parser.error("Require 2..1025 tokens and at least two articles")
        root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "prepare":
            prepare(root, args.max_tokens, args.max_docs)
        elif args.command == "infer":
            infer(root)
        elif args.command == "export":
            if args.batch < 1:
                parser.error("--batch must be positive")
            export(root, args.batch)
        else:
            validate(root)
            print("OK")


if __name__ == "__main__":
    main()
