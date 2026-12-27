"""Command-line entry point: python -m hie_ref <command>."""

from __future__ import annotations

import argparse
import sys

from hie_ref.checkpoint import describe_model
from hie_ref.fetch import FetchError, fetch_converter, fetch_model
from hie_ref.registry import cache_dir, load_registry, models_dir


def _cmd_fetch(args: argparse.Namespace) -> int:
    registry = load_registry()
    names = args.model or sorted(registry.models)
    unknown = [n for n in names if n not in registry.models]
    if unknown:
        print(
            f"unknown model(s): {', '.join(unknown)}; known: {', '.join(registry.models)}",
            file=sys.stderr,
        )
        return 2

    try:
        if not args.no_converter:
            fetch_converter(registry.converter, cache_dir())
        fetched = {name: fetch_model(registry.models[name], models_dir()) for name in names}
    except FetchError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    for name, path in fetched.items():
        spec = registry.models[name]
        print()
        print(describe_model(path, f"{name}  {spec.hf_repo} @ {spec.revision[:12]}"))
    return 0


def _cmd_prepare(args: argparse.Namespace) -> int:
    import torch

    from hie_ref.golden import prepare

    torch.set_num_threads(1)
    prepare(args.model)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hie_ref", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    fetch = commands.add_parser("fetch", help="download pinned checkpoints and converter")
    fetch.add_argument("--model", action="append", help="model name (repeatable; default: all)")
    fetch.add_argument("--no-converter", action="store_true", help="skip the llama.cpp converter")
    fetch.set_defaults(func=_cmd_fetch)

    prepare = commands.add_parser("prepare", help="convert to FP32 GGUF and dump reference data")
    prepare.add_argument(
        "--model", choices=["tiny-llama", *load_registry().models], default="tiny-llama"
    )
    prepare.set_defaults(func=_cmd_prepare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
