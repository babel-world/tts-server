"""CLI entry point for the GPT-SoVITS v2Pro worker."""

from __future__ import annotations

import argparse
from pathlib import Path

from v2pro import download, extract, serve


def _cmd_download(_args: argparse.Namespace) -> int:
    ckpt_path, source = download.run_download()
    print(f"ckpt_path={ckpt_path}")
    print(f"source={source}")
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    output_path = extract.run_extract(args.input, args.output)
    print(f"input={args.input}")
    print(f"output={output_path}")
    return 0


def _cmd_serve(_args: argparse.Namespace) -> int:
    return serve.run_serve()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="GPT-SoVITS v2Pro worker — SynthesizerTrn.extract_latent.",
    )
    subparsers = parser.add_subparsers(dest="command")

    download_parser = subparsers.add_parser(
        "download",
        help="Download s2Gv2Pro.pth into .models/v2Pro/",
    )
    download_parser.set_defaults(handler=_cmd_download)

    extract_parser = subparsers.add_parser(
        "extract",
        help="Extract semantic tokens from ssl .npy (1, 768, T float32)",
    )
    extract_parser.add_argument(
        "--input",
        required=True,
        type=Path,
        metavar="PATH",
        help="Input ssl .npy, shape (1, 768, T) float32",
    )
    extract_parser.add_argument(
        "--output",
        required=True,
        type=Path,
        metavar="PATH",
        help="Output semantic .npy, shape (T_sem,) int32",
    )
    extract_parser.set_defaults(handler=_cmd_extract)

    serve_parser = subparsers.add_parser(
        "serve",
        help="Run long-lived extract server (JSON lines on stdin)",
    )
    serve_parser.set_defaults(handler=_cmd_serve)

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        raise SystemExit(0)

    raise SystemExit(args.handler(args))


if __name__ == "__main__":
    main()
