"""Command-line interface for WhiSQA."""

import argparse
import csv
import json
import sys
from pathlib import Path

import whisqa


def _print_scores(scores: dict, filename: str = None) -> None:
    if filename:
        print(filename)
    for key, value in scores.items():
        if isinstance(value, (int, float)):
            print(f"  {key.capitalize()}: {value:.2f}")
        else:
            print(f"  {key.capitalize()}: {value}")


def _infer_format(output: str, explicit: str) -> str:
    if explicit:
        return explicit
    if output and output.lower().endswith((".jsonl", ".ndjson")):
        return "jsonl"
    return "csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whisqa",
        description="Predict speech quality scores for a WAV file or directory.",
    )
    parser.add_argument(
        "audio_path",
        help="Path to a mono audio file or a directory of audio files.",
    )
    parser.add_argument(
        "--model",
        choices=["single", "multi"],
        default="single",
        help=(
            "'single' predicts MOS only (default). "
            "'multi' predicts MOS + Noisiness, Coloration, Discontinuity, Loudness."
        ),
    )
    parser.add_argument(
        "--no-warn-resample",
        action="store_true",
        default=False,
        help="Suppress the warning when input is resampled to 16 kHz.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        default=False,
        help="When scoring a directory, do not search sub-directories.",
    )
    parser.add_argument(
        "--output",
        metavar="FILE",
        default=None,
        help="Write results to FILE (directory mode only).",
    )

    batch = parser.add_argument_group("batched / mass annotation")
    batch.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help=(
            "Items per forward pass (default 1, i.e. the original per-file path). "
            "Values > 1 enable the batched annotation runner. All inputs are "
            "padded to a fixed 30 s, so batching does not change scores."
        ),
    )
    batch.add_argument(
        "--devices",
        default=None,
        help=(
            "Comma-separated device list, e.g. 'cuda:0,cuda:1'. Each device gets "
            "its own process, work slice and output shard. Default: a single "
            "best-available device."
        ),
    )
    batch.add_argument(
        "--workers",
        type=int,
        default=None,
        help="DataLoader worker processes per device for decode/resample.",
    )
    batch.add_argument(
        "--resume",
        action="store_true",
        default=False,
        help=(
            "Resume an interrupted run: read existing <output>.shard* files, "
            "skip items already scored, and append the rest."
        ),
    )
    batch.add_argument(
        "--chunk-mode",
        choices=["first", "windows"],
        default="first",
        help=(
            "'first' (default) scores only the first 30 s of each file and warns "
            "when a file is longer. 'windows' scores every 30 s window and "
            "averages them per file."
        ),
    )
    batch.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default=None,
        help=(
            "Force one encoder dtype on every device. Default: per-device best "
            "(bfloat16 on sm_80+, float16 below). Mixing them across a 3090 and "
            "a 2080 Ti shifts scores by ~0.01 MOS, so force one value when "
            "corpus-wide consistency matters more than speed."
        ),
    )
    batch.add_argument(
        "--format",
        choices=["jsonl", "csv"],
        default=None,
        dest="fmt",
        help=(
            "Output format. Default: inferred from the --output extension "
            "(.jsonl -> jsonl, otherwise csv)."
        ),
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    path = Path(args.audio_path)
    warn_resample = not args.no_warn_resample
    devices = [d.strip() for d in args.devices.split(",")] if args.devices else None

    # ------------------------------------------------------------------ #
    # Directory mode                                                      #
    # ------------------------------------------------------------------ #
    if path.is_dir():
        use_runner = (
            args.batch_size > 1
            or args.resume
            or args.chunk_mode != "first"
            or (devices is not None and len(devices) > 1)
        )

        if use_runner:
            if not args.output:
                print(
                    "Error: --output FILE is required for batched annotation "
                    "(--batch-size > 1, --devices with more than one device, "
                    "--resume, or --chunk-mode windows).",
                    file=sys.stderr,
                )
                sys.exit(1)

            fmt = _infer_format(args.output, args.fmt)
            try:
                results = whisqa.annotate(
                    path,
                    args.output,
                    model_type=args.model,
                    devices=devices,
                    batch_size=args.batch_size,
                    workers=args.workers,
                    resume=args.resume,
                    chunk_mode=args.chunk_mode,
                    recursive=not args.no_recursive,
                    fmt=fmt,
                    dtype=args.dtype,
                )
            except Exception as exc:
                print(f"Error: {exc}", file=sys.stderr)
                sys.exit(1)

            if not results:
                print("No audio files found.", file=sys.stderr)
                sys.exit(1)
            print(f"Results written to {args.output} ({len(results)} files).")
            return

        # Original single-device, one-file-at-a-time path.
        scorer = whisqa.WhiSQA(args.model, device=devices[0] if devices else None)
        try:
            results = scorer.predict_dir(
                path,
                recursive=not args.no_recursive,
                warn_resample=warn_resample,
            )
        except Exception as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)

        if not results:
            print("No audio files found.", file=sys.stderr)
            sys.exit(1)

        if args.output:
            out_path = Path(args.output)
            fmt = _infer_format(args.output, args.fmt)
            if fmt == "jsonl":
                with out_path.open("w") as f:
                    for row in results:
                        f.write(json.dumps(row) + "\n")
            else:
                keys = list(results[0].keys())
                with out_path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=keys)
                    writer.writeheader()
                    writer.writerows(results)
            print(f"Results written to {out_path} ({len(results)} files).")
        else:
            for row in results:
                fname = Path(row["file"]).name
                scores = {k: v for k, v in row.items() if k != "file"}
                _print_scores(scores, filename=fname)

    # ------------------------------------------------------------------ #
    # Single file mode                                                    #
    # ------------------------------------------------------------------ #
    elif path.exists():
        try:
            scores = whisqa.predict(
                str(path),
                model_type=args.model,
                warn_resample=warn_resample,
            )
        except (ValueError, FileNotFoundError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
        _print_scores(scores)

    else:
        print(f"Error: {path} is not a file or directory.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
