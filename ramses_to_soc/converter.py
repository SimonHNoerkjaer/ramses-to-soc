"""One isolated conversion process, including completion bookkeeping."""
import argparse
import os
from pathlib import Path

from .devices import preflight
from .soc_format import inspect_soc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", type=int, required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    gpu = preflight(args.platform, args.device)
    if args.preflight:
        return 0
    if args.input is None or args.output is None:
        parser.error("--input and --output are required for conversion")
    from .ot import YT2SOC_RAMSES
    output = args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    # This file may temporarily contain a hierarchy of encoded yt indices.
    # It must never be treated as a completed density export.
    temporary = output.with_name(output.name + ".part")
    YT2SOC_RAMSES(str(args.input), str(temporary), GPU=gpu)
    inspect_soc(temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    # Only successful density exports are promoted to a complete .soc file.
    temporary.replace(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
