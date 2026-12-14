"""One isolated conversion process, including completion bookkeeping."""
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path

from .common import write_json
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
    from . import __version__
    output = args.output
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    # This file may temporarily contain a hierarchy of encoded yt indices.
    # It must never be treated as a completed density export.
    temporary = output.with_name(output.name + ".part")
    metadata = YT2SOC_RAMSES(str(args.input), str(temporary), GPU=gpu)
    structure = inspect_soc(temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    receipt = {"snapshot": args.input.name, "source": str(args.input.resolve()), "pipeline_version": __version__, "conversion": metadata, "soc": structure, "versions": {name: importlib.metadata.version(name) for name in ["numpy", "yt", "pyopencl"]}, "device": [args.platform, args.device], "erda": {"share_id": os.environ.get("RAMSES_SOC_ERDA_ID"), "directory": os.environ.get("RAMSES_SOC_ERDA_DIRECTORY", "")}}
    package = Path(__file__).parent
    receipt["code_sha256"] = {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(package.glob("*.py")) + sorted((package / "kernels").glob("*.c"))}
    info = args.input / ("info_" + args.input.name.removeprefix("output_") + ".txt")
    if info.exists():
        receipt["ramses_info"] = info.read_text()
    # Receipt before promotion: a crash between these operations leaves only a
    # .part, so restart reruns conversion. Final SOC + receipt means complete.
    write_json(output.with_suffix(".soc.json"), receipt)
    temporary.replace(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
