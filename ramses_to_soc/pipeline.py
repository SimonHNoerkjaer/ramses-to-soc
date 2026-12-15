"""Bounded download/conversion pipeline. Run with --help for inputs."""
import argparse
import concurrent.futures
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from .common import log, write_json
from .downloader import download_snapshot, safe_relative, share_id
from .soc_format import inspect_soc

GIB = 2**30


def available_memory():
    info = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(line.split()[1]) * 1024 for line in info if line.startswith("MemAvailable:"))
    # Respect the current cgroup where available, including nested SLURM jobs.
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, group = line.split(":", 2)
        base = Path("/sys/fs/cgroup")
        if not controllers:
            path = base / group.lstrip("/")
            while path.is_relative_to(base):
                try:
                    limit = (path / "memory.max").read_text().strip()
                    if limit != "max":
                        available = min(available, int(limit) - int((path / "memory.current").read_text()))
                except (OSError, ValueError):
                    pass
                if path == base:
                    break
                path = path.parent
        elif "memory" in controllers.split(","):
            path = base / "memory" / group.lstrip("/")
            try:
                available = min(available, int((path / "memory.limit_in_bytes").read_text()) - int((path / "memory.usage_in_bytes").read_text()))
            except OSError:
                pass
    return max(0, available)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list-devices", action="store_true", help="List OpenCL platform:device indices and exit")
    parser.add_argument("--share", help="ERDA share URL or share ID")
    parser.add_argument("--share-directory", default="", help="Parent directory of output_NNNNN inside the share")
    parser.add_argument("--temp-dir", type=Path, help="Dedicated workspace containing raw/ and soc/ (default: OUTPUT/.work)")
    parser.add_argument("--output", type=Path, help="Final SOC files, metadata and logs")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--snapshots", type=int, nargs="+", help="Explicit snapshot IDs")
    selection.add_argument("--range", type=int, nargs=2, metavar=("START", "END"), help="Inclusive range, ascending or descending")
    parser.add_argument("--keep-ramses", action="store_true", help="Keep raw data; allowed only with --snapshots")
    parser.add_argument("--devices", nargs="+", default=["0:0"], help="Distinct OpenCL platform:device pairs; one conversion per device")
    parser.add_argument("--download-workers", type=int, default=8)
    parser.add_argument("--max-staged", type=int, default=2, help="Maximum downloaded/downloading snapshots undergoing processing")
    parser.add_argument("--snapshot-budget-gib", type=float, default=256, help="Raw disk allowance per snapshot; enforced during transfer")
    parser.add_argument("--soc-budget-gib", type=float, default=32, help="Disk allowance per active SOC conversion (planning estimate)")
    parser.add_argument("--min-free-gib", type=float, default=20, help="Free disk reserve")
    parser.add_argument("--ram-per-build-gib", type=float, default=128, help="Estimated host RAM per conversion; adjust for your dataset")
    parser.add_argument("--memory-budget-gib", type=float, help="Host RAM budget, capped at currently available RAM")
    parser.add_argument("--cpu-threads", type=int, default=1, help="Numerical-library threads per conversion")
    parser.add_argument("--preflight-only", action="store_true", help="Check dependencies/devices/resources without downloads")
    args = parser.parse_args(argv)
    if args.list_devices:
        return args
    if not all([args.share, args.output, args.snapshots is not None or args.range is not None]):
        parser.error("--share, --output and --snapshots or --range are required")
    if args.keep_ramses and args.snapshots is None:
        parser.error("--keep-ramses requires an explicit --snapshots list")
    if args.range:
        start, end = args.range
        args.snapshots = list(range(start, end + (1 if end >= start else -1), 1 if end >= start else -1))
    if any(n < 0 or n > 99999 for n in args.snapshots) or len(set(args.snapshots)) != len(args.snapshots):
        parser.error("Snapshot IDs must be unique integers from 0 to 99999")
    for name in ["download_workers", "max_staged", "snapshot_budget_gib", "soc_budget_gib", "min_free_gib", "ram_per_build_gib", "cpu_threads"]:
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    try:
        args.identifier = share_id(args.share)
        if args.share_directory:
            args.share_directory = safe_relative(args.share_directory)
        args.devices = [tuple(int(v) for v in item.split(":")) for item in args.devices]
        if any(len(pair) != 2 or min(pair) < 0 for pair in args.devices) or len(set(args.devices)) != len(args.devices):
            raise ValueError("Devices must be distinct nonnegative platform:device pairs")
    except ValueError as exc:
        parser.error(str(exc))
    if args.max_staged < len(args.devices):
        parser.error("--max-staged must be at least the number of selected devices")
    if args.memory_budget_gib is not None and args.memory_budget_gib <= 0:
        parser.error("--memory-budget-gib must be positive")
    return args


def command(device):
    return [sys.executable, "-u", "-m", "ramses_to_soc.converter", "--platform", str(device[0]), "--device", str(device[1])]


def completed(output, identifier, share_directory):
    """Only a promoted SOC with its conversion receipt is resumable."""
    receipt = output.with_suffix(".soc.json")
    if not output.exists():
        return False
    if not receipt.exists():
        raise RuntimeError(f"Existing SOC has no completion receipt: {output}; inspect it before rerunning")
    metadata = json.loads(receipt.read_text())
    if metadata.get("erda") != {"share_id": identifier, "directory": share_directory}:
        raise RuntimeError(f"Existing SOC has a different or incomplete source receipt: {output}")
    if metadata["soc"] != inspect_soc(output):
        raise RuntimeError(f"Existing SOC disagrees with completion receipt: {output}")
    return True


def cleanup_snapshot(directory, scratch, output, identifier, share_directory):
    """Called only by a user-launched production run, after verified completion."""
    if not completed(output, identifier, share_directory):
        raise RuntimeError("Refusing cleanup without a completed SOC export")
    if directory.is_symlink() or directory.resolve().parent != scratch.resolve() or directory.name != output.stem:
        raise RuntimeError("Refusing cleanup outside the dedicated snapshot directory")
    manifest = json.loads((directory / "download.json").read_text())
    expected_dir = f"{share_directory}/{directory.name}" if share_directory else directory.name
    if not manifest.get("complete") or manifest.get("share_id") != identifier or manifest.get("directory") != expected_dir:
        raise RuntimeError("Refusing cleanup without a matching download manifest")
    allowed = set(manifest["files"]) | {name + ".part" for name in manifest["files"]} | {"download.json", "download.json.part"}
    for path in directory.rglob("*"):
        if path.is_symlink() or (path.is_file() and str(path.relative_to(directory)) not in allowed):
            raise RuntimeError(f"Refusing cleanup of unrecognized content: {path}")
    log(f"{directory.name}: validated SOC complete; removing staged RAMSES data")
    shutil.rmtree(directory)


def check_space(args, staged):
    reserve = args.min_free_gib * GIB
    same_disk = args.scratch.stat().st_dev == args.output.stat().st_dev
    soc_allowance = args.soc_budget_gib * GIB * max(1, staged)
    # Conversion staging always shares its filesystem with raw staging. The
    # destination .soc.part needs additional space during the final copy.
    needed = reserve + args.snapshot_budget_gib * GIB + soc_allowance * (2 if same_disk else 1)
    if shutil.disk_usage(args.scratch).free < needed:
        raise RuntimeError("Insufficient scratch space for another snapshot plus SOC allowance/reserve")
    if shutil.disk_usage(args.output).free < reserve + soc_allowance:
        raise RuntimeError("Insufficient SOC output space")


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def publish_soc(staged, output, args):
    """Keep the local SOC until its permanent copy and receipt are durable."""
    if not completed(staged, args.identifier, args.share_directory):
        raise RuntimeError("Staged SOC is not complete")
    metadata = json.loads(staged.with_suffix(".soc.json").read_text())
    if output.exists():
        if not completed(output, args.identifier, args.share_directory) or inspect_soc(staged) != inspect_soc(output):
            raise RuntimeError(f"Refusing to overwrite an existing SOC: {output}")
        raise FileExistsError(f"Destination already exists; restart the pipeline to skip it: {output}")
    if shutil.disk_usage(output.parent).free < staged.stat().st_size + args.min_free_gib * GIB:
        raise RuntimeError("Insufficient permanent output space for SOC copy")
    temporary = output.with_name(output.name + ".part")
    log(f"{output.stem}: copying completed SOC to {output.parent}")
    shutil.copyfile(staged, temporary)
    with temporary.open("rb") as handle:
        os.fsync(handle.fileno())
    if inspect_soc(temporary) != metadata["soc"]:
        raise RuntimeError("Copied SOC metadata/size validation failed")
    write_json(output.with_suffix(".soc.json"), metadata)
    temporary.replace(output)
    sync_directory(output.parent)
    if not completed(output, args.identifier, args.share_directory):
        raise RuntimeError("Permanent SOC failed completion checks")


def remove_staged_soc(staged, output, args):
    if not completed(output, args.identifier, args.share_directory):
        raise RuntimeError("Refusing staged SOC cleanup before permanent publication")
    for path in [staged, staged.with_suffix(".soc.json")]:
        if path.exists():
            path.unlink()


def prepare_workspace(args):
    root = args.workspace
    if root.is_symlink():
        raise ValueError("Temporary workspace must not be a symlink")
    identity = {"output": str(args.output), "share_id": args.identifier, "directory": args.share_directory}
    marker = root / ".workspace.json"
    args.workspace_parents = []
    if not root.exists():
        parent = root.parent
        while not parent.exists():
            args.workspace_parents.append(parent)
            parent = parent.parent
        root.parent.mkdir(parents=True, exist_ok=True)
        root.mkdir()  # Exclusive creation; do not adopt a concurrently created directory.
    elif any(root.iterdir()):
        if not marker.is_file() or marker.is_symlink() or json.loads(marker.read_text()) != identity:
            raise RuntimeError(f"Refusing to adopt an unowned or mismatched workspace: {root}")
    try:
        # Exclusive ownership also covers two different output directories
        # concurrently selecting the same initially empty workspace.
        with marker.open("x") as handle:
            json.dump(identity, handle)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError:
        if marker.is_symlink() or json.loads(marker.read_text()) != identity:
            raise RuntimeError(f"Workspace belongs to another output/source: {root}")
    args.workspace_owned = True
    for path in [args.scratch, args.work_soc]:
        if path.is_symlink():
            raise ValueError("Workspace subdirectories must not be symlinks")
        path.mkdir(exist_ok=True)
    # Unknown files at the root are never included in workspace cleanup.
    if any(path.name not in {"raw", "soc", ".workspace.json"} for path in root.iterdir()):
        raise RuntimeError(f"Unexpected content in workspace: {root}")


def cleanup_workspace(args):
    """Only called by user-launched runs; tests mock the deletion operations."""
    root = args.workspace
    marker = root / ".workspace.json"
    identity = {"output": str(args.output), "share_id": args.identifier, "directory": args.share_directory}
    if root.is_symlink() or not marker.is_file() or marker.is_symlink() or json.loads(marker.read_text()) != identity:
        raise RuntimeError("Refusing cleanup of an unowned workspace")
    if any(path.name not in {"raw", "soc", ".workspace.json"} for path in root.iterdir()):
        raise RuntimeError("Refusing workspace cleanup with unexpected root files")
    for path in root.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(f"Refusing workspace cleanup with symlinks: {path}")
    if args.scratch.exists():
        for path in args.scratch.iterdir():
            if not path.is_dir() or not re.fullmatch(r"output_\d{5}", path.name):
                raise RuntimeError(f"Refusing cleanup of unrecognized raw staging: {path}")
    if args.work_soc.exists():
        for path in args.work_soc.iterdir():
            if not path.is_file() or not re.fullmatch(r"output_\d{5}\.soc(?:\.part|\.json(?:\.part)?)?", path.name):
                raise RuntimeError(f"Refusing cleanup of unrecognized SOC staging: {path}")
    if args.publication_failed.is_set():
        log(f"Retaining workspace after permanent-output copy/flush failure: {root}")
        return False
    for staged in args.work_soc.glob("*.soc"):
        final = args.output / staged.name
        if completed(staged, args.identifier, args.share_directory) and not completed(final, args.identifier, args.share_directory):
            log(f"Retaining workspace: completed SOC has not reached permanent storage: {staged}")
            return False
    log(f"Removing pipeline workspace: {root}")
    shutil.rmtree(root)
    for parent in args.workspace_parents:
        try:
            parent.rmdir()  # Only empty ancestors created by this invocation.
        except OSError:
            break
    return True


def convert(directory, output, device, args, stop):
    try:
        if available_memory() < args.ram_per_build_gib * GIB:
            raise RuntimeError("Available host RAM fell below --ram-per-build-gib")
        env = os.environ.copy()
        for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
            env[key] = str(args.cpu_threads)
        # Source identity is attached by the worker before final promotion.
        env["RAMSES_SOC_ERDA_ID"] = args.identifier
        env["RAMSES_SOC_ERDA_DIRECTORY"] = args.share_directory
        staged = args.work_soc / output.name
        if not completed(staged, args.identifier, args.share_directory):
            last_report = time.monotonic()
            with (args.output / "logs" / f"{directory.name}.log").open("a") as handle:
                handle.write(f"\n--- conversion started {time.ctime()} device={device} ---\n")
                handle.flush()
                with subprocess.Popen(command(device) + ["--input", str(directory), "--output", str(staged)], stdout=handle, stderr=subprocess.STDOUT, env=env) as process:
                    while process.poll() is None:
                        time.sleep(1)
                        if time.monotonic() - last_report >= 1800:
                            log(f"{directory.name}: converting on {device}; see logs/{directory.name}.log")
                            last_report = time.monotonic()
                    if process.returncode:
                        raise RuntimeError(f"Conversion failed for {directory.name}; see logs/{directory.name}.log")
        else:
            log(f"{directory.name}: reusing completed staged SOC")
        try:
            publish_soc(staged, output, args)
        except BaseException:
            args.publication_failed.set()
            raise
        if not args.keep_ramses and directory.exists():
            cleanup_snapshot(directory, args.scratch, output, args.identifier, args.share_directory)
        remove_staged_soc(staged, output, args)
        log(f"{directory.name}: finished")
    except BaseException:
        stop.set()
        raise


def run(args):
    args.output = args.output.expanduser().resolve()
    workspace = args.temp_dir.expanduser() if args.temp_dir else args.output / ".work"
    if workspace.is_symlink():
        raise ValueError("Temporary workspace must not be a symlink")
    args.workspace = workspace.resolve()
    if args.workspace == args.output or args.workspace in args.output.parents:
        raise ValueError("Workspace must not contain the permanent output directory")
    if args.output in args.workspace.parents and args.workspace != args.output / ".work":
        raise ValueError("Use OUTPUT/.work or a separate --temp-dir outside OUTPUT")
    args.scratch, args.work_soc = args.workspace / "raw", args.workspace / "soc"
    args.publication_failed = threading.Event()
    args.workspace_owned = False
    (args.output / "logs").mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((args.output / ".pipeline.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if threading.current_thread() is threading.main_thread():
            def terminate(signum, frame):
                raise KeyboardInterrupt("Termination requested; waiting for active transfers/conversions")
            previous = signal.signal(signal.SIGTERM, terminate)
            stack.callback(signal.signal, signal.SIGTERM, previous)
        try:
            prepare_workspace(args)
            process_snapshots(args)
        except BaseException as exc:
            try:
                write_json(args.output / "logs" / "last_failure.json", {"time": time.ctime(), "error": f"{type(exc).__name__}: {exc}", "workspace": str(args.workspace)})
            except OSError as log_error:
                log(f"Could not save failure receipt in permanent output: {log_error}")
            raise
        finally:
            # process_snapshots waits for workers before reaching this point.
            # Preserve the original processing exception if cleanup also fails.
            failing = sys.exc_info()[0] is not None
            try:
                if not args.workspace_owned:
                    pass  # Never clean a directory whose ownership was not established.
                elif args.keep_ramses and not args.preflight_only:
                    log(f"Keeping requested raw staging in {args.scratch}")
                else:
                    cleanup_workspace(args)
            except Exception as exc:
                log(f"Workspace cleanup failed; retained at {args.workspace}: {exc}")
                if not failing:
                    raise


def process_snapshots(args):
    memory = available_memory()
    if args.memory_budget_gib is not None:
        memory = min(memory, args.memory_budget_gib * GIB)
    if len(args.devices) * args.ram_per_build_gib * GIB > memory:
        raise RuntimeError("Requested conversions exceed available/configured host RAM budget")
    for device in args.devices:
        subprocess.run(command(device) + ["--preflight"], check=True)
    needs_download = any(not completed(args.output / f"output_{n:05d}.soc", args.identifier, args.share_directory) and not completed(args.work_soc / f"output_{n:05d}.soc", args.identifier, args.share_directory) for n in args.snapshots)
    if needs_download:
        check_space(args, len(args.devices))
    log(f"Preflight complete; {len(args.devices)} conversion slot(s), max staged={args.max_staged}; keep RAMSES={args.keep_ramses}")
    if args.preflight_only:
        return
    stop = threading.Event()
    active = {}
    free_devices = list(args.devices)
    failure = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.devices)) as pool:
        try:
            for snapshot in args.snapshots:
                for future in list(active):
                    if future.done():
                        free_devices.append(active.pop(future))
                        future.result()
                if stop.is_set():
                    raise RuntimeError("A conversion failed; stopping further downloads")
                output = args.output / f"output_{snapshot:05d}.soc"
                if completed(output, args.identifier, args.share_directory):
                    directory = args.scratch / output.stem
                    if directory.exists() and not args.keep_ramses:
                        cleanup_snapshot(directory, args.scratch, output, args.identifier, args.share_directory)
                    log(f"{output.stem}: already complete; skipping")
                    continue
                while len(active) >= args.max_staged:
                    done, _ = concurrent.futures.wait(active, timeout=30, return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        free_devices.append(active.pop(future))
                        future.result()
                directory = args.scratch / output.stem
                if directory.is_symlink():
                    raise ValueError("Snapshot scratch directory must not be a symlink")
                if not completed(args.work_soc / output.name, args.identifier, args.share_directory):
                    check_space(args, len(args.devices))
                    # Preserve both local conversion space and, when on the
                    # same filesystem, space for the permanent copy.
                    copies = 2 if args.scratch.stat().st_dev == args.output.stat().st_dev else 1
                    reserve = (args.min_free_gib + args.soc_budget_gib * len(args.devices) * copies) * GIB
                    directory = download_snapshot(args.identifier, snapshot, args.scratch, args.download_workers, int(args.snapshot_budget_gib * GIB), int(reserve), stop, args.share_directory)
                while not free_devices:
                    done, _ = concurrent.futures.wait(active, timeout=30, return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        free_devices.append(active.pop(future))
                        future.result()
                if stop.is_set():
                    raise RuntimeError("Conversion failure; refusing to schedule another build")
                device = free_devices.pop(0)
                active[pool.submit(convert, directory, output, device, args, stop)] = device
        except BaseException as exc:
            stop.set()
            failure = exc
            log(f"Stopping downloads: {exc}; waiting for active conversions")
        for future in concurrent.futures.as_completed(active):
            try:
                future.result()
            except BaseException as exc:
                failure = failure or exc
                log(str(exc))
    if failure is not None:
        raise failure
    log("All selected snapshots completed")


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.list_devices:
            from .devices import list_devices
            list_devices()
        else:
            run(args)
    except (Exception, KeyboardInterrupt) as exc:
        log(f"ERROR: {type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
