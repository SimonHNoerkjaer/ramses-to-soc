# RAMSES to SOC

Download RAMSES snapshots from a public ERDA share and export full-domain SOC
density hierarchies. The converter, its helpers, and both required OpenCL
kernels are bundled. No external OT library, SOC checkout, MSc directory,
or machine-specific Python path is needed.

The pipeline downloads files concurrently and can download the next snapshot
while converting the previous one. It **copies completed SOC files to permanent
output before removing staged data**, then removes its owned workspace. Ordinary
handled failures also clean incomplete staging; permanent logs remain. A failed
copy/flush to permanent storage preserves the workspace to avoid losing the
only completed SOC copy. Run the pipeline only when you intend to authorize
this cleanup.

## Install

Linux, Python 3.9 or newer, and a working OpenCL runtime are required. The
runtime/driver must support the device you intend to use (NVIDIA, AMD or an
OpenCL CPU device). Installing PyOpenCL alone does not install GPU drivers.
On HPC systems, select the appropriate environment/modules on the execution
host; do not assume frontend and compute-node configurations are identical.

After cloning this repository:

```bash
cd ramses-to-soc
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
ramses-to-soc --list-devices
```

Dependencies are NumPy, yt and PyOpenCL. NumPy is constrained below version 2
to preserve compatibility with the archived converter. For development,
use `python -m pip install -e .`. `requirements.txt` is an alternative install
entry point: `python -m pip install -r requirements.txt`.

Use the platform:device indices reported by `--list-devices`. The default
is `0:0`, the first OpenCL device; it is not necessarily a GPU. There is no
automatic selection of all visible GPUs. CUDA device indices and
`CUDA_VISIBLE_DEVICES` are not used to select OpenCL devices. On a scheduled
HPC allocation, inspect and select only the devices allocated to your job.

## Run

Supply the ERDA share URL (or just its share ID), snapshot selection and the
permanent output directory:

```bash
ramses-to-soc --share 'https://sid.erda.dk/cgi-sid/ls.py?share_id=YOUR_SHARE_ID' \
  --range 951 975 --output /path/to/soc --devices 0:0
```

By default, downloading and conversion take place under `OUTPUT/.work/raw/`
and `OUTPUT/.work/soc/`. Final SOC files and logs are stored directly
under `OUTPUT`. No separate staging location is required.

To stage on local temporary storage, add `--temp-dir`:

```bash
ramses-to-soc --share YOUR_SHARE_ID --range 800 1200 \
  --output /lustre/astro/shilding/PhD/data/soc/soc_clouds/SN250 \
  --temp-dir /data/tmp/shilding/ramses-to-soc --devices 0:0
```

That workspace contains `raw/`, `soc/` and an ownership marker. Use a dedicated
empty directory, not a shared temporary-storage root. Existing nonempty
directories without matching ownership metadata are refused. The supplied
workspace is removed after completion, including empty parent directories
created by that invocation. Pre-existing parents and unrelated files are not
removed. `--temp-dir` must be outside `--output` (or exactly `OUTPUT/.work`).
The earlier `--scratch` option is replaced by `--temp-dir`; old invocations
must be updated.

Ranges are inclusive and can descend. `--snapshots 951 957 968` selects
individual outputs. For a share where snapshots live below another directory,
add `--share-directory path/inside/share`.

Before a production run, use the same command with `--preflight-only`. This
checks imports, device/context creation, compilation of both bundled kernels,
host RAM budget, disk space and writable/lockable destination directories.
It does not download data or launch conversion kernels. Preflight also runs
automatically before every production invocation.

For two independent conversions, explicitly select two distinct devices:

```bash
ramses-to-soc --share YOUR_SHARE_ID --range 951 975 \
  --temp-dir /path/to/local/workspace --output /path/to/soc \
  --devices 0:0 0:1 --max-staged 3 --download-workers 16 \
  --ram-per-build-gib 128 --memory-budget-gib 280
```

These are resource settings, not measured requirements. Choose them for your
dataset and allocation after measuring a representative conversion. Multiple
GPU builds also require multiple copies of the large host arrays.

To retain raw data, both an explicit snapshot list and the retention flag
are required:

```bash
ramses-to-soc --share YOUR_SHARE_ID --snapshots 951 957 \
  --temp-dir /path/to/local/workspace --output /path/to/soc --keep-ramses
```

`--keep-ramses` with `--range` is rejected. Without the flag, raw data is
removed only after the SOC reaches permanent storage, including on restart if
publication finished previously but cleanup was interrupted. With the flag,
raw data remains in `WORKSPACE/raw/` and the workspace is deliberately retained;
staged SOC copies are still removed after successful publication.

## Resource limits and failures

| Setting | Default | Meaning |
| --- | --- | --- |
| `--temp-dir` | `OUTPUT/.work` | Dedicated raw/SOC workspace |
| `--download-workers` | 8 | Concurrent streaming file transfers, 1 MiB chunks |
| `--devices` | `0:0` | One independent conversion per selected device |
| `--max-staged` | 2 | Maximum snapshots downloading/waiting/converting |
| `--snapshot-budget-gib` | 256 | Raw snapshot disk allowance; enforced during transfer |
| `--soc-budget-gib` | 32 | Estimated temporary/final SOC space per active slot |
| `--min-free-gib` | 20 | Free-space reserve |
| `--ram-per-build-gib` | 128 | Estimated host RAM required per conversion |
| `--memory-budget-gib` | available RAM | Optional stricter memory budget |
| `--cpu-threads` | 1 | Threads per build for common numerical libraries |

All sizes use GiB (2^30 bytes). These defaults are deliberately conservative
starting points, not guarantees that an arbitrary snapshot will fit. RAM
admission checks respect readable Linux cgroup memory limits. They do not
place a hard memory cap on a conversion. Use the scheduler's allocation to
enforce hard limits; per-device allocation limits and available VRAM also
matter. SOC disk allowances are planning estimates, not filesystem quotas.

Before each snapshot download, free space must cover the raw allowance,
SOC allowances and reserve. Downloads also check space during streaming.
On a shared filesystem, unrelated writers can still consume available space.
Free-space checks do not discover per-user or project quotas. Check those
separately (for example `lfs quota -u "$USER" /lustre/astro/shilding` on KU
Lustre). Filesystem-wide free space can substantially exceed your allowance.
Retained snapshots and staging left by interrupted runs occupy disk and count
against later free-space checks. Both the staged SOC and its destination copy
need space during publication, including when both are on the same filesystem.
Restart space checks may conservatively require more space than the remaining
transfer actually needs.

A conversion failure stops further download scheduling and signals the active
download to stop. HTTP reads have a 120-second timeout, so shutdown need not
be instantaneous. Other conversions already running are allowed to finish;
their successfully validated snapshots are cleaned up normally. Failures
produce a nonzero exit status. Missing dependencies therefore fail before
any RAMSES transfer, avoiding the legacy November failure pattern.

After workers stop, the script removes its owned workspace on success or an
ordinary handled failure/interruption (including Ctrl-C and SIGTERM). Active
conversions are allowed to finish before cleanup, so this is not instantaneous.
`--keep-ramses` deliberately overrides workspace cleanup. If a completed staged
SOC has not reached permanent storage, or a permanent copy/flush failed, staging
is retained and the error identifies its location. Rerunning the same command
can publish that completed staged SOC without repeating its download/conversion.
SIGKILL, power loss, a host crash or cleanup errors can leave files behind;
normal Python cleanup cannot guarantee removal in those cases. Ownership guards
also refuse cleanup when unexpected root files or symlinks are present.

Network/listing errors receive bounded retries. Conversion errors are not
blindly retried: inspect the per-snapshot log, correct the problem, then rerun
the same command. One process holds a persistent lock in the permanent output
directory. A workspace ownership marker ties staging to that output and ERDA
source, preventing adoption by a different invocation with another destination.

## Completion, restart and output

Each snapshot produces:

- `output_NNNNN.soc`: final SOC density hierarchy.
- `logs/output_NNNNN.log`: unbuffered conversion output, appended on retry.
- `logs/last_failure.json`: latest handled run failure, when writable.

Downloads use `.part` files and a per-snapshot `download.json` manifest.
Staging that survives a forced interruption or is explicitly kept can be reused:
completed files with matching manifest sizes are reused; incomplete files restart
from byte zero. Normal handled failures clean incomplete staging. Manifest updates are checkpointed every five
seconds and at completion/failure; a hard interruption can require repeating
the most recent transfers. This is file-level restart, not HTTP Range resume.
Listings and transfers must succeed, and all `amr` and `hydro` ranks specified
by `ncpu` must be present. All listed files are downloaded, including particles;
no assumptions about expendable RAMSES fields are made here.

Conversion writes `WORKSPACE/soc/output_NNNNN.soc.part`. It may contain intermediate hierarchy
indices until the final density write finishes. After conversion returns,
validation reads only the 20-byte header and one 4-byte count per level, using
seeks to skip cell arrays. It checks dimensions, counts and exact file length.
It does not scan densities or links. After conversion returns successfully, the
temporary SOC is atomically renamed within SOC staging. The pipeline then copies
it to `OUTPUT/output_NNNNN.soc.part`, flushes it, checks the same metadata and
exact size, and atomically promotes the destination
to `OUTPUT/output_NNNNN.soc`. It flushes the destination directory before raw
and staged SOC cleanup. Publication requires matching headers/counts/file lengths;
no per-cell validation or additional full-file checksum scan is performed.

Existing `output_NNNNN.soc` files are recognized by the same lightweight file
checks, including legacy files copied from an older workflow. No `.soc.json`
sidecar is required, generated or copied. Existing sidecars are ignored and left
untouched. A truncated or invalid SOC causes an error for manual review, rather
than being silently skipped or overwritten. A `.part` file is never considered
complete. Keep each simulation's SOC files in its own output directory: the
binary header does not identify the simulation or ERDA source.
The pipeline does not adopt nonempty raw directories without its manifest,
overwrite completed SOC files, or clean up unowned workspaces or symlinked snapshots.
Use dedicated staging storage. Share contents are assumed immutable between
restarts: file-size checks are not cryptographic integrity checks of ERDA data.

## Scientific conventions

The bundled full-domain `YT2SOC_RAMSES` preserves the legacy coordinate
normalization, z sorting, octree construction and signed float32 link encoding.
The binary file uses native-endian int32 header/counts and float32 cell arrays,
as in the archived implementation. Refined levels contain octets of children.
The root grid must be cubic. Signed int32 indexing limits still apply.

Leaf values are **yt gas mass density**, exported as float32 without numerical
rescaling. For standard yt RAMSES units this is g/cm^3; the field-unit
string and length unit are printed in the conversion log. This is not automatically
n(H) or n(H2). Configure any number-density conversion explicitly in subsequent
SOC processing, consistently with your physical assumptions. The SOC binary
itself does not carry physical units. No refinement reduction, octant selection,
LOC output or scientific normalization changes are exposed by this pipeline.

The archived algorithm materializes full-snapshot arrays in host memory and
uses sizable OpenCL buffers. Bundling it makes it portable, not out-of-core.
See [THIRD_PARTY.md](THIRD_PARTY.md) for precise source provenance and adaptations.

## Lightweight tests and verification status

From the repository root:

```bash
python -m unittest discover -s tests -v
```

Tests use small synthetic files, mocked HTTP/conversion calls and mocked
cleanup. They perform no real downloads, GPU workloads or deletion. Artifacts
remain under the ignored `.test-artifacts/` directory. They check truncation,
metadata-only reads, atomic completion, cleanup gating, retention rules,
manifest restart, failure propagation, bounded staging, permanent publication,
copy/flush failures, handled interruption and workspace ownership. Deletion
operations are mocked even in cleanup tests; artifacts are retained.

Development checks used Python 3.9.25, NumPy 1.26.4, yt 4.3.1 and PyOpenCL
2025.1. Approved execution outside the sandbox on astro04 exposed its A6000
GPUs. A 15-leaf refined synthetic fixture passed real OpenCL execution,
analytic density/link checks and a byte-for-byte comparison with the archived
Mika implementation. This is now an opt-in regression test:

```bash
RAMSES_SOC_TEST_OPENCL=0:0 python -m unittest discover -s tests -v
```

This test supplies synthetic yt-like leaf arrays; it does not exercise the
real RAMSES reader or ERDA service. Production snapshot equivalence is
**not yet verified**.
Before production, run preflight on the intended host and compare a representative
export against the legacy result, retaining raw data with `--snapshots N
--keep-ramses` for that validation. On AMD hardware, repeat that comparison;
explicit OpenCL selection provides portability but does not establish numerical
equivalence across drivers. No jobs or production conversions were launched
during development.

The Git repository is initialized locally on `main`; no remote is configured
and no commit or publication is performed automatically.
