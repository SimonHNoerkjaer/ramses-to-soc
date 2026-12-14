"""Explicit OpenCL selection. CUDA_VISIBLE_DEVICES is not used as a selector."""
from pathlib import Path

_selection = None
_context = None


def select_device(platform, device):
    global _selection, _context
    import pyopencl as cl
    chosen = cl.get_platforms()[platform].get_devices()[device]
    _selection = chosen
    _context = cl.Context([chosen])
    return chosen


def init_cl(GPU=0, platforms=(), sub=0, verbose=False):
    import pyopencl as cl
    if _context is None:
        raise RuntimeError("Select an OpenCL device before conversion")
    return _selection.platform, [_selection], _context, cl.CommandQueue(_context), cl.mem_flags


def list_devices():
    import pyopencl as cl
    for p, platform in enumerate(cl.get_platforms()):
        for d, device in enumerate(platform.get_devices()):
            print(f"{p}:{d}  {platform.name} / {device.name}  {device.global_mem_size / 2**30:.1f} GiB", flush=True)


def preflight(platform, device):
    """Imports, context and real bundled kernel compilation; no simulation."""
    import numpy as np
    import pyopencl as cl
    import yt
    from . import ot
    chosen = select_device(platform, device)
    kernel_dir = Path(__file__).parent / "kernels"
    for name, options in [("kernel_points_to_octree.c", "-D NX=2 -D NY=2 -D NZ=2 -D NP=8"), ("kernel_I2F_F2I.c", "-D N=8")]:
        cl.Program(_context, (kernel_dir / name).read_text()).build(options)
    print(f"Preflight OK: {chosen.name}; numpy={np.__version__}, yt={yt.__version__}, pyopencl={cl.VERSION_TEXT}", flush=True)
    return bool(chosen.type & cl.device_type.GPU)
