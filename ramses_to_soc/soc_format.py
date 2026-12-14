"""O(levels) SOC checks: read counts and seek past cell arrays."""
import os
import struct
from pathlib import Path


def inspect_soc(path):
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(20)
        if len(header) != 20:
            raise ValueError(f"Truncated SOC header: {path}")
        nx, ny, nz, levels, cells = struct.unpack("=5i", header)
        if min(nx, ny, nz, levels, cells) <= 0 or levels > 64:
            raise ValueError(f"Invalid SOC header: {path}")
        if size != 20 + 4 * levels + 4 * cells:
            raise ValueError(f"SOC size disagrees with header: {path}")
        counts = []
        for level in range(levels):
            raw = handle.read(4)
            if len(raw) != 4:
                raise ValueError("Missing SOC level count")
            count = struct.unpack("=i", raw)[0]
            if count <= 0 or (level == 0 and count != nx * ny * nz) or (level > 0 and count % 8):
                raise ValueError("Invalid SOC level count")
            if handle.tell() + 4 * count > size:
                raise ValueError("Truncated SOC level")
            counts.append(count)
            handle.seek(4 * count, os.SEEK_CUR)
        if sum(counts) != cells or handle.tell() != size:
            raise ValueError("SOC level counts disagree with header")
    return {"dimensions": [nx, ny, nz], "levels": levels, "cells": cells, "level_counts": counts, "bytes": size}
