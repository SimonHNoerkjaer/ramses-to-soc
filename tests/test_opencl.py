"""Opt-in tiny real-kernel regression: RAMSES_SOC_TEST_OPENCL=0:0.

Uses synthetic yt-like leaf arrays; it does not exercise the RAMSES reader.
Fixtures are retained and no cleanup is performed.
"""
import hashlib
import itertools
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("RAMSES_SOC_TEST_OPENCL"), "Set RAMSES_SOC_TEST_OPENCL=platform:device to run GPU tests")
class TestOpenCL(unittest.TestCase):
    def test_refined_hierarchy_and_archived_digest(self):
        import numpy as np
        import pyopencl as cl
        import yt
        from ramses_to_soc import ot
        from ramses_to_soc.devices import select_device
        from ramses_to_soc.soc_format import inspect_soc

        platform, device = map(int, os.environ["RAMSES_SOC_TEST_OPENCL"].split(":"))
        chosen = select_device(platform, device)
        artifacts = Path(__file__).resolve().parents[1] / ".test-artifacts"
        artifacts.mkdir(exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="gpu-regression-", dir=artifacts))
        points = [p for p in itertools.product([0.5, 1.5], repeat=3) if p != (0.5, 0.5, 0.5)]
        points += list(itertools.product([0.25, 0.75], repeat=3))
        points = np.asarray(points)
        density = np.arange(1, len(points) + 1, dtype=np.float32)

        class Dataset:
            domain_dimensions = np.array([2, 2, 2])
            max_level = 1
            length_unit = 1.0

            def _get_field_info(self, field):
                return SimpleNamespace(units="g/cm**3")

            def all_data(self):
                return {("ramses", "x"): points[:, 0] / 2, ("ramses", "y"): points[:, 1] / 2, ("ramses", "z"): points[:, 2] / 2, ("gas", "density"): density}

        output = root / "fixture.soc"
        with patch.object(yt, "load", return_value=Dataset()):
            ot.YT2SOC_RAMSES("synthetic", str(output), GPU=bool(chosen.type & cl.device_type.GPU))
        self.assertEqual(inspect_soc(output)["level_counts"], [8, 8])
        _, _, _, _, _, hierarchy = ot.OT_ReadHierarchyV(str(output))
        self.assertEqual(hierarchy[:1].view(np.int32)[0], -2147483648)
        for point, rho in zip(points, density):
            x, y, z = point
            if max(point) < 1:
                index = 8 + int(x > .5) + 2 * int(y > .5) + 4 * int(z > .5)
            else:
                index = int(x > 1) + 2 * int(y > 1) + 4 * int(z > 1)
            self.assertEqual(hierarchy[index], rho)
        # Archived Mika implementation, same 15-leaf fixture, A6000,
        # little-endian Linux, 2026-12-14. No archive is needed to run this test.
        if np.little_endian:
            self.assertEqual(hashlib.sha256(output.read_bytes()).hexdigest(), "c188e74bd2a64eb9cbb41356507fd84334ceabbb756746eeeac9af853fb8faf6")
