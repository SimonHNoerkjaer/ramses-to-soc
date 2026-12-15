"""Small synthetic fixtures only. Artifacts are retained; cleanup is mocked."""
import io
import json
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ramses_to_soc import converter, downloader, pipeline
from ramses_to_soc.common import write_json
from ramses_to_soc.soc_format import inspect_soc

ARTIFACTS = Path(__file__).resolve().parents[1] / ".test-artifacts"


def fixture_soc(path):
    # One refined root cell and eight leaves. Negative zero encodes child 0.
    path.write_bytes(struct.pack("=6if i8f", 1, 1, 1, 2, 9, 1, -0.0, 8, *range(1, 9)))


class TestPipeline(unittest.TestCase):
    def setUp(self):
        ARTIFACTS.mkdir(exist_ok=True)
        self.root = Path(tempfile.mkdtemp(prefix="case-", dir=ARTIFACTS))
        # Never execute deletion, including the production cleanup paths.
        self.remove_tree = patch.object(pipeline.shutil, "rmtree").start()
        self.remove_file = patch.object(Path, "unlink").start()
        self.remove_empty = patch.object(Path, "rmdir").start()
        self.addCleanup(patch.stopall)

    def test_soc_validation_and_truncation(self):
        path = self.root / "test.soc"
        fixture_soc(path)
        self.assertEqual(inspect_soc(path)["level_counts"], [1, 8])
        path.write_bytes(path.read_bytes()[:-4])
        with self.assertRaises(ValueError):
            inspect_soc(path)

    def test_soc_bad_level_count(self):
        path = self.root / "test.soc"
        fixture_soc(path)
        with path.open("r+b") as handle:
            handle.seek(28)
            handle.write(struct.pack("=i", 7))
        with self.assertRaises(ValueError):
            inspect_soc(path)

    def test_soc_validation_reads_only_header_and_counts(self):
        path = self.root / "test.soc"
        fixture_soc(path)
        stream = io.BytesIO(path.read_bytes())
        with patch.object(Path, "open", return_value=stream), patch.object(stream, "read", wraps=stream.read) as read:
            inspect_soc(path)
            self.assertEqual([call.args[0] for call in read.call_args_list], [20, 4, 4])

    def test_keep_requires_individual_snapshots(self):
        base = ["--share", "abc", "--temp-dir", "scratch", "--output", "soc"]
        with self.assertRaises(SystemExit), patch("sys.stderr", new=io.StringIO()):
            pipeline.parse_args(base + ["--range", "1", "3", "--keep-ramses"])
        args = pipeline.parse_args(base + ["--snapshots", "1", "3", "--keep-ramses"])
        self.assertTrue(args.keep_ramses)
        args = pipeline.parse_args(base + ["--range", "3", "1"])
        self.assertEqual(args.snapshots, [3, 2, 1])
        self.assertFalse(args.keep_ramses)

    def test_share_and_path_parsing(self):
        self.assertEqual(downloader.share_id("https://sid.erda.dk/cgi-sid/ls.py?share_id=abc"), "abc")
        self.assertEqual(downloader.share_id("https://sid.erda.dk/share_redirect/abc/"), "abc")
        for value in ["../escape", "/absolute", "%2e%2e/escape"]:
            with self.assertRaises(ValueError):
                downloader.safe_relative(value)
        parser = downloader.Listing()
        parser.feed('<a class="fileicon" href="/share_redirect/abc/output_00001/info_00001.txt">file</a>')
        self.assertEqual(len(parser.files), 1)

    def test_listing_failure_is_not_success(self):
        with patch.object(downloader, "request", side_effect=OSError("network")), patch.object(threading.Event, "wait", return_value=False):
            with self.assertRaises(OSError):
                downloader.listing_files("abc", "output_00001", threading.Event())
        response = io.BytesIO(b"<html>Share unavailable</html>")
        with patch.object(downloader, "request", return_value=response):
            with self.assertRaises(RuntimeError):
                downloader.listing_files("abc", "output_00001", threading.Event())

    def test_transfer_checks_length_and_budget(self):
        def response():
            handle = io.BytesIO(b"short")
            handle.headers = {"Content-Length": "20"}
            return handle
        budget = downloader.TransferBudget(0, 1000, 0, self.root)
        path = self.root / "raw"
        with patch.object(downloader, "request", side_effect=lambda url: response()), patch.object(threading.Event, "wait", return_value=False):
            with self.assertRaises(OSError):
                downloader.transfer("fake", path, threading.Event(), budget)
        self.assertFalse(path.exists())
        self.assertTrue(path.with_name("raw.part").exists())
        with self.assertRaises(RuntimeError):
            downloader.TransferBudget(0, 2, 0, self.root).charge(3)

    def test_manifest_resume_and_ramses_completeness(self):
        files = {f"output_00001/{name}": f"https://fake/{name}" for name in ["info_00001.txt", "amr_00001.out00001", "hydro_00001.out00001"]}
        payloads = {"info_00001.txt": b"ncpu = 1\n", "amr_00001.out00001": b"amr", "hydro_00001.out00001": b"hydro"}
        def transfer(url, destination, stop, budget):
            payload = payloads[destination.name]
            destination.write_bytes(payload)
            return len(payload)
        with patch.object(downloader, "listing_files", return_value=files), patch.object(downloader, "transfer", side_effect=transfer) as mocked:
            directory = downloader.download_snapshot("abc", 1, self.root, 2, 1024**2, 0, threading.Event())
            self.assertEqual(mocked.call_count, 3)
            downloader.download_snapshot("abc", 1, self.root, 2, 1024**2, 0, threading.Event())
            self.assertEqual(mocked.call_count, 3)
        self.assertTrue(json.loads((directory / "download.json").read_text())["complete"])
        with self.assertRaises(ValueError):
            downloader.validate_ramses(directory, 1, {})

    def test_atomic_completion_and_cleanup_gate(self):
        raw = self.root / "output_00001"
        raw.mkdir()
        output = self.root / "output_00001.soc"
        def convert(source, destination, GPU):
            fixture_soc(Path(destination))
            self.assertFalse(output.exists())
            return {"density_units": "g/cm**3"}
        fake_ot = SimpleNamespace(YT2SOC_RAMSES=convert)
        with patch.dict(sys.modules, {"ramses_to_soc.ot": fake_ot}), patch.object(converter, "preflight", return_value=False):
            converter.main(["--platform", "0", "--device", "0", "--input", str(raw), "--output", str(output)])
        self.assertTrue(pipeline.completed(output))
        with patch.object(pipeline.shutil, "rmtree") as cleanup:
            with self.assertRaises(FileNotFoundError):
                pipeline.cleanup_snapshot(raw, self.root, output, "abc", "")
            cleanup.assert_not_called()
            write_json(raw / "download.json", {"complete": True, "share_id": "abc", "directory": raw.name, "files": {}})
            pipeline.cleanup_snapshot(raw, self.root, output, "abc", "")
            cleanup.assert_called_once_with(raw)
        self.assertTrue(raw.exists())
        self.assertFalse(output.with_suffix(".soc.json").exists())

    def test_failed_conversion_keeps_partial_unpromoted(self):
        output = self.root / "output_00002.soc"
        def fail(source, destination, GPU):
            fixture_soc(Path(destination))
            raise RuntimeError("Conversion interrupted after hierarchy construction")
        with patch.dict(sys.modules, {"ramses_to_soc.ot": SimpleNamespace(YT2SOC_RAMSES=fail)}), patch.object(converter, "preflight", return_value=False):
            with self.assertRaises(RuntimeError):
                converter.main(["--platform", "0", "--device", "0", "--input", str(self.root), "--output", str(output)])
        self.assertFalse(output.exists())
        self.assertFalse(output.with_suffix(".soc.json").exists())
        self.assertTrue(output.with_name(output.name + ".part").exists())

    def test_failed_preflight_prevents_downloads(self):
        args = pipeline.parse_args(["--share", "abc", "--temp-dir", str(self.root / "raw"), "--output", str(self.root / "soc"), "--snapshots", "1", "2"])
        with patch.object(pipeline, "available_memory", return_value=1024 * pipeline.GIB), patch.object(pipeline.subprocess, "run", side_effect=RuntimeError("No OpenCL platform")), patch.object(pipeline, "download_snapshot") as download:
            with self.assertRaises(RuntimeError):
                pipeline.run(args)
            download.assert_not_called()

    def test_conversion_failure_bounds_downloads(self):
        args = pipeline.parse_args(["--share", "abc", "--temp-dir", str(self.root / "raw"), "--output", str(self.root / "soc"), "--snapshots", "1", "2", "3", "--max-staged", "1"])
        def fail(directory, output, device, args, stop):
            stop.set()
            raise RuntimeError("Synthetic conversion failure")
        with patch.object(pipeline, "available_memory", return_value=1024 * pipeline.GIB), patch.object(pipeline.subprocess, "run"), patch.object(pipeline, "check_space"), patch.object(pipeline, "download_snapshot", return_value=self.root) as download, patch.object(pipeline, "convert", side_effect=fail):
            with self.assertRaises(RuntimeError):
                pipeline.run(args)
            self.assertEqual(download.call_count, 1)

    def test_failure_stops_overlapping_download(self):
        args = pipeline.parse_args(["--share", "abc", "--temp-dir", str(self.root / "raw"), "--output", str(self.root / "soc"), "--range", "1", "3"])
        second_started = threading.Event()
        def fail(directory, output, device, args, stop):
            if not second_started.wait(2):
                raise RuntimeError("Test did not overlap downloads")
            stop.set()
            raise RuntimeError("Synthetic conversion failure")
        def download(identifier, snapshot, root, workers, limit, reserve, stop, share_directory):
            if snapshot == 2:
                second_started.set()
                self.assertTrue(stop.wait(2))
                raise RuntimeError("Active download observed conversion failure")
            return self.root
        with patch.object(pipeline, "available_memory", return_value=1024 * pipeline.GIB), patch.object(pipeline.subprocess, "run"), patch.object(pipeline, "check_space"), patch.object(pipeline, "download_snapshot", side_effect=download) as mocked, patch.object(pipeline, "convert", side_effect=fail):
            with self.assertRaises(RuntimeError):
                pipeline.run(args)
            self.assertEqual(mocked.call_count, 2)

    def test_default_cleanup_and_explicit_keep(self):
        raw = self.root / "output_00001"
        raw.mkdir()
        logs = self.root / "logs"
        logs.mkdir()
        output = self.root / "output_00001.soc"
        args = SimpleNamespace(ram_per_build_gib=1, cpu_threads=1, identifier="abc", share_directory="", output=self.root, scratch=self.root, work_soc=self.root, keep_ramses=False, publication_failed=threading.Event())
        process = SimpleNamespace(poll=lambda: 0, returncode=0)
        with patch.object(pipeline, "available_memory", return_value=1024 * pipeline.GIB), patch.object(pipeline.subprocess, "Popen") as popen, patch.object(pipeline, "completed", return_value=True), patch.object(pipeline, "publish_soc"), patch.object(pipeline, "remove_staged_soc"), patch.object(pipeline, "cleanup_snapshot") as cleanup:
            popen.return_value.__enter__.return_value = process
            pipeline.convert(raw, output, (0, 0), args, threading.Event())
            cleanup.assert_called_once()
            args.keep_ramses = True
            cleanup.reset_mock()
            pipeline.convert(raw, output, (0, 0), args, threading.Event())
            cleanup.assert_not_called()

    def workspace_fixture(self):
        output = self.root / "permanent"
        output.mkdir()
        args = pipeline.parse_args(["--share", "abc", "--output", str(output), "--temp-dir", str(self.root / "work"), "--snapshots", "1"])
        args.output = output
        args.workspace = self.root / "work"
        args.scratch = args.workspace / "raw"
        args.work_soc = args.workspace / "soc"
        args.publication_failed = threading.Event()
        args.min_free_gib = 0
        pipeline.prepare_workspace(args)
        (output / "logs").mkdir()
        staged = args.work_soc / "output_00001.soc"
        fixture_soc(staged)
        return args, staged, output / staged.name

    def test_default_workspace_is_inside_output_and_removed(self):
        args = pipeline.parse_args(["--share", "abc", "--output", str(self.root / "out"), "--snapshots", "1"])
        with patch.object(pipeline, "process_snapshots"):
            pipeline.run(args)
        self.assertEqual(args.workspace, args.output / ".work")
        self.assertEqual(args.scratch, args.output / ".work" / "raw")
        self.assertEqual(args.work_soc, args.output / ".work" / "soc")
        self.remove_tree.assert_called_once_with(args.workspace)

    def test_publish_without_sidecar_keeps_source_until_cleanup(self):
        args, staged, output = self.workspace_fixture()
        with patch.object(pipeline, "sync_directory") as sync:
            pipeline.publish_soc(staged, output, args)
            sync.assert_called_once_with(output.parent)
        self.assertEqual(output.read_bytes(), staged.read_bytes())
        self.assertTrue(pipeline.completed(output))
        self.assertFalse(output.with_suffix(".soc.json").exists())
        self.assertTrue(staged.exists())
        self.remove_file.assert_not_called()
        pipeline.remove_staged_soc(staged, output, args)
        self.assertEqual(self.remove_file.call_count, 1)

    def test_existing_soc_without_sidecar_skips_processing(self):
        args, staged, output = self.workspace_fixture()
        fixture_soc(output)
        with patch.object(pipeline, "available_memory", return_value=1024 * pipeline.GIB), patch.object(pipeline.subprocess, "run"), patch.object(pipeline.subprocess, "Popen") as launch, patch.object(pipeline, "download_snapshot") as download, patch.object(pipeline, "check_space") as space:
            pipeline.run(args)
            launch.assert_not_called()
            download.assert_not_called()
            space.assert_not_called()
        self.assertFalse(output.with_suffix(".soc.json").exists())

    def test_old_sidecar_is_ignored_and_untouched(self):
        output = self.root / "output_00001.soc"
        fixture_soc(output)
        sidecar = output.with_suffix(".soc.json")
        sidecar.write_text("old or invalid metadata")
        self.assertTrue(pipeline.completed(output))
        self.assertEqual(sidecar.read_text(), "old or invalid metadata")

    def test_partial_and_truncated_files_are_not_complete(self):
        partial = self.root / "output_00001.soc.part"
        fixture_soc(partial)
        self.assertFalse(pipeline.completed(partial))
        output = self.root / "output_00001.soc"
        output.write_bytes(b"truncated")
        with self.assertRaises(ValueError):
            pipeline.completed(output)

    def test_failed_copy_retains_workspace_and_staged_soc(self):
        args, staged, output = self.workspace_fixture()
        with patch.object(pipeline, "available_memory", return_value=1024 * pipeline.GIB), patch.object(pipeline.shutil, "copyfile", side_effect=OSError("quota exceeded")), patch.object(pipeline, "cleanup_snapshot") as cleanup, patch.object(pipeline.subprocess, "Popen") as launch:
            with self.assertRaises(OSError):
                pipeline.convert(args.scratch / "output_00001", output, (0, 0), args, threading.Event())
            cleanup.assert_not_called()
            launch.assert_not_called()
        self.assertTrue(args.publication_failed.is_set())
        self.assertFalse(pipeline.cleanup_workspace(args))
        self.assertTrue(staged.exists())
        self.assertFalse(output.exists())
        self.remove_tree.assert_not_called()
        self.remove_file.assert_not_called()

    def test_truncated_copy_is_not_published(self):
        args, staged, output = self.workspace_fixture()
        def truncated(source, destination):
            destination.write_bytes(source.read_bytes()[:20])
        with patch.object(pipeline.shutil, "copyfile", side_effect=truncated):
            with self.assertRaises(ValueError):
                pipeline.publish_soc(staged, output, args)
        self.assertFalse(output.exists())
        self.assertTrue(staged.exists())
        self.assertFalse(pipeline.cleanup_workspace(args))
        self.remove_tree.assert_not_called()

    def test_handled_failure_cleans_owned_workspace_and_preserves_log(self):
        args = pipeline.parse_args(["--share", "abc", "--output", str(self.root / "out"), "--temp-dir", str(self.root / "work"), "--snapshots", "1"])
        def fail(args):
            (args.work_soc / "output_00001.soc.part").write_bytes(b"incomplete")
            raise RuntimeError("failed conversion")
        with patch.object(pipeline, "process_snapshots", side_effect=fail):
            with self.assertRaises(RuntimeError):
                pipeline.run(args)
        self.remove_tree.assert_called_once_with(args.workspace)
        self.assertIn("failed conversion", (args.output / "logs" / "last_failure.json").read_text())

    def test_handled_interruption_cleans_owned_workspace(self):
        args = pipeline.parse_args(["--share", "abc", "--output", str(self.root / "out"), "--snapshots", "1"])
        with patch.object(pipeline, "process_snapshots", side_effect=KeyboardInterrupt("stop")):
            with self.assertRaises(KeyboardInterrupt):
                pipeline.run(args)
        self.remove_tree.assert_called_once_with(args.workspace)

    def test_keep_raw_retains_workspace(self):
        args = pipeline.parse_args(["--share", "abc", "--output", str(self.root / "out"), "--snapshots", "1", "--keep-ramses"])
        with patch.object(pipeline, "process_snapshots"):
            pipeline.run(args)
        self.remove_tree.assert_not_called()

    def test_unowned_workspace_is_never_adopted_or_deleted(self):
        work = self.root / "existing"
        work.mkdir()
        (work / "research.dat").write_bytes(b"preserve")
        args = pipeline.parse_args(["--share", "abc", "--output", str(self.root / "out"), "--temp-dir", str(work), "--snapshots", "1"])
        with self.assertRaises(RuntimeError):
            pipeline.run(args)
        self.assertEqual((work / "research.dat").read_bytes(), b"preserve")
        self.remove_tree.assert_not_called()

    def test_copy_restart_skips_downloading_and_conversion(self):
        args, staged, output = self.workspace_fixture()
        with patch.object(pipeline, "available_memory", return_value=1024 * pipeline.GIB), patch.object(pipeline.subprocess, "run"), patch.object(pipeline.subprocess, "Popen") as launch, patch.object(pipeline, "download_snapshot") as download, patch.object(pipeline, "check_space") as space:
            pipeline.process_snapshots(args)
            launch.assert_not_called()
            download.assert_not_called()
            space.assert_not_called()
        self.assertTrue(pipeline.completed(output))

    def test_publication_flush_failure_keeps_staging(self):
        args, staged, output = self.workspace_fixture()
        with patch.object(pipeline, "available_memory", return_value=1024 * pipeline.GIB), patch.object(pipeline, "sync_directory", side_effect=OSError("directory flush failed")):
            with self.assertRaises(OSError):
                pipeline.convert(args.scratch / "output_00001", output, (0, 0), args, threading.Event())
        self.assertTrue(output.exists())
        self.assertFalse(pipeline.cleanup_workspace(args))
        self.assertTrue(staged.exists())
        self.remove_tree.assert_not_called()

    def test_partial_workspace_initialization_is_cleaned(self):
        args = pipeline.parse_args(["--share", "abc", "--output", str(self.root / "out"), "--snapshots", "1"])
        real_mkdir = Path.mkdir
        def fail_soc_directory(path, *values, **options):
            if path.name == "soc" and path.parent.name == ".work":
                raise OSError("cannot create SOC staging")
            return real_mkdir(path, *values, **options)
        with patch.object(Path, "mkdir", new=fail_soc_directory):
            with self.assertRaises(OSError):
                pipeline.run(args)
        self.remove_tree.assert_called_once_with(args.workspace)
        self.assertIn("cannot create SOC staging", (args.output / "logs" / "last_failure.json").read_text())


if __name__ == "__main__":
    unittest.main()
