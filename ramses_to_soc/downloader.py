"""ERDA HTML listings, bounded parallel transfers and restart manifests."""
import concurrent.futures
import http.client
import json
import re
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser
from pathlib import Path, PurePosixPath

from .common import log, write_json

BASE = "https://sid.erda.dk"


def share_id(value):
    if "://" in value:
        url = urllib.parse.urlparse(value)
        if url.scheme != "https" or url.hostname != "sid.erda.dk":
            raise ValueError("Expected an HTTPS sid.erda.dk share link")
        query = urllib.parse.parse_qs(url.query)
        value = query.get("share_id", [""])[0]
        if not value:
            parts = url.path.strip("/").split("/")
            if len(parts) >= 2 and parts[0] in {"share_redirect", "sharelink"}:
                value = parts[1]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Cannot extract ERDA share ID; provide the ID directly")
    return value


def safe_relative(value):
    path = PurePosixPath(urllib.parse.unquote(value))
    if path.is_absolute() or ".." in path.parts or not path.parts or "\\" in str(path):
        raise ValueError(f"Unsafe ERDA path: {value!r}")
    return str(path)


class Listing(HTMLParser):
    def __init__(self):
        super().__init__()
        self.files = []
        self.directories = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        href = attrs.get("href", "").replace("\u00a4t_dir", "&current_dir")
        classes = attrs.get("class", "").split()
        if tag == "a" and "fileicon" in classes:
            self.files.append(href)
        if tag == "a" and "directoryicon" in classes:
            self.directories.append(href)


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "ramses-to-soc/0.1"}), timeout=120)


def listing_files(identifier, start, stop):
    queue, visited, files = [start], set(), {}
    prefix = f"/share_redirect/{identifier}/"
    while queue:
        if stop.is_set():
            raise RuntimeError("Stopped because a conversion failed")
        current = queue.pop()
        if current in visited:
            continue
        visited.add(current)
        url = BASE + "/cgi-sid/ls.py?" + urllib.parse.urlencode({"share_id": identifier, "current_dir": current, "flags": "f"})
        for attempt in range(3):
            try:
                with request(url) as response:
                    html = response.read().decode("utf-8", errors="replace")
                break
            except (OSError, urllib.error.URLError):
                if attempt == 2:
                    raise
                if stop.wait(5 * (attempt + 1)):
                    raise RuntimeError("Download stopped")
        parser = Listing()
        parser.feed(html)
        if not parser.files and not parser.directories:
            raise RuntimeError(f"Empty or unrecognized ERDA listing: {current}")
        for href in parser.files:
            if not href.startswith(prefix):
                raise ValueError("Unexpected ERDA download link")
            relative = safe_relative(href[len(prefix):])
            if not relative.startswith(start + "/"):
                raise ValueError("File outside selected snapshot")
            files[relative] = urllib.parse.urljoin(BASE, href)
        for href in parser.directories:
            query = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
            child = query.get("current_dir", [""])[0]
            if child in {"", ".", "./"}:
                continue
            child = safe_relative(child)
            if child.startswith(start + "/") and child not in visited:
                queue.append(child)
    if not files:
        raise RuntimeError(f"No RAMSES files found in {start}")
    return files


class TransferBudget:
    def __init__(self, used, limit, reserve, root):
        self.used, self.limit, self.reserve, self.root = used, limit, reserve, root
        self.lock = threading.Lock()
        self.network_bytes = 0

    def charge(self, size):
        with self.lock:
            if self.used + size > self.limit:
                raise RuntimeError("Snapshot exceeds --snapshot-budget-gib")
            if shutil.disk_usage(self.root).free < self.reserve + size:
                raise RuntimeError("Scratch free-space reserve reached")
            self.used += size
            self.network_bytes += size


def transfer(url, destination, stop, budget):
    part = destination.with_name(destination.name + ".part")
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        if stop.is_set():
            raise RuntimeError("Download stopped")
        try:
            old_size = part.stat().st_size if part.exists() else 0
            with request(url) as response, part.open("wb") as handle:
                with budget.lock:
                    budget.used -= old_size
                content_type = response.headers.get("Content-Type", "").lower()
                if "text/html" in content_type:
                    raise ValueError("ERDA returned HTML instead of a RAMSES file")
                expected = response.headers.get("Content-Length")
                count = 0
                while True:
                    if stop.is_set():
                        raise RuntimeError("Download stopped")
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    budget.charge(len(chunk))
                    handle.write(chunk)
                    count += len(chunk)
                if expected is not None and count != int(expected):
                    raise OSError("Incomplete HTTP response")
            part.replace(destination)
            return count
        except (OSError, urllib.error.URLError, http.client.IncompleteRead):
            if attempt == 2:
                raise
            if stop.wait(5 * (attempt + 1)):
                raise RuntimeError("Download stopped")


def validate_ramses(directory, snapshot, downloaded):
    info = directory / f"info_{snapshot:05d}.txt"
    match = re.search(r"^\s*ncpu\s*=\s*(\d+)", info.read_text(), re.MULTILINE)
    if not match or int(match[1]) < 1:
        raise ValueError("Missing or invalid ncpu in RAMSES info file")
    for kind in ["amr", "hydro"]:
        for rank in range(1, int(match[1]) + 1):
            name = f"{kind}_{snapshot:05d}.out{rank:05d}"
            if downloaded.get(name, 0) <= 0 or not (directory / name).is_file():
                raise ValueError(f"Missing or empty RAMSES file: {name}")


def download_snapshot(identifier, snapshot, root, workers, limit, reserve, stop, share_directory=""):
    name = f"output_{snapshot:05d}"
    start = f"{share_directory}/{name}" if share_directory else name
    files = listing_files(identifier, start, stop)
    directory = root / name
    directory.mkdir(exist_ok=True)
    manifest_path = directory / "download.json"
    if not manifest_path.exists() and any(directory.iterdir()):
        raise RuntimeError(f"Refusing to adopt a nonempty snapshot directory without a pipeline manifest: {directory}")
    identity = {"share_id": identifier, "directory": start}
    manifest = {**identity, "files": {}}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if any(manifest.get(k) != v for k, v in identity.items()):
            raise ValueError("Scratch snapshot belongs to another ERDA source")
    jobs = []
    for relative, url in files.items():
        local = safe_relative(relative[len(start) + 1:])
        destination = directory / local
        if not destination.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Destination escapes snapshot directory")
        size = manifest["files"].get(local)
        if size is None or not destination.exists() or destination.stat().st_size != size:
            jobs.append((local, url, destination))
    # Targeted scan of this one snapshot only, including interrupted .part files.
    used = sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())
    if used > limit:
        raise RuntimeError("Existing snapshot exceeds --snapshot-budget-gib")
    budget = TransferBudget(used, limit, reserve, root)
    manifest["complete"] = False
    write_json(manifest_path, manifest)
    started = time.monotonic()
    last_checkpoint = started
    log(f"{name}: {len(files)} remote files; {len(jobs)} transfers needed; workers={workers}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        jobs = iter(jobs)
        exhausted = False
        try:
            while pending or not exhausted:
                if stop.is_set():
                    raise RuntimeError("Download stopped after failure")
                while not exhausted and len(pending) < workers * 2:
                    job = next(jobs, None)
                    if job is None:
                        exhausted = True
                        break
                    local, url, destination = job
                    pending[pool.submit(transfer, url, destination, stop, budget)] = local
                done, _ = concurrent.futures.wait(pending, timeout=30, return_when=concurrent.futures.FIRST_COMPLETED)
                for future in done:
                    local = pending.pop(future)
                    manifest["files"][local] = future.result()
                # Avoid one fsync and a growing JSON rewrite per RAMSES file.
                if time.monotonic() - last_checkpoint >= 5:
                    write_json(manifest_path, manifest)
                    last_checkpoint = time.monotonic()
                if time.monotonic() - started >= 30:
                    log(f"{name}: {len(pending)} queued/active; transferred {budget.network_bytes / 2**30:.2f} GiB")
                    started = time.monotonic()
        except BaseException:
            stop.set()
            for future in pending:
                future.cancel()
            write_json(manifest_path, manifest)
            raise
    validate_ramses(directory, snapshot, manifest["files"])
    manifest["complete"] = True
    write_json(manifest_path, manifest)
    log(f"{name}: download complete")
    return directory
