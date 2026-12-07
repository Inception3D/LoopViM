"""Explicit downloads and non-destructive extraction of dataset archives."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def download_file(url, destination, *, sha256=None, timeout=60):
    """Resume a matching HTTP entity; publish only a complete validated download."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock = destination.with_name(destination.name + ".download.lock")
    if lock.is_symlink():
        raise ValueError("Download lock must not be a symlink")
    with lock.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another process is downloading this artifact") from error
        return _download_file(url, destination, sha256=sha256, timeout=timeout)


def _download_file(url, destination, *, sha256=None, timeout=60):
    destination = Path(destination)
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in {"https", "http"} or parsed.username or parsed.password:
        raise ValueError("Use an HTTP(S) download URL without embedded credentials")
    if sha256 is not None:
        if not re.fullmatch(r"[0-9a-fA-F]{64}", sha256):
            raise ValueError("Expected SHA256 must contain 64 hexadecimal digits")
        sha256 = sha256.lower()
    identity = hashlib.sha256(url.encode()).hexdigest()
    receipt = destination.with_name(destination.name + ".download.json")
    if destination.is_symlink():
        raise ValueError("Download destination must not be a symlink")
    if destination.exists():
        actual = sha256_file(destination)
        if sha256 is not None:
            if actual != sha256:
                raise ValueError("Existing download SHA256 mismatch")
        else:
            saved = json.loads(receipt.read_text()) if receipt.exists() else {}
            if saved.get("url_identity") != identity or saved.get("sha256") != actual:
                raise FileExistsError("Existing download has no matching identity; use a new destination")
        return {"path": str(destination), "sha256": actual, "reused": True}
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    metadata = destination.with_name(destination.name + ".part.json")
    if partial.is_symlink() or metadata.is_symlink() or receipt.is_symlink():
        raise ValueError("Download state must not be a symlink")
    saved = json.loads(metadata.read_text()) if metadata.exists() else {}
    offset = partial.stat().st_size if partial.exists() else 0
    if offset and saved.get("url_identity") != identity:
        raise ValueError("Partial download belongs to a different URL; use a new destination")
    headers = {}
    if offset and saved.get("validator"):
        headers = {"Range": f"bytes={offset}-", "If-Range": saved["validator"]}
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        append = bool(offset and response.status == 206 and headers)
        if response.status == 206:
            prefix = f"bytes {offset if append else 0}-"
            if not response.headers.get("Content-Range", "").startswith(prefix):
                raise ValueError("Server returned an unexpected download range")
        etag = response.headers.get("ETag")
        validator = etag if etag and not etag.startswith("W/") else response.headers.get("Last-Modified")
        if append and validator != saved.get("validator"):
            raise ValueError("Download entity changed during resume")
        _json(metadata, {"url_identity": identity, "validator": validator})
        expected = response.headers.get("Content-Length")
        start = offset if append else 0
        with partial.open("ab" if append else "wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        if expected is not None and partial.stat().st_size != start + int(expected):
            raise ValueError("Incomplete download; partial bytes retained for resume")
    actual = sha256_file(partial)
    if sha256 is not None and actual != sha256:
        raise ValueError("Download SHA256 mismatch; destination was not published")
    os.replace(partial, destination)
    _json(receipt, {"url_identity": identity, "sha256": actual, "size": destination.stat().st_size})
    metadata.unlink(missing_ok=True)
    return {"path": str(destination), "sha256": actual, "reused": False}


def _destination(root, name):
    if "\\" in name or "\x00" in name:
        raise ValueError(f"Unsupported archive member: {name!r}")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Archive member escapes its output directory: {name!r}")
    if ".preparation" in relative.parts:
        raise ValueError("Archive member collides with preparation receipts")
    path = root / relative
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Archive member follows an external symlink: {name!r}")
    for parent in (path, *path.parents):
        if parent == root.parent:
            break
        if parent.is_symlink():
            raise ValueError(f"Archive output contains a symlink: {name!r}")
    return path


def extract_archive(archive, output_root):
    """Extract regular files atomically; existing differing files are never overwritten."""
    archive, output_root = Path(archive), Path(output_root)
    if output_root.is_symlink():
        raise ValueError("Extraction root must not be a symlink")
    archive_hash = sha256_file(archive)
    receipt = output_root / ".preparation" / f"archive-{archive_hash}.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        for name, expected in saved["files"].items():
            target = _destination(output_root, name)
            if not target.is_file() or sha256_file(target) != expected:
                raise ValueError(f"Extracted file changed or is missing: {name}")
        return {"archive_sha256": archive_hash, "files": len(saved["files"]), "reused": True}
    output_root.mkdir(parents=True, exist_ok=True)
    files = {}

    def write_file(name, stream):
        target = _destination(output_root, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".extract-", dir=target.parent)
        temporary = Path(temporary)
        try:
            with os.fdopen(fd, "wb") as out:
                shutil.copyfileobj(stream, out, length=1024 * 1024)
            digest = sha256_file(temporary)
            try:
                os.link(temporary, target)
            except FileExistsError:
                if target.is_symlink() or not target.is_file() or sha256_file(target) != digest:
                    raise FileExistsError(f"Archive conflicts with existing file: {name}") from None
            files[name] = digest
        finally:
            temporary.unlink(missing_ok=True)

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as stream:
            for member in stream.infolist():
                _destination(output_root, member.filename)
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError("Archive symlinks are not supported")
                if not member.is_dir():
                    with stream.open(member) as data:
                        write_file(member.filename, data)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as stream:
            for member in stream:
                _destination(output_root, member.name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError("Archive links and special files are not supported")
                with stream.extractfile(member) as data:
                    write_file(member.name, data)
    else:
        raise ValueError(f"Unsupported archive type: {archive.name}")
    if not files:
        raise ValueError("Archive contains no regular files")
    _json(receipt, {"archive_sha256": archive_hash, "files": files})
    return {"archive_sha256": archive_hash, "files": len(files), "reused": False}
