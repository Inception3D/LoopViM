"""Checked archive extraction and transactional preparation outputs."""

from __future__ import annotations

import hashlib
import fcntl
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import zipfile
import uuid


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def identity(path):
    path = Path(path).resolve()
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    digest = hashlib.sha256()
    for item in files:
        info = item.stat()
        digest.update(
            json.dumps(
                [str(item.relative_to(path)) if item != path else ".", info.st_size, info.st_mtime_ns],
                separators=(",", ":"),
            ).encode()
        )
    return {"path": str(path), "files": len(files), "stat_sha256": digest.hexdigest()}


def safe_name(name):
    name = name.removeprefix("./")
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Unsafe archive member: {name!r}")
    return path


def _archive_target(root, name):
    if root.is_symlink():
        raise ValueError("Archive destination must not be a symlink")
    target = root / name
    for candidate in (target, *target.parents):
        if candidate.is_symlink():
            raise ValueError(f"Symlink in archive destination: {candidate}")
        if candidate == root:
            break
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Archive destination escapes output root")
    if target.name.startswith(".preparation-") or target.name.endswith(".preparation-part"):
        raise ValueError("Archive member conflicts with preparation control files")
    return target


def _copy_member(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != sha256(target):
            raise ValueError(f"Conflicting archive member: {target}")
        return
    temporary = target.with_name("." + target.name + ".preparation-part")
    if temporary.is_symlink():
        raise ValueError(f"Symlink in extraction temporary file: {temporary}")
    if temporary.exists():
        temporary.unlink()
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "wb") as output:
        shutil.copyfileobj(source, output, length=8 << 20)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, target)


def extract_archive(archive, output, *, allowed=None):
    """Extract regular files only, rejecting traversal, links and conflicting members."""
    output = Path(output)
    count = 0
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as handle:
            for member in handle.infolist():
                name = safe_name(member.filename)
                if (member.external_attr >> 16) & 0o170000 == 0o120000:
                    raise ValueError(f"Archive symlink rejected: {name}")
                if member.is_dir():
                    continue
                if allowed and not allowed(name):
                    continue
                with handle.open(member) as stream:
                    _copy_member(stream, _archive_target(output, name))
                count += 1
    else:
        with tarfile.open(archive, "r:*") as handle:
            for member in handle:
                name = safe_name(member.name)
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"Non-regular archive member rejected: {name}")
                if allowed and not allowed(name):
                    continue
                with handle.extractfile(member) as stream:
                    _copy_member(stream, _archive_target(output, name))
                count += 1
    return count


def output_records(root):
    return {
        str(p.relative_to(root)): {"size": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted(Path(root).rglob("*"))
        if p.is_file() and p.name not in (".preparation-complete.json", ".preparation-pending.json")
    }


def transaction(output, specification, inputs, operation, *, resume=False):
    """Publish a completed directory; explicitly resume only identified staging."""
    output = Path(output).resolve()
    sources = [Path(p).resolve() for p in inputs if p is not None]
    for source in sources:
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("Input and output must be separate, non-nested paths")
        if not source.exists():
            raise FileNotFoundError(source)
    expected = {"schema": 1, "specification": specification, "inputs": [identity(p) for p in sources]}
    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.with_name(output.name + ".preparation.lock")
    descriptor = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, "r+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Preparation is already running for {output}") from error
        return _transaction_locked(output, expected, sources, operation, resume=resume)


def _transaction_locked(output, expected, sources, operation, *, resume):
    receipt = output / ".preparation-complete.json"
    if output.exists():
        if not resume or not receipt.is_file():
            raise FileExistsError(f"Use a new output directory; incomplete/existing output: {output}")
        recorded = json.loads(receipt.read_text())
        if any(recorded.get(k) != v for k, v in expected.items()):
            raise ValueError("Preparation inputs or options changed; use a new output directory")
        if recorded["files"] != output_records(output):
            raise ValueError("Prepared output changed or is incomplete")
        return {"status": "already_complete", "output": str(output)}
    staging = output.with_name(output.name + ".partial")
    pending = staging / ".preparation-pending.json"
    if staging.exists() or staging.is_symlink():
        if not resume:
            raise FileExistsError(f"Interrupted preparation exists; use --resume: {staging}")
        if staging.is_symlink() or any(path.is_symlink() for path in staging.rglob("*")):
            raise ValueError("Symlinks are not permitted in resumed staging")
        if not pending.is_file() or json.loads(pending.read_text()) != expected:
            raise ValueError("Interrupted preparation has missing or mismatched input identity")
        if expected["specification"].get("stage") not in ("download", "extract"):
            # Upstream converters skip some existing files without validating them.
            # Restart these stages from inputs, preserving the old attempt separately.
            os.rename(staging, staging.with_name(staging.name + ".failed-" + uuid.uuid4().hex[:12]))
            staging.mkdir()
            pending.write_text(json.dumps(expected, indent=2) + "\n")
    else:
        staging.mkdir()
        pending.write_text(json.dumps(expected, indent=2) + "\n")
    operation(staging)
    files = output_records(staging)
    if not files or any(name.endswith(".preparation-part") for name in files):
        raise ValueError("Preparation is empty or has unfinished extraction files")
    if expected["inputs"] != [identity(p) for p in sources]:
        raise RuntimeError("Input files changed during preparation")
    (staging / receipt.name).write_text(json.dumps({**expected, "files": files}, indent=2) + "\n")
    pending.unlink()
    os.rename(staging, output)
    return {"status": "complete", "output": str(output), "files": len(files)}
