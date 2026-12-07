# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Receipt-checked downloads and non-destructive archive extraction."""

from pathlib import Path

from dvlt.data.preparation.transfers import download_file, extract_archive
from wai_processing.utils.parallel import parallel_threads


def download(out_folder, filename, link, no_check_certificate=False):
    if no_check_certificate:
        raise ValueError("TLS certificate verification must remain enabled")
    if Path(filename).name != filename:
        raise ValueError("Download filenames must be single path components")
    return download_file(link, Path(out_folder) / filename)


def parallel_download(out_folder, links, n_workers=8, no_check_certificate=False):
    if isinstance(links, list):
        links = {link.rsplit("/", 1)[-1]: link for link in links}
    if not isinstance(links, dict):
        raise TypeError("links must be a list or filename-to-URL mapping")
    args = [(out_folder, name, link, no_check_certificate) for name, link in links.items()]
    return parallel_threads(download, args, workers=n_workers, star_args=True, front_num=0)


def extract_single_zip_archive(zip_path, output_dir):
    extract_archive(zip_path, output_dir)
    return True


def extract_single_tar_archive(tar_path, output_dir):
    extract_archive(tar_path, output_dir)
    return True


def _extract_archives(target_dir, output_dir, n_workers, suffixes):
    target_dir = Path(target_dir)
    output_dir = Path(output_dir) if output_dir is not None else target_dir / "extracted"
    archives = sorted(path for path in target_dir.iterdir() if path.name.endswith(suffixes))
    if not archives:
        raise FileNotFoundError(f"No archives found in {target_dir}")
    parallel_threads(
        extract_archive,
        [(p, output_dir) for p in archives],
        workers=n_workers,
        star_args=True,
        front_num=0,
    )
    return True


def extract_zip_archives(target_dir, output_dir=None, n_workers=8):
    return _extract_archives(target_dir, output_dir, n_workers, (".zip",))


def extract_tar_archives(target_dir, output_dir=None, n_workers=8):
    return _extract_archives(target_dir, output_dir, n_workers, (".tar", ".tar.gz", ".tgz", ".tar.xz"))


def extract_split_tar(parts, stream, output_root):
    """Extract a concatenated TAR stream with volume and per-file identity receipts."""
    import hashlib
    import json
    import os
    import shutil
    import tarfile
    import tempfile
    from dvlt.data.preparation.transfers import _destination, _json, sha256_file

    output_root = Path(output_root)
    if output_root.is_symlink():
        raise ValueError("Extraction root must not be a symlink")
    inputs = {Path(p).name: sha256_file(p) for p in parts}
    identity = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    receipt = output_root / ".preparation" / f"split-tar-{identity}.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_text())
        for name, checksum in saved["files"].items():
            path = _destination(output_root, name)
            if not path.is_file() or sha256_file(path) != checksum:
                raise ValueError(f"Extracted file changed or missing: {name}")
        return
    files = {}
    with tarfile.open(fileobj=stream, mode="r|") as archive:
        for member in archive:
            target = _destination(output_root, member.name)
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError("Archive links and special files are not supported")
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=".extract-", dir=target.parent)
            temporary = Path(name)
            try:
                with os.fdopen(fd, "wb") as out, archive.extractfile(member) as source:
                    shutil.copyfileobj(source, out, length=1024 * 1024)
                checksum = sha256_file(temporary)
                if target.exists():
                    if not target.is_file() or sha256_file(target) != checksum:
                        raise FileExistsError(f"Archive conflicts with existing file: {member.name}")
                else:
                    temporary.replace(target)
                files[member.name] = checksum
            finally:
                temporary.unlink(missing_ok=True)
    if not files:
        raise ValueError("Archive contains no regular files")
    _json(receipt, {"volumes": inputs, "files": files})
