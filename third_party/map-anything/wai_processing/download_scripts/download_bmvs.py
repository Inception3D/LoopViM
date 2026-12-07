# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""Download and assemble the official low-resolution BlendedMVS split archives."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import zipfile

from dvlt.data.preparation.transfers import (
    download_file as transfer_download,
    extract_archive,
    sha256_file,
    _json,
)
from wai_processing.utils.files import link_preserving_source

BLENDEDMVS_LOWRES_CONFIG = {
    "base_url": "https://github.com/YoYo000/BlendedMVS/releases/download/v1.0.0",
    "prefix": "BlendedMVS",
    "num_files": 15,
    "combined_name": "BlendedMVS_combined.zip",
}


def get_all_urls_to_download():
    config = BLENDEDMVS_LOWRES_CONFIG
    names = [f"{config['prefix']}.z{index:02}" for index in range(1, config["num_files"] + 1)]
    names.append(f"{config['prefix']}.zip")
    return [f"{config['base_url']}/{name}" for name in names]


def download_file(url, save_dir):
    destination = Path(save_dir) / url.rsplit("/", 1)[-1]
    transfer_download(url, destination)
    return destination


def combine_split_zip(zip_dir, config):
    zip_dir = Path(zip_dir)
    parts = [zip_dir / f"{config['prefix']}.z{index:02}" for index in range(1, config["num_files"] + 1)]
    main = zip_dir / f"{config['prefix']}.zip"
    parts.append(main)
    if not all(path.is_file() and path.stat().st_size for path in parts):
        raise FileNotFoundError("Missing or empty BlendedMVS split archive volume")
    inputs = {path.name: sha256_file(path) for path in parts}
    destination = zip_dir / config["combined_name"]
    receipt = destination.with_name(destination.name + ".assembly.json")
    if destination.is_symlink() or receipt.is_symlink():
        raise ValueError("Archive assembly outputs must not be symlinks")
    if destination.exists():
        saved = json.loads(receipt.read_text()) if receipt.is_file() else {}
        if saved.get("inputs") == inputs and saved.get("sha256") == sha256_file(destination):
            return destination
        raise FileExistsError("Existing combined archive has no matching assembly receipt")
    temporary = destination.with_name(destination.stem + ".partial.zip")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError("Incomplete archive assembly exists; remove it explicitly before retrying")
    subprocess.run(["zip", "-s-", main.name, "-O", temporary.name], cwd=zip_dir, check=True)
    with zipfile.ZipFile(temporary) as archive:
        if not archive.infolist():
            raise ValueError("Combined archive is empty")
    checksum = sha256_file(temporary)
    temporary.replace(destination)
    _json(receipt, {"inputs": inputs, "sha256": checksum})
    return destination


def unzip_file(zip_path, extract_dir):
    return extract_archive(zip_path, extract_dir)


def flatten_blendedmvs_subdirectory(extract_dir):
    extract_dir = Path(extract_dir)
    original = extract_dir / "BlendedMVS"
    if original.is_dir():
        for item in sorted(original.iterdir()):
            link_preserving_source(item, extract_dir / item.name)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target_dir", required=True, type=Path)
    parser.add_argument("--max_workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.max_workers < 1:
        raise ValueError("--max_workers must be positive")
    source = args.target_dir / "blendedmvs_zip"
    output = args.target_dir / "blendedmvs"
    source.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        list(executor.map(lambda url: download_file(url, source), get_all_urls_to_download()))
    archive = combine_split_zip(source, BLENDEDMVS_LOWRES_CONFIG)
    unzip_file(archive, output)
    flatten_blendedmvs_subdirectory(output)


if __name__ == "__main__":
    main()
