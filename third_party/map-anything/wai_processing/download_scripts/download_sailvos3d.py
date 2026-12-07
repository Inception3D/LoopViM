# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the Apache License, Version 2.0
# found in the LICENSE file in the root directory of this source tree.

"""
Script to download SAIL-VOS 3D dataset.
It downloads the SAIL-VOS 3D dataset and extracts the archives following a specific extraction process.

References:
Jeff Tan (Carnegie Mellon University)
"""

import argparse
import io
from pathlib import Path

from wai_processing.utils.download import (
    parallel_download,
    extract_single_zip_archive,
    extract_split_tar,
)

LINKS = {
    "sailvos3d_train_images.tar.001": "https://uofi.box.com/shared/static/3eripmzmomw5702ni3twfrk0l8743fxs.001",
    "sailvos3d_train_images.tar.002": "https://uofi.box.com/shared/static/8jib67fxo8lwzqdytxb1h1ort9uxsn2a.002",
    "sailvos3d_train_images.tar.003": "https://uofi.box.com/shared/static/qix2bb0q03qx1rw982f3uuaoeqdbvclk.003",
    "sailvos3d_train_images.tar.004": "https://uofi.box.com/shared/static/pwt8k9d4s5rvakt8n9on6nid7aua6qp3.004",
    "sailvos3d_train_images.tar.005": "https://uofi.box.com/shared/static/20mx6rotndrw13bqlwrd9iz0ymr838pw.005",
    "sailvos3d_train_images.tar.006": "https://uofi.box.com/shared/static/fy922rc89rqc8jxrnymou4ef26rmyyux.006",
    "sailvos3d_train_images.tar.007": "https://uofi.box.com/shared/static/j3wk6g882kkkc266011amcx7m4wc7qz7.007",
    "sailvos3d_train_images.tar.008": "https://uofi.box.com/shared/static/pyace6q4r9azoo5s64omfq6i0q7uwbu0.008",
    "sailvos3d_train_depth.tar.001": "https://uofi.box.com/shared/static/ro2dbtfbmb9lg1104v4rrvllzojr33tt.001",
    "sailvos3d_train_depth.tar.002": "https://uofi.box.com/shared/static/69fd5zbce3a3p5va0js4r3g1easnf90u.002",
    "sailvos3d_train_depth.tar.003": "https://uofi.box.com/shared/static/1vvnh1fmqg1j92709hho86cwziserjm9.003",
    "sailvos3d_train_depth.tar.004": "https://uofi.box.com/shared/static/z4g1mbpn656jwb8vyewmjgo2s4kmgdx2.004",
    "sailvos3d_train_depth.tar.005": "https://uofi.box.com/shared/static/vedj0h131a2bo27vy1teg8xrpm0r94nk.005",
    "sailvos3d_train_depth.tar.006": "https://uofi.box.com/shared/static/s8kplxffgbl20nq6811lx0vu50tmm6mu.006",
    "sailvos3d_train_depth.tar.007": "https://uofi.box.com/shared/static/57lp89cvkef32z2e6qgkmeakd2ib83qk.007",
    "sailvos3d_train_depth.tar.008": "https://uofi.box.com/shared/static/5apa94i6mycd2f25vwja7zrrspnxxtub.008",
    "sailvos3d_train_depth.tar.009": "https://uofi.box.com/shared/static/gn01iqa1lsc7varcwwpckxg264x9rnub.009",
    "sailvos3d_train_depth.tar.010": "https://uofi.box.com/shared/static/kh7uad59z1mgpiimyd5zoju53tq6qfoa.010",
    "sailvos3d_train_depth.tar.011": "https://uofi.box.com/shared/static/ytbnj7ipwo8mcswpyc4h7ufl5zeo9zj8.011",
    "sailvos3d_train_depth.tar.012": "https://uofi.box.com/shared/static/bko72b2ozj9wi2mc95n8x6g8dqnjt5j6.012",
    "sailvos3d_train_depth.tar.013": "https://uofi.box.com/shared/static/jux284t3hrqo6lz56f4km4yrxvv48tn9.013",
    "sailvos3d_train_depth.tar.014": "https://uofi.box.com/shared/static/yhaqa0fu947cztgv631he7yg1614ya08.014",
    "sailvos3d_train_depth.tar.015": "https://uofi.box.com/shared/static/72b53cf64tinuyiedyy6pemaxei2q9rw.015",
    "sailvos3d_train_camera.zip": "https://uofi.box.com/shared/static/xz0j5rza2odwqny05kmw4g5yf1hxte7t.zip",
    "sailvos3d_train_rage_matrices.zip": "https://uofi.box.com/shared/static/gouw67icrievh139w80nhetzeojoi1pp.zip",
    "sailvos3d_val_images.tar.001": "https://uofi.box.com/shared/static/f22dfmi9wfslqty71yjvrqxg3rbdznbe.001",
    "sailvos3d_val_images.tar.002": "https://uofi.box.com/shared/static/aifckiwh01dkgs9ty5rlfk9oyjf2bf2w.002",
    "sailvos3d_val_depth.tar.001": "https://uofi.box.com/shared/static/f63ma0q8aa0xaghjpsv1n4sfz0kvlnzo.001",
    "sailvos3d_val_depth.tar.002": "https://uofi.box.com/shared/static/i41albg2qvaaholpsigyn5m0wzhp79q6.002",
    "sailvos3d_val_depth.tar.003": "https://uofi.box.com/shared/static/1idnnpqfbwnwyt3hqfmk1pusg81zbn0q.003",
    "sailvos3d_val_depth.tar.004": "https://uofi.box.com/shared/static/c9k5o0y2q8wtl5bkppdnz56aufdboe3p.004",
    "sailvos3d_val_depth.tar.005": "https://uofi.box.com/shared/static/i0kzp2ubn9bpqqqs01457bpx3u4d3zu9.005",
    "sailvos3d_val_camera.zip": "https://uofi.box.com/shared/static/a07b3biw6c8plc7x7tb9q9u4uyiiohg2.zip",
    "sailvos3d_val_rage_matrices.zip": "https://uofi.box.com/shared/static/6vew1eje42rwwm13m3y4q8ishbdsiib6.zip",
}
PARTS = {"train_images": 8, "train_depth": 15, "val_images": 2, "val_depth": 5}


class ConcatenatedFiles(io.RawIOBase):
    """Read split archive volumes sequentially without a second full-size copy."""

    def __init__(self, paths):
        self.paths = iter(paths)
        self.stream = None

    def read(self, size=-1):
        if size < 0:
            raise ValueError("Split archives require bounded reads")
        chunks = []
        remaining = size
        while remaining:
            if self.stream is None:
                try:
                    self.stream = next(self.paths).open("rb")
                except StopIteration:
                    break
            chunk = self.stream.read(remaining)
            if chunk:
                chunks.append(chunk)
                remaining -= len(chunk)
            else:
                self.stream.close()
                self.stream = None
        return b"".join(chunks)

    def close(self):
        if self.stream is not None:
            self.stream.close()
        super().close()


def extract_sailvos3d(target_dir, extract_dir, n_workers=1):
    source, output = Path(target_dir), Path(extract_dir) / "sailvos3d"
    output.mkdir(parents=True, exist_ok=True)
    for kind, count in PARTS.items():
        parts = [source / f"sailvos3d_{kind}.tar.{index:03}" for index in range(1, count + 1)]
        if not all(part.is_file() for part in parts):
            raise FileNotFoundError(f"Missing split archive volumes for {kind}")
        with ConcatenatedFiles(parts) as stream:
            extract_split_tar(parts, stream, source)
    for split in ("train", "val"):
        for kind in ("images", "depth", "camera", "rage_matrices"):
            archive = source / f"sailvos3d_{split}_{kind}.zip"
            if not archive.is_file():
                raise FileNotFoundError(archive)
            if not extract_single_zip_archive(archive, output):
                raise RuntimeError(f"Could not extract {archive}")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description="Download and extract SAIL-VOS modalities used by WAI")
    parser.add_argument("--target_dir", required=True, type=Path)
    parser.add_argument("--extract_dir", type=Path)
    parser.add_argument("--n_workers", type=int, default=8)
    parser.add_argument("--stages", nargs="+", choices=("download", "extract", "all"), default=["all"])
    args = parser.parse_args(argv)
    if args.n_workers < 1:
        raise ValueError("--n_workers must be positive")
    if "download" in args.stages or "all" in args.stages:
        parallel_download(args.target_dir, LINKS, n_workers=args.n_workers)
    if "extract" in args.stages or "all" in args.stages:
        extract_sailvos3d(
            args.target_dir,
            args.extract_dir or args.target_dir / "extracted",
            args.n_workers,
        )


if __name__ == "__main__":
    main()
