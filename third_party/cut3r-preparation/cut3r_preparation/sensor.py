"""Export RGB-D and cameras from the ScanNet .sens version 4 format.

Format reference: https://github.com/ScanNet/ScanNet/tree/master/SensReader
Supports the JPEG color / zlib ushort depth assets distributed by ScanNet.
"""

from __future__ import annotations

import io
from pathlib import Path
import struct
import zlib

import numpy as np
from PIL import Image


def export_sensor(source, output):
    output = Path(output)
    for directory in ("color", "depth", "pose", "intrinsic"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    with Path(source).open("rb") as handle:

        def read(size):
            data = handle.read(size)
            if len(data) != size:
                raise ValueError("Truncated ScanNet sensor file")
            return data

        def unpack(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))

        if unpack("I")[0] != 4:
            raise ValueError("Only ScanNet .sens v4 is supported")
        name_size = unpack("Q")[0]
        if name_size > 1 << 20:
            raise ValueError("Invalid sensor name length")
        read(name_size)
        matrices = [np.frombuffer(read(64), dtype="<f4").reshape(4, 4) for _ in range(4)]
        color_compression, depth_compression = unpack("ii")
        color_w, color_h, depth_w, depth_h = unpack("IIII")
        depth_shift = unpack("f")[0]
        if (color_compression, depth_compression) != (2, 1) or depth_shift != 1000.0:
            raise ValueError("Expected JPEG / zlib ushort ScanNet data with millimeter depth")
        if min(color_w, color_h, depth_w, depth_h) < 1 or max(color_w, color_h, depth_w, depth_h) > 16384:
            raise ValueError("Invalid ScanNet image dimensions")
        for name, matrix in zip(("intrinsic_color", "extrinsic_color", "intrinsic_depth", "extrinsic_depth"), matrices):
            np.savetxt(output / "intrinsic" / (name + ".txt"), matrix)
        frames = unpack("Q")[0]
        if frames == 0:
            raise ValueError("Sensor file contains no frames")
        for index in range(frames):
            pose = np.frombuffer(read(64), dtype="<f4").reshape(4, 4)
            unpack("QQ")
            color_size, depth_size = unpack("QQ")
            if color_size > 1 << 30 or depth_size > 1 << 30:
                raise ValueError("Invalid sensor frame payload length")
            color, depth = read(color_size), read(depth_size)
            with Image.open(io.BytesIO(color)) as rgb:
                if rgb.size != (color_w, color_h):
                    raise ValueError("Color dimensions disagree with sensor header")
            # Retain the original JPEG bytes; the following processor resizes once.
            (output / "color" / f"{index}.jpg").write_bytes(color)
            decoded = zlib.decompress(depth)
            if len(decoded) != depth_w * depth_h * 2:
                raise ValueError("Depth dimensions disagree with sensor header")
            Image.fromarray(np.frombuffer(decoded, dtype="<u2").reshape(depth_h, depth_w)).save(
                output / "depth" / f"{index}.png"
            )
            np.savetxt(output / "pose" / f"{index}.txt", pose)
    return int(frames)
