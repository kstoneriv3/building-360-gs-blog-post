"""Read COLMAP images.bin and verified pairs quickly and strictly read-only."""

import re
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PAIR_BASE = 2147483647


@dataclass
class View:
    name: str
    rotation: np.ndarray  # world from camera
    center: np.ndarray
    xy: np.ndarray
    points: np.ndarray  # 3D point ID per feature, -1 if none


def read_views(model):
    data = (Path(model) / "images.bin").read_bytes()
    record = np.dtype([("xy", "<f8", 2), ("point", "<i8")])
    views, offset = {}, 8
    for _ in range(struct.unpack_from("<Q", data)[0]):
        w, x, y, z, *t = struct.unpack_from("<7d", data, offset + 4)
        end = data.index(b"\0", offset + 64)
        name = data[offset + 64 : end].decode()
        (count,) = struct.unpack_from("<Q", data, end + 1)
        rows = np.frombuffer(data, record, count, end + 9)
        offset = end + 9 + count * record.itemsize
        camera_from_world = np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )
        views[name] = View(name, camera_from_world.T, -camera_from_world.T @ t, rows["xy"], rows["point"])
    if offset != len(data):
        raise ValueError(f"Unexpected images.bin layout in {model}")
    return views


def connect(database):
    """Opening a database through pycolmap rewrites its header, so checks use this."""
    return sqlite3.connect(f"file:{Path(database).resolve()}?mode=ro&immutable=1", uri=True)


def verified_pairs(database, minimum=15):
    """Yield name, name and matched feature indices (n x 2) for each verified pair."""
    connection = connect(database)
    names = dict(connection.execute("SELECT image_id, name FROM images"))
    for pair, rows, blob in connection.execute(
        "SELECT pair_id, rows, data FROM two_view_geometries WHERE rows >= ? ORDER BY pair_id", (minimum,)
    ):
        a, b = divmod(pair, PAIR_BASE)
        yield names[a], names[b], np.frombuffer(blob, np.uint32).reshape(rows, 2).astype(np.int64)
    connection.close()


def walk_of(name):
    match = re.match(r"(walk\d+)-", Path(name).name)
    return match[1] if match else "walk"


def frame_of(name):
    """Video frame number, which file names carry."""
    return int(re.findall(r"\d+", Path(name).stem)[-1])


def clock(frame, fps):
    seconds = frame / fps
    return f"{int(seconds // 60)}:{int(seconds % 60):02d}"
