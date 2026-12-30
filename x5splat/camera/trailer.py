"""Decode indexed Insta360 X5 v3 trailers."""

import struct
from pathlib import Path

import numpy as np
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

MAGIC = b"8db42d694ccc418790edff439fe026bf"
ENTRY = struct.Struct("<BBII")


def metadata(blob):
    """Read the subset of ExtraMetadata we need. Skip unrelated protobuf fields."""
    schema = descriptor_pb2.FileDescriptorProto(name="x5.proto", syntax="proto2")  # ty: ignore[unresolved-attribute]
    field = descriptor_pb2.FieldDescriptorProto  # ty: ignore[unresolved-attribute]
    ranges = schema.message_type.add(name="Ranges")
    for i, name in enumerate(("acc_g", "gyro_dps"), 1):
        ranges.field.add(name=name, number=i, type=field.TYPE_UINT32)
    info = schema.message_type.add(name="Info")
    for i, name, kind in (
        (2, "camera", field.TYPE_STRING),
        (3, "firmware", field.TYPE_STRING),
        (24, "first_frame_us", field.TYPE_INT64),
        (28, "gyro_offset_ms", field.TYPE_DOUBLE),
        (29, "has_offset", field.TYPE_BOOL),
        (62, "raw", field.TYPE_BOOL),
    ):
        info.field.add(name=name, number=i, type=kind)
    info.field.add(name="ranges", number=65, type=field.TYPE_MESSAGE, type_name=".Ranges")
    pool = descriptor_pool.DescriptorPool()  # ty: ignore[possibly-missing-implicit-call]
    desc = pool.Add(schema).message_types_by_name["Info"]
    return message_factory.GetMessageClass(desc).FromString(blob)


def records(path):
    with Path(path).open("rb") as f:
        length = f.seek(0, 2)
        if length < 78:
            raise ValueError("Truncated INSV")
        f.seek(-78, 2)
        fmt, kind, n, size, version, magic = struct.unpack("<BBI32xII32s", f.read(78))
        if magic != MAGIC or version != 3 or fmt or kind:
            raise ValueError("Expected indexed Insta360 v3 trailer")
        if n % ENTRY.size or n > 2560 or not n + 78 <= size <= length:
            raise ValueError("Invalid index length")
        f.seek(-78 - n, 2)
        table = {}
        for key, fmt, count, offset in ENTRY.iter_unpack(f.read(n)):
            if not key:
                continue
            if key in table or offset + count > size - n - 78:
                raise ValueError("Invalid record bounds or duplicate ID")
            table[key] = (fmt, count, length - size + offset)
        blocks = {}
        for key, (fmt, count, offset) in table.items():
            if key in (1, 3, 4, 7, 12):
                if fmt != int(key == 1) or count > 256 * 1024**2:
                    raise ValueError(f"Unsupported format or size for record {key}")
                f.seek(offset)
                blocks[key] = f.read(count)
        return table, blocks


def decode(path):
    table, blocks = records(path)
    if not blocks.get(3):
        raise ValueError("No gyro record (3) in index")
    m = metadata(blocks[1])
    if m.camera != "Insta360 X5" or not m.raw or not m.HasField("first_frame_us"):
        raise ValueError("Expected X5 raw IMU with first frame clock")
    a, g = m.ranges.acc_g, m.ranges.gyro_dps
    if not a or not g:
        raise ValueError("Missing sensor ranges")
    raw = np.frombuffer(blocks[3], dtype=[("us", "<u8"), ("values", "<u2", 6)])
    offset = m.gyro_offset_ms if m.has_offset else 0.0
    t = (raw["us"].astype(float) - m.first_frame_us) * 1e-6 - offset * 1e-3
    dt = np.diff(t)
    if not len(dt) or not np.all(dt > 0):
        raise ValueError("Invalid IMU clock")
    values = (raw["values"].astype(float) - 32768) * np.repeat([a, g], 3) / 32768
    stats = {
        "camera": m.camera,
        "firmware": m.firmware,
        "acc_g": a,
        "gyro_dps": g,
        "first_frame_us": m.first_frame_us,
        "gyro_offset_ms": offset,
        "samples": len(t),
        "median_hz": float(1 / np.median(dt)),
        "max_gap_ms": float(dt.max() * 1000),
        "gaps_over_1_5ms": int((dt > 0.0015).sum()),
        "record_format_size_offset": table,
    }
    return stats, np.column_stack((t, values)), blocks


def exposures(blob, first_frame_us, imu):
    rows = np.frombuffer(blob, dtype=[("us", "<u8"), ("seconds", "<f8")])
    t = (rows["us"].astype(float) - first_frame_us) * 1e-6
    if not len(t) or not np.all(np.diff(t) > 0) or not np.all(np.isfinite(rows["seconds"]) & (rows["seconds"] > 0)):
        raise ValueError("Invalid exposure timeline")
    # Preserve pre-roll and tail. This is a relative exposure index, not packet PTS.
    origin = int(np.argmin(np.abs(t)))
    rate = np.stack(
        [np.interp(t, imu[:, 0], v, left=np.nan, right=np.nan) for v in imu[:, 4:].T],
        axis=1,
    )
    blur = np.linalg.norm(rate, axis=1) * rows["seconds"]
    return np.column_stack((np.arange(len(t)) - origin, t, rows["seconds"], rate, blur))
