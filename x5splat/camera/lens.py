"""Factory two-lens calibration stored in Insta360 X5 INSV metadata.

Field meanings and conventions follow telemetry-parser (MIT/Apache-2.0),
src/insta360/rig.rs and extra_info.rs, commit 50bcaa4, and the offset_v6
projection documented by Gyroflow. Reimplemented here in NumPy.

Frames
  body   +x right, +y down, +z forward. Factory lens 0 looks along +z. This is
         the panorama ray convention of sphere.rays.
  camera +x right, +y down, +z along the optical axis, per lens.
  r_cam_body maps body vectors into the camera. centre is the lens position in
  the body frame in metres. Lens 0 sits at the origin, lens 1 about 32 mm behind.
Pixels are integer centres in the decoded picture of one video track.
"""

from dataclasses import dataclass, replace

import numpy as np

SENSOR_FIELDS = {
    27: "window_crop",
    25: "readout_ms",
    74: "hdr_process",
    80: "track_order",
    111: "offset_v6",
    154: "trim_start_ms",
    155: "trim_end_ms",
    2: "camera",
    3: "firmware",
    24: "first_frame_us",
}


# guard_detected_type (field 104) to the curve name in lens_param (field 145).
GUARDS = {0: None, 3: None, 1: "ProtectorA", 2: "ProtectorS", 4: "ProtectorAS"}


def wire(blob):
    """Top-level protobuf fields as {number: last value}."""
    return dict(fields(blob))


def fields(blob):
    """Every top-level protobuf field in order, as (number, value)."""
    out, i = [], 0

    def varint(i):
        value = shift = 0
        while True:
            c = blob[i]
            value |= (c & 127) << shift
            i, shift = i + 1, shift + 7
            if c < 128:
                return value, i

    while i < len(blob):
        key, i = varint(i)
        number, kind = key >> 3, key & 7
        if kind == 0:
            value, i = varint(i)
        elif kind == 1:
            value, i = float(np.frombuffer(blob[i : i + 8], "<f8")[0]), i + 8
        elif kind == 5:
            value, i = float(np.frombuffer(blob[i : i + 4], "<f4")[0]), i + 4
        elif kind == 2:
            n, i = varint(i)
            value, i = blob[i : i + n], i + n
        else:
            raise ValueError(f"Unsupported protobuf wire type {kind}")
        out.append((number, value))
    return out


def guard_curve(f):
    """Angle outside a clip-on lens guard to the angle the bare lens sees, in radians.

    offset_v6 describes the bare lens. The camera also stores image height against
    angle (degrees) for the bare lens and for each guard. Equal image height gives
    the bare-lens angle. Returned as an odd polynomial, or None without a guard.
    """
    if f.get(104, 0) not in GUARDS:
        raise ValueError(f"No lens curve for attachment type {f[104]}")
    name = GUARDS[f.get(104, 0)]
    if name is None:
        return None, name
    curves = {}
    for number, entry in fields(f[145]):
        if number == 1:
            row = fields(entry)
            curves[row[0][1].decode()] = np.array([v for k, v in row if k == 2])
    outside = np.linspace(0, 104, 1041)
    height = np.polyval(curves[name][::-1], outside)
    t = np.linspace(0, 112, 11201)
    inside = np.interp(height, np.polyval(curves["bare"][::-1], t), t)
    x, y = np.deg2rad(outside), np.deg2rad(inside)
    powers = np.arange(1, 14, 2)
    c = np.linalg.lstsq(x[:, None] ** powers, y, rcond=None)[0]
    if np.abs((x[:, None] ** powers) @ c - y).max() > np.deg2rad(0.01):
        raise ValueError("Guard curve fit failed")
    return c, name


def rot(axis, degrees):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    i, j = [(1, 2), (2, 0), (0, 1)][axis]
    R = np.eye(3)
    R[i, i] = R[j, j] = c
    R[i, j], R[j, i] = -s, s
    return R


def vendor_rotation(ypr, lens):
    """World to camera in the string's own frame, half turn on lens 0 included."""
    yaw, pitch, roll = ypr
    R = rot(1, pitch + 90) @ rot(2, yaw) @ rot(0, roll)
    return R @ rot(2, 180) if lens == 0 else R


@dataclass(frozen=True)
class Lens:
    index: int  # factory lens number
    track: int  # video track holding it
    size: int
    xi: float
    focal: np.ndarray  # picture pixels
    centre_px: np.ndarray
    d: np.ndarray  # offset_v6: five radial, four decentering, four prism terms
    r_cam_body: np.ndarray
    centre: np.ndarray
    guard: np.ndarray | None = None  # see guard_curve
    radial: np.ndarray | None = None  # measured change, degrees, see refine()
    max_angle: float = 97.5  # degrees, half the stated field (200 bare, 195 guarded)

    def project(self, rays):
        """Body-frame directions (...,3) to (uv, angle from the axis in degrees)."""
        p = rays @ self.r_cam_body.T.astype(rays.dtype)
        p = p / np.linalg.norm(p, axis=-1, keepdims=True)
        theta = np.arccos(np.clip(p[..., 2:], -1, 1))
        if self.radial is None:
            bent = theta
        else:
            x = np.minimum(theta, 2.0) / (np.pi / 2)
            bent = theta - np.deg2rad(x * (self.radial[0] + x * x * (self.radial[1] + x * x * self.radial[2])))
        if self.guard is None and self.radial is None:
            m = p[..., :2] / (p[..., 2:] + self.xi)
        else:
            inner = bent
            if self.guard is not None:
                capped = np.minimum(bent, 2.0)
                t2, inner = capped**2, 0.0
                for c in self.guard[::-1]:
                    inner = inner * t2 + c
                inner = inner * capped
            side = np.linalg.norm(p[..., :2], axis=-1, keepdims=True)
            m = p[..., :2] * (np.sin(inner) / np.maximum(side, 1e-12)) / (np.cos(inner) + self.xi)
        x, y = m[..., 0], m[..., 1]
        d, r2 = self.d, x * x + y * y
        R = 1 + r2 * (d[0] + r2 * (d[1] + r2 * (d[2] + r2 * (d[3] + r2 * d[4]))))
        a, b = d[5] + d[7] * r2, d[6] + d[8] * r2
        xd = x * R + (r2 + 2 * x * x) * a + 2 * x * y * b + r2 * (d[9] + d[11] * r2)
        yd = y * R + (r2 + 2 * y * y) * b + 2 * x * y * a + r2 * (d[10] + d[12] * r2)
        uv = np.stack([xd, yd], -1) * self.focal + self.centre_px
        return uv, np.degrees(theta[..., 0])

    def unproject(self, uv, steps=12):
        """Picture pixels to body-frame unit rays by Newton steps on two angles."""
        uv = np.asarray(uv, float)
        q = (uv - self.centre_px) / self.focal
        r = np.linalg.norm(q, axis=-1, keepdims=True)
        # Equidistant start. The paraxial slope is focal / (1 + xi).
        w = q / np.maximum(r, 1e-12) * np.minimum(r * (1 + self.xi), 1.9)

        def ray(w):
            t = np.linalg.norm(w, axis=-1, keepdims=True)
            return np.concatenate([w * np.sinc(t / np.pi), np.cos(t)], -1) @ self.r_cam_body

        for _ in range(steps):
            f = self.project(ray(w))[0] - uv
            e = 1e-6
            J = np.stack(
                [(self.project(ray(w + e * np.eye(2)[k]))[0] - self.project(ray(w - e * np.eye(2)[k]))[0]) / (2 * e) for k in range(2)], -1
            )
            w = w - np.linalg.solve(J, f[..., None])[..., 0]
        return ray(w)


@dataclass(frozen=True)
class Rig:
    lenses: tuple  # factory order: lens 0 forward, lens 1 backward
    readout_s: float  # first to last picture row, positive top to bottom
    info: dict

    @property
    def by_track(self):
        return sorted(self.lenses, key=lambda c: c.track)


def refine(rig, p):
    """Apply a correction measured by selfcal.py.

    p holds, in degrees, three terms per lens for the change in ray angle
    (x, x^3, x^5 with x = angle / 90) and a rotation vector for lens 1.
    """
    from scipy.spatial.transform import Rotation

    p = np.asarray(p, float)
    turn = Rotation.from_rotvec(np.deg2rad(p[6:9])).as_matrix()
    a, b = rig.lenses
    return replace(rig, lenses=(replace(a, radial=p[:3]), replace(b, radial=p[3:6], r_cam_body=turn.T @ b.r_cam_body)))


def load_rig(blob, size):
    """Calibration resolved for a decoded picture size, from record 1."""
    f = wire(blob)
    text = f.get(111, b"").decode()
    if not text:
        raise ValueError("No offset_v6 calibration in this INSV")
    tokens = [float(v) for v in text.split("_")]
    if len(tokens) != 56 or tokens[0] != 2 or int(tokens[-1]) >> 16 != 6:
        raise ValueError("Unexpected offset_v6 layout")
    if (int(tokens[-1]) >> 8) & 255 == 5:
        raise ValueError("Mirrored lens 0 is not supported")
    crop = wire(f[27])
    src_w, src_h, dst_w, dst_h = (crop.get(k, 0) for k in (1, 2, 3, 4))
    if crop.get(5, 0) or crop.get(6, 0) or src_w != src_h or dst_w != dst_h or not dst_w:
        raise ValueError(f"Unsupported sensor window {crop}")
    if f.get(80) not in (1, 2):
        raise ValueError("The file does not state which track holds which lens")
    guard, guard_name = guard_curve(f)
    base = vendor_rotation((0, 0, 90), 0)
    lenses = []
    for i in range(2):
        t = tokens[1 + 27 * i : 28 + 27 * i]
        frame = t[24] / 2
        if frame != src_w or t[25] != src_h or int(t[26]) != 113:
            raise ValueError(f"Calibration frame {t[24:]} does not match the sensor window")
        centre = np.array([t[3] - frame * i, t[4]]) - (src_w - dst_w) / 2
        scale = size / (dst_w - 1)
        lenses.append(
            Lens(
                index=i,
                track=1 - i if f[80] == 1 else i,
                size=size,
                xi=t[0],
                focal=np.array(t[1:3]) * scale,
                centre_px=centre * scale - 0.5,
                d=np.array(t[11:24]),
                r_cam_body=vendor_rotation(t[5:8], i) @ base.T,
                centre=np.array(t[8:11]),
                guard=guard,
                max_angle=100.0 if guard is None else 97.5,
            )
        )
    info = {name: (f[k].decode() if isinstance(f.get(k), bytes) and k != 27 else f.get(k)) for k, name in SENSOR_FIELDS.items() if k != 27}
    info["guard"] = guard_name
    info["window"] = [src_w, dst_w]
    return Rig(tuple(lenses), float(f.get(25, 0.0)) * 1e-3, info)
