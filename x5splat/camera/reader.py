"""Decode chosen frames of both X5 lens tracks with gyro and exposure on one clock.

Time zero is the first frame stamp. For motion use the exposure clock
(insv_extract.frame_times), never i / fps: the two drift apart by up to 0.18 s.
"""

from fractions import Fraction
from pathlib import Path

import av

from .lens import load_rig
from .trailer import decode, exposures


class Insv:
    def __init__(self, path, threads=1):
        self.path = Path(path)
        self.threads = threads
        stats, self.imu, blocks = decode(self.path)  # t_s, acc g x3, gyro deg/s x3
        self.stats = {k: v for k, v in stats.items() if k != "record_format_size_offset"}
        rows = exposures(blocks[4], stats["first_frame_us"], self.imu)
        self.exposure = {int(r[0]): (float(r[1]), float(r[2])) for r in rows}
        with av.open(str(self.path)) as c:
            v = c.streams.video
            if len(v) != 2 or any(s.start_time for s in v):
                raise ValueError("Expected two video tracks starting at zero")
            sizes = {(s.codec_context.width, s.codec_context.height) for s in v}
            if len(sizes) != 1 or v[0].frames != v[1].frames:
                raise ValueError("The two lens tracks differ")
            self.size, h = sizes.pop()
            if self.size != h:
                raise ValueError("Expected square fisheye pictures")
            self.fps, self.frames = v[0].average_rate, v[0].frames
        self.rig = load_rig(blocks[1], self.size)

    def read(self, indices, pixel="bgr24"):
        """Yield (index, [lens 0 image, lens 1 image]) for increasing indices."""
        yield from read_frames(self.path, indices, [c.track for c in self.rig.lenses], self.fps, self.threads, pixel)


def read_frames(path, indices, tracks, fps, threads=1, pixel="bgr24", tagged=False):
    """Exact frame access by timestamp. Works for INSV and stitched exports."""
    indices = list(indices)
    if indices != sorted(set(indices)):
        raise ValueError("Frame numbers must increase")
    todo = list(indices)
    with av.open(str(path)) as c:
        streams = [c.streams.video[t] for t in tracks]
        for s in streams:
            s.codec_context.thread_type = "FRAME"  # these videos have one slice per frame, so threads by slice do nothing
            s.codec_context.thread_count = threads
        while todo:
            start = Fraction(todo[0]) / fps
            c.seek(int(start / streams[0].time_base), stream=streams[0], backward=True)
            held, last, restart = {}, {}, False
            for packet in c.demux(*streams):
                k = packet.stream.index
                for frame in packet.decode():
                    if frame.pts is None:
                        raise ValueError("Frame without a timestamp")
                    exact = frame.pts * frame.time_base * fps
                    n = round(exact)
                    if abs(exact - n) > Fraction(1, 20):
                        raise ValueError(f"Irregular timestamp near frame {n}")
                    last[k] = n
                    if n in indices and n >= todo[0]:
                        held.setdefault(n, {})[k] = convert(frame, pixel, tagged)
                while todo and len(held.get(todo[0], ())) == len(set(s.index for s in streams)):
                    got = held.pop(todo[0])
                    yield todo.pop(0), [got[s.index] for s in streams]
                    # A new seek is cheaper than decoding a long gap.
                    if todo and todo[0] - max(last.values()) > 60:
                        restart = True
                        break
                if not todo or restart:
                    break
                if last and min(last.values()) > todo[0] + 32:
                    raise ValueError(f"Frame {todo[0]} is missing")
            else:
                if todo:
                    raise ValueError(f"Frame {todo[0]} is not in the file")


def convert(frame, pixel, tagged=False):
    # All X5 and Studio files here are BT.709 full range. State it, since the
    # default conversion guesses. Other videos say what they are (tagged); without a mark they are BT.709 limited range.
    return frame.to_ndarray(
        format=pixel,
        src_colorspace="ITU709",
        src_color_range="JPEG" if not tagged or frame.color_range == 2 or frame.format.name.startswith("yuvj") else "MPEG",
        dst_color_range="JPEG",
    )
