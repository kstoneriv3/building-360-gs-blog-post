"""One time base for every video.

All stages number pictures in ticks of 1/24 s: tick 24 is one second, tick 6 a quarter of a second. Only this file knows how ticks relate to
the frames of a video, so nothing else depends on its frame rate. At 24 frames per second a tick is a video frame.
"""

from fractions import Fraction

TICKS = 24  # per second
QUARTER = 6  # the finest step that is used
RATES = (24, 25, 30, 48, 50, 60)


def nominal(rate):
    """The usual whole number for rates such as 24000/1001, otherwise the rate itself. Exposure stamps carry the true time of every frame."""
    for r in RATES:
        if abs(float(Fraction(rate)) - r) < 0.06:
            return r
    return Fraction(rate)


def frame_of_tick(tick, rate):
    """Video frame nearest to a tick."""
    return int(Fraction(int(tick) * nominal(rate)) / TICKS + Fraction(1, 2))


def tick_count(frames, rate):
    """Number of ticks whose video frame exists."""
    n = int(Fraction(frames * TICKS) / nominal(rate)) + 1
    while frame_of_tick(n - 1, rate) >= frames:
        n -= 1
    return n
