"""Panorama pixels and directions. Axes: x right, y down, z forward. Pixel centres are whole numbers."""

import numpy as np


def rays(xy, width):
    """Pixel positions to unit vectors."""
    lon, lat = ((xy + 0.5) * (2 * np.pi / width) - [np.pi, np.pi / 2]).T
    return np.column_stack((np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)))


def pixels(v, width):
    """Unit vectors to pixel positions."""
    x, y, z = np.moveaxis(v, -1, 0)
    angles = np.stack([np.arctan2(x, z), np.arctan2(y, np.hypot(x, z))], axis=-1)
    xy = angles * (width / (2 * np.pi)) + np.array([width / 2 - 0.5, width / 4 - 0.5], np.float32)
    xy[..., 1] = np.clip(xy[..., 1], 0, width // 2 - 1)
    return xy.astype(np.float32)
