"""Flat-ground camera projection. Coordinates are forward/left from the rear axle."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Camera:
    width: int = 960
    height: int = 540
    hfov: float = 1.92
    pitch: float = 0.32
    z: float = 1.88
    forward: float = 2.31

    @property
    def focal(self):
        return self.width / (2 * math.tan(self.hfov / 2))

    def ground(self, u, v, height=0.0):
        down = (v - (self.height + 1) / 2) / self.focal
        right = (u - (self.width + 1) / 2) / self.focal
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        elevation = s + c * down
        if elevation < 0.035:
            return None
        scale = (self.z - height) / elevation
        return np.array([self.forward + scale * (c - s * down), -scale * right])

    def pixel(self, point, height=0.0):
        x, y = point
        x -= self.forward
        z = self.z - height
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        axis = c * x + s * z
        if axis < 0.25:
            return None
        return np.array([
            (self.width + 1) / 2 - self.focal * y / axis,
            (self.height + 1) / 2 + self.focal * (c * z - s * x) / axis,
        ])


def nearest(points, query):
    """Project onto an ordered planar polyline and return distance, arc length and offset."""
    a = points[:-1]
    d = np.diff(points, axis=0)
    lengths = np.linalg.norm(d, axis=1).clip(1e-6)
    t = (np.sum((query - a) * d, axis=1) / lengths**2).clip(0, 1)
    residual = query - (a + t[:, None] * d)
    i = np.linalg.norm(residual, axis=1).argmin()
    offset = (d[i, 0] * residual[i, 1] - d[i, 1] * residual[i, 0]) / lengths[i]
    return float(np.linalg.norm(residual[i])), float(lengths[:i].sum() + t[i]*lengths[i]), float(offset)


def point_at(points, arc):
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.array([np.interp(arc, distances, points[:, i]) for i in range(2)])


def extended(points, before=17., after=0.):
    first = points[1] - points[0]
    last = points[-1] - points[-2]
    return np.vstack([
        points[0] - first / max(0.01, np.linalg.norm(first)) * before,
        points,
        points[-1] + last / max(0.01, np.linalg.norm(last)) * after,
    ])
