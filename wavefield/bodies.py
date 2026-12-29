"""Bodies: a shape raised, twisted, narrowed; moved along a path; turned about an axis; or a body from a file. Of each it is known how deep
inside it a place is, as of a shape (shapes.py). In a device whose places are of nm they stand by themselves where they are said to be.
"""
import math
import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from m00nny_utils.simulator import files
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree

from .shapes import Shape


@dataclass(frozen=True)
class Body:
    """A shape raised from `base` to `base + height`. hollow: how much lower its top is in the middle. twist: degrees that the top is
    turned against the foot. narrow: the size of the top, the foot's being 1. lean: how far the top is moved, x and y."""
    shape: Shape
    at: tuple = (0.0, 0.0)
    base: float = 0.0
    height: float = math.inf
    hollow: float = 0.0
    twist: float = 0.0
    narrow: float = 1.0
    lean: tuple = (0.0, 0.0)

    def depth(self, x, y, z=None):
        """nm to its edge from inside; z None: of a device that has no height."""
        _x, _y = x - self.at[0], y - self.at[1]
        if z is None:
            return self.shape.depth(_x, _y)
        _top = self.base + self.height
        if self.twist or self.narrow != 1 or any(self.lean):
            _up = np.clip((z - self.base) / self.height, 0, 1)
            _u, _v = _x - _up * self.lean[0], _y - _up * self.lean[1]
            _c, _s, _size = np.cos(np.radians(self.twist) * _up), np.sin(np.radians(self.twist) * _up), 1 + (self.narrow - 1) * _up
            _in = _size * self.shape.depth((_c * _u + _s * _v) / _size, (_c * _v - _s * _u) / _size)
        else:
            _in = self.shape.depth(_x, _y)
        if self.hollow:
            _top = _top - self.hollow * np.maximum(0.0, 1 - (_x**2 + _y**2) / self.shape.reach**2)
        return np.minimum(_in, np.minimum(z - self.base, _top - z))

    def bounds(self):
        """(low, high) corners of a box round it."""
        _r = self.shape.reach * max(1.0, self.narrow)
        _x, _y = (sorted((_a, _a + _l)) for _a, _l in zip(self.at, self.lean))
        return np.array([_x[0] - _r, _y[0] - _r, self.base]), np.array([_x[1] + _r, _y[1] + _r, self.base + self.height])

    def way(self, x, y, z):
        """[3][..]: which way a thread runs there."""
        _t = np.array([*(np.array(self.lean) / (self.height if any(self.lean) else 1)), 1.0])
        return (_t / np.linalg.norm(_t)).reshape(3, *(1,) * np.ndim(x)) * np.ones(np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z)))

    def seen(self, x, y):
        """Its shape from above, wherever it is cut."""
        return self.shape.depth(x - self.at[0], y - self.at[1])


class Swept:
    """A shape carried along a path: across it everywhere, its x level to begin with, turning no more than the path makes it.

    path: [n][3] places; smooth: a curve through them, else straight from one to the next. twist: degrees from end to end. narrow: the size at
    the end. round_: the ends are balls of its reach, else cut straight. A path that bends more sharply than the shape is wide runs into itself."""

    def __init__(self, shape, path, twist=0.0, narrow=1.0, smooth=True, closed=False):
        _p = np.asarray(path, float).reshape(-1, 3)
        if len(_p) < 2 or np.linalg.norm(np.diff(_p, axis=0), axis=1).min() < 1e-9:
            raise ValueError("a path has two places or more, none twice in a row")
        if closed:
            _p = np.concatenate([_p, _p[:1]])
        self.shape, self.closed = shape, closed
        self.path = _p = _curve(_p, closed) if smooth and len(_p) > 2 else _p
        self._along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(_p, axis=0), axis=1))])
        self._twist, self._narrow = math.radians(twist), narrow
        self.at, self.base, self.height = tuple(_p[0, :2]), float(_p[:, 2].min()), float(np.ptp(_p[:, 2]))
        _way = np.diff(_p, axis=0)
        self._way = _way / np.linalg.norm(_way, axis=1, keepdims=True)
        # across the first piece: level, then carried from piece to piece by the turn that takes one into the next
        _t = self._way[0]
        _x = np.array([1.0, 0.0, 0.0]) if abs(_t[2]) > 0.999 else np.cross([0.0, 0.0, 1.0], _t)
        _x = _x - _t * (_x @ _t)
        self._x = [_x / np.linalg.norm(_x)]
        for _a, _b in zip(self._way[:-1], self._way[1:]):
            _axis, _cos = np.cross(_a, _b), float(_a @ _b)
            _v = self._x[-1]
            if _cos > -0.999999:
                _v = _v * _cos + np.cross(_axis, _v) + _axis * (_axis @ _v) / (1 + _cos)
            _v = _v - _b * (_v @ _b)
            self._x.append(_v / np.linalg.norm(_v))
        self._x = np.array(self._x)

    def depth(self, x, y, z=None):
        if z is None:
            raise ValueError("a path is for a device with a height")
        x, y, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float), np.asarray(z, float))
        _q = np.stack([x.ravel(), y.ravel(), z.ravel()], -1)
        _reach = self.shape.reach * max(1.0, self._narrow)
        _low, _high = self.path.min(0) - 2 * _reach - 2, self.path.max(0) + 2 * _reach + 2
        _out = -np.linalg.norm(np.maximum(0, np.maximum(_low - _q, _q - _high)), axis=1) - _reach - 1     # far away: about how far
        _some = np.flatnonzero(((_q > _low) & (_q < _high)).all(1))
        for _i in range(0, len(_some), 20000):
            _out[_some[_i:_i + 20000]] = self._near(_q[_some[_i:_i + 20000]])
        return _out.reshape(x.shape)

    def bounds(self):
        _r = self.shape.reach * max(1.0, self._narrow)
        return self.path.min(0) - _r, self.path.max(0) + _r

    def way(self, x, y, z):
        x, y, z = np.broadcast_arrays(x, y, z)
        _k = cKDTree((self.path[:-1] + self.path[1:]) / 2).query(np.stack([x, y, z], -1))[1]
        return np.moveaxis(self._way[_k], -1, 0)

    def _near(self, q):
        """The piece of the path that is nearest, and the place across it."""
        _p, _w, _long = self.path[:-1], self._way, np.diff(self._along)
        _d = q[:, None] - _p[None]
        _t = np.clip(np.einsum("npk,pk->np", _d, _w), 0, _long)
        _far = ((_d - _t[..., None] * _w) ** 2).sum(-1)
        _k = _far.argmin(1)
        _n = np.arange(len(q))
        _over = np.einsum("nk,nk->n", _d[_n, _k], _w[_k])           # not held to the piece: beyond the ends of the path it goes on
        _s = self._along[_k] + np.clip(_over, 0, _long[_k])
        _off = _d[_n, _k] - _over[:, None] * _w[_k]
        _x = self._x[_k]
        _u, _v = np.einsum("nk,nk->n", _off, _x), np.einsum("nk,nk->n", _off, np.cross(_w[_k], _x))
        _up = _s / self._along[-1]
        _c, _sn, _size = np.cos(self._twist * _up), np.sin(self._twist * _up), 1 + (self._narrow - 1) * _up
        _in = _size * self.shape.depth((_c * _u + _sn * _v) / _size, (_c * _v - _sn * _u) / _size)
        if self.closed:
            return _in
        _ends = np.minimum(np.where(_k == 0, _over, np.inf), np.where(_k == len(_w) - 1, _long[-1] - _over, np.inf))
        return np.minimum(_in, _ends)

    def seen(self, x, y):
        _t = cKDTree(self.path[:, :2])
        x, y = np.broadcast_arrays(x, y)
        return self.shape.reach - _t.query(np.stack([x, y], -1))[0]


def _curve(p, closed, fine=12):
    """A smooth line through places (Catmull and Rom, by the root of how far they are apart, so that it makes no loops)."""
    _q = np.concatenate([p[-2:-1], p, p[1:2]]) if closed else np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]])
    _all = []
    for _i in range(1, len(_q) - 2):
        _a, _b, _c, _d = _q[_i - 1:_i + 3]
        _t = np.cumsum([0, *(math.sqrt(np.linalg.norm(_v)) for _v in (_b - _a, _c - _b, _d - _c))])
        _s = (_t[1] + (_t[2] - _t[1]) * np.arange(fine) / fine)[:, None]
        _mix = lambda _m, _n, _i, _j: ((_t[_j] - _s) * _m + (_s - _t[_i]) * _n) / (_t[_j] - _t[_i])     # noqa: B023, E731
        _ab, _bc, _cd = _mix(_a, _b, 0, 1), _mix(_b, _c, 1, 2), _mix(_c, _d, 2, 3)
        _all.append(_mix(_mix(_ab, _bc, 0, 2), _mix(_bc, _cd, 1, 3), 1, 2))
    return np.concatenate([*_all, p[-1:]])


class Turned:
    """A shape turned about an upright axis, as on a lathe: its x is how far from the axis, its y how high. degrees: less than 360 leaves a gap."""

    def __init__(self, shape, at=(0.0, 0.0), base=0.0, degrees=360.0, start=0.0):
        self.shape, self.at, self.base, self.height = shape, (float(at[0]), float(at[1])), float(base), shape.reach
        self._half, self._middle = math.radians(degrees) / 2, math.radians(start + degrees / 2)

    def depth(self, x, y, z=None):
        if z is None:
            raise ValueError("what is turned about an axis is for a device with a height")
        _x, _y = x - self.at[0], y - self.at[1]
        _far = np.hypot(_x, _y)
        _in = self.shape.depth(_far, z - self.base)
        if self._half < math.pi - 1e-9:
            _a = np.abs((np.arctan2(_y, _x) - self._middle + math.pi) % (2 * math.pi) - math.pi)
            _in = np.minimum(_in, _far * np.sin(np.clip(self._half - _a, -math.pi / 2, math.pi / 2)))
        return _in

    def seen(self, x, y):
        return self.shape.reach - np.hypot(x - self.at[0], y - self.at[1])


class Ball:
    def __init__(self, middle, radius):
        self.middle, self.radius = tuple(map(float, middle)), float(radius)
        self.at, self.base, self.height = self.middle[:2], self.middle[2] - radius, 2 * self.radius

    def depth(self, x, y, z=None):
        _a, _b, _c = self.middle
        return self.radius - np.sqrt((x - _a) ** 2 + (y - _b) ** 2 + (z - _c) ** 2)

    def bounds(self):
        return np.array(self.middle) - self.radius, np.array(self.middle) + self.radius

    def seen(self, x, y):
        return self.radius - np.hypot(x - self.middle[0], y - self.middle[1])


class Thread:
    """A straight thread with round ends, from the middle of the one to the middle of the other."""

    def __init__(self, a, b, radius):
        self.a, self.b, self.radius = np.array(a, float), np.array(b, float), float(radius)
        self.at, self.base, self.height = tuple((self.a + self.b)[:2] / 2), float(min(a[2], b[2]) - radius), float(abs(b[2] - a[2]) + 2 * radius)

    def _far(self, places, a, b):
        _w = b - a
        _t = np.clip(sum((_p - _a) * _c for _p, _a, _c in zip(places, a, _w)) / max(float(_w @ _w), 1e-30), 0, 1)
        return np.sqrt(sum((_p - _a - _t * _c) ** 2 for _p, _a, _c in zip(places, a, _w)))

    def depth(self, x, y, z=None):
        return self.radius - self._far((x, y, z), self.a, self.b)

    def bounds(self):
        return np.minimum(self.a, self.b) - self.radius, np.maximum(self.a, self.b) + self.radius

    def way(self, x, y, z):
        _t = (self.b - self.a) / np.linalg.norm(self.b - self.a)
        return _t.reshape(3, *(1,) * np.ndim(x)) * np.ones(np.broadcast_shapes(np.shape(x), np.shape(y), np.shape(z)))

    def seen(self, x, y):
        return self.radius - self._far((x, y), self.a[:2], self.b[:2])


class Grown:
    """A body and so much round it."""

    def __init__(self, body, by):
        self.body, self.by = body, float(by)
        self.at, self.base, self.height = body.at, body.base - by, body.height + 2 * by

    def depth(self, x, y, z=None):
        return self.body.depth(x, y, z) + self.by

    def bounds(self):
        _low, _high = self.body.bounds() if hasattr(self.body, "bounds") else (np.full(3, -np.inf), np.full(3, np.inf))
        return _low - self.by, _high + self.by

    def seen(self, x, y):
        return self.body.seen(x, y) + self.by


@lru_cache(8)
def _solid(path, changed, fine):
    """How deep inside a body from a file each of its places is, in places, [x][y][z] with z upward, and its sides in shares of x."""
    _in, _sides = files.body(path, fine)
    _in = np.pad(np.transpose(_in, (0, 2, 1))[:, ::-1].astype(bool), 2)         # there y is upward and z toward the viewer
    return distance_transform_edt(_in) - distance_transform_edt(~_in) + np.where(_in, -0.5, 0.5), np.array([_sides[0], _sides[2], _sides[1]])


class Model:
    """A body of triangles (STL, OBJ), so many nm wide, standing on its base, its middle over `at`."""

    def __init__(self, path, width, at=(0.0, 0.0), base=0.0, turn=0.0, fine=96):
        path = os.path.expanduser(path)
        self._deep, _sides = _solid(os.path.abspath(path), os.path.getmtime(path), fine)
        self._side = _sides * width
        self._cell = self._side / (np.array(self._deep.shape) - 4)
        self.at, self.base, self.height, self._turn = (float(at[0]), float(at[1])), float(base), float(self._side[2]), math.radians(turn)

    def depth(self, x, y, z=None):
        if z is None:
            raise ValueError("a body from a file is for a device with a height")
        x, y, z = np.broadcast_arrays(np.asarray(x, float) - self.at[0], np.asarray(y, float) - self.at[1], np.asarray(z, float) - self.base)
        _c, _s = math.cos(self._turn), math.sin(self._turn)
        _p = np.stack([_c * x + _s * y + self._side[0] / 2, _c * y - _s * x + self._side[1] / 2, z])
        _whole = self._side.reshape(3, *(1,) * x.ndim)
        _beyond = np.linalg.norm(np.maximum(0, np.maximum(-_p, _p - _whole)), axis=0)      # the file's box is no more than the body
        _in = map_coordinates(self._deep, _p / self._cell.reshape(_whole.shape) + 1.5, order=1, mode="nearest") * self._cell.mean()
        return np.where(_beyond > 0, np.minimum(_in, -_beyond), _in)

    def seen(self, x, y):
        _z = (np.arange(12) + 0.5) / 12 * self.height + self.base
        return np.max([self.depth(x, y, _h) for _h in _z], 0)
