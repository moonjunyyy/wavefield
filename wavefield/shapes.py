"""Shapes seen from above, for what stands in a device: circle(2) | box(1, 6).turned(30), ring(5, 4) - box(20, 1).

A shape is how deep inside it a place is: nm to its edge, above 0 inside and below 0 outside. So shapes are joined (|), cut to what they
share (&) and taken from each other (-), and an edge between two cells of a grid falls where it is, not on the nearest of them.
"""
import math
import os

import numpy as np
from m00nny_utils.simulator import vectors

from . import curves
from .native import native

WORKERS = int(os.environ.get("WAVEFIELD_WORKERS", 0)) or max(1, (os.cpu_count() or 1) // 4)


class Shape:
    def __init__(self, depth, reach):
        """depth(x, y): nm to the edge from inside. reach: how far from its middle anything of it is."""
        self.depth, self.reach = depth, reach

    def __or__(self, other):
        return Shape(lambda _x, _y: np.maximum(self.depth(_x, _y), other.depth(_x, _y)), max(self.reach, other.reach))

    def __and__(self, other):
        return Shape(lambda _x, _y: np.minimum(self.depth(_x, _y), other.depth(_x, _y)), min(self.reach, other.reach))

    def __sub__(self, other):
        return Shape(lambda _x, _y: np.minimum(self.depth(_x, _y), -other.depth(_x, _y)), self.reach)

    def moved(self, x, y):
        return Shape(lambda _x, _y: self.depth(_x - x, _y - y), self.reach + math.hypot(x, y))

    def turned(self, degrees):
        _c, _s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
        return Shape(lambda _x, _y: self.depth(_c * _x + _s * _y, _c * _y - _s * _x), self.reach)

    def scaled(self, by):
        return Shape(lambda _x, _y: by * self.depth(_x / by, _y / by), by * self.reach)


def circle(radius):
    return Shape(lambda _x, _y: radius - np.hypot(_x, _y), radius)


def ring(radius, thickness):
    """A wall of this thickness along a circle; the radius is to its middle."""
    return Shape(lambda _x, _y: thickness / 2 - np.abs(np.hypot(_x, _y) - radius), radius + thickness / 2)


def box(width, depth=None):
    _w, _d = width / 2, (width if depth is None else depth) / 2

    def _depth(x, y):
        _x, _y = np.abs(x) - _w, np.abs(y) - _d
        return -np.hypot(np.maximum(_x, 0), np.maximum(_y, 0)) - np.minimum(np.maximum(_x, _y), 0)
    return Shape(_depth, math.hypot(_w, _d))


def polygon(*outlines, even=True):
    """[n][2] corners, one after another; more of them are more parts, or holes: inside is where an odd number of them is round it."""
    _all = [np.asarray(_p, float).reshape(-1, 2) for _p in outlines]
    if not _all or min(map(len, _all)) < 3:
        raise ValueError("a polygon has three corners or more")
    _points, _starts = np.ascontiguousarray(np.concatenate(_all)), np.cumsum([0] + [len(_p) for _p in _all[:-1]]).astype(np.int32)

    def _depth(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        _out = np.empty(x.size)
        native.depth(np.ascontiguousarray(x).ravel(), np.ascontiguousarray(y).ravel(), _points, _starts, even, _out, WORKERS)
        return _out.reshape(x.shape)
    return Shape(_depth, float(np.hypot(*_points.T).max()))


def picture(path, width, height=None):
    """The dark parts of a picture (PNG, JPG ..) or what an SVG fills, so many nm wide, about its middle. Dots become curves first
    (m00nny_utils.simulator.vectors), so that no steps are left; python -m m00nny_utils.simulator.vectors a.png a.svg keeps those."""
    _parts, _wide, _high = vectors.outlines(os.path.expanduser(path))
    _across, _down = width / _wide, (width * _high / _wide if height is None else height) / _high
    _all = None
    for _lines, _even in _parts:
        _lines = [np.stack([(_l[:, 0] - _wide / 2) * _across, (_high / 2 - _l[:, 1]) * _down], -1) for _l in _lines if len(_l) > 2]
        if _lines:
            _one = polygon(*_lines, even=_even)
            _all = _one if _all is None else _all | _one
    return _all


def outline(curve, points=160):
    """A closed curve of curves.py."""
    _z = curve.at(np.arange(points) * 2 * np.pi / points)
    return polygon(np.stack([_z.real, _z.imag], -1))


def folded(radius, arms=4, thickness=0.35, opened=0.0):
    """A skin folded into arms, as long as the circle of this radius is round; opened 1: that circle."""
    _c = curves.folded(arms, thickness, opened)
    return outline(_c.scaled(2 * math.pi * radius / _c.perimeter()))


def crescent(radius, depth=0.5):
    """A circle with a hollow in its side."""
    _c = curves.crescent(depth)
    return outline(_c.scaled(2 * math.pi * radius / _c.perimeter()))


# ── where things stand: (x, y) of each ──

def around(count, radius, turn=0.0):
    """On a circle, the first at `turn` degrees."""
    return [(radius * math.cos(_a), radius * math.sin(_a)) for _a in (math.radians(turn) + 2 * math.pi * _i / count for _i in range(count))]


def rows(columns, rows, spacing, slant=90.0):
    """In rows about the middle; slant 60: each in the gap of the row below."""
    _c, _s = math.cos(math.radians(slant)), math.sin(math.radians(slant))
    _all = [(spacing * (_i + ((_j * _c) % 1.0)), spacing * _j * _s) for _j in range(rows) for _i in range(columns)]
    _x, _y = (sum(_v) / len(_all) for _v in zip(*_all))
    return [(_a - _x, _b - _y) for _a, _b in _all]


def in_turn(order, count):
    """The numbers of "1,2,3,4", or of a list, again and again until there are so many; the largest is 1."""
    _v = [float(_n) for _n in (order.replace(" ", "").split(",") if isinstance(order, str) else order) if _n != ""]
    if not _v or min(_v) <= 0:
        raise ValueError("an order is numbers above 0 with commas between")
    return [_v[_i % len(_v)] / max(_v) for _i in range(count)]
