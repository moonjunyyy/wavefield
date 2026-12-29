"""Closed outlines. Each is a smooth curve z(t), t in [0, 2 pi), kept as Fourier coefficients: any number of nodes can
be taken from it. The unit of length is the caller's; the shapes here have circumradius near 1 and are scaled after."""
import numpy as np


class Curve:
    def __init__(self, coefficients):
        """coefficients[m] of exp(i m t), m = 0, 1, .. , -2, -1 as numpy.fft orders them."""
        self._known = {}        # what contains() goes by, by its number of points
        self.c = np.asarray(coefficients, complex)
        self.m = np.fft.fftfreq(len(self.c), 1 / len(self.c))
        if self.area() < 0:  # counter-clockwise, so that the normal points outward
            self.c, self.m = self.c.copy(), -self.m
        _d = self.at(np.linspace(0, 2 * np.pi, 2048, endpoint=False), 1)
        _turn = np.angle(np.roll(_d, -1) / _d).sum() / (2 * np.pi)
        if abs(_turn - 1) > 1e-6:
            raise ValueError("the outline crosses itself")

    def at(self, t, derivative=0):
        return np.exp(1j * np.outer(t, self.m)) @ (self.c * (1j * self.m) ** derivative)

    def area(self):
        return float(np.pi * np.sum(self.m * np.abs(self.c) ** 2))

    def perimeter(self, n=4096):
        return float(np.abs(self.at(np.linspace(0, 2 * np.pi, n, endpoint=False), 1)).mean() * 2 * np.pi)

    def radius(self, n=2048):
        """Of the circle about the origin that holds the outline."""
        return float(np.abs(self.at(np.linspace(0, 2 * np.pi, n, endpoint=False))).max())

    def round(self):
        """Is it a circle about the origin?"""
        _size = np.abs(self.c)
        return bool(_size[np.abs(self.m) != 1].max(initial=0) < 1e-12 * _size.max() and np.sort(_size)[-2] < 1e-12 * _size.max())

    def scaled(self, factor):
        _new = object.__new__(Curve)
        _new.c, _new.m, _new._known = self.c * factor, self.m, {}
        return _new

    def contains(self, z, n=720):
        """Which points lie inside, by the winding number of the outline about each."""
        if n not in self._known:
            self._known[n] = self.at(np.linspace(0, 2 * np.pi, n, endpoint=False)), self.radius()
        _p, _radius = self._known[n]
        _z = np.asarray(z)
        _inside = np.abs(_z) <= _radius
        _q = _p - _z[_inside][:, None]
        _inside[_inside] = np.abs(np.angle(np.roll(_q, -1, axis=1) / _q).sum(axis=1)) > np.pi
        return _inside


def from_points(points, smooth=0.03, harmonics=64):
    """A closed polygon (x, y) as a smooth curve: walked at an even pace, its corners rounded over about the
    fraction `smooth` of its length, about its centroid."""
    _p = np.asarray(points, float)
    _z = _p[:, 0] + 1j * _p[:, 1]
    if abs(_z[0] - _z[-1]) < 1e-12:
        _z = _z[:-1]
    if len(_z) < 3:
        raise ValueError("an outline needs three points or more")
    _z = np.append(_z, _z[0])
    _s = np.insert(np.cumsum(np.abs(np.diff(_z))), 0, 0)
    _n = 16 * harmonics
    _at = np.arange(_n) * _s[-1] / _n
    _even = np.interp(_at, _s, _z.real) + 1j * np.interp(_at, _s, _z.imag)
    _c = np.fft.fft(_even) / _n
    _m = np.fft.fftfreq(_n, 1 / _n)
    _c *= np.exp(-0.5 * (_m * 2 * np.pi * smooth) ** 2)
    _keep = np.abs(_m) < harmonics
    _short = np.zeros(2 * harmonics, complex)
    _short[_m[_keep].astype(int) % (2 * harmonics)] = _c[_keep]
    _x, _y = _z.real, _z.imag  # the centroid of the polygon, taken as the origin
    _cross = _x[:-1] * _y[1:] - _x[1:] * _y[:-1]
    _short[0] -= ((_x[:-1] + _x[1:]) * _cross).sum() / (3 * _cross.sum()) \
        + 1j * ((_y[:-1] + _y[1:]) * _cross).sum() / (3 * _cross.sum())
    return Curve(_short)


def circle():
    return Curve([0, 1, 0, 0])


def ellipse(wide, high):
    """Of these half axes."""
    return Curve([0, (wide + high) / 2, 0, (wide - high) / 2])


def polygon(sides=4, smooth=0.03):
    _t = 2 * np.pi * (np.arange(sides) + 0.5) / sides
    return from_points(np.c_[np.cos(_t), np.sin(_t)], smooth)


def folded(arms=4, thickness=0.35, opened=0.0, smooth=0.012):
    """A skin folded into arms (opened = 0) that swells to a circle (opened = 1). The length of the skin is kept.

    thickness: of an arm, as a fraction of its length from the centre."""
    if not 0 < thickness < 2 * np.sin(np.pi / arms):
        raise ValueError("the arms are too thick to leave a fold between them")
    _points, _half = [], thickness / 2
    for _i in range(arms):
        _a = 2 * np.pi * _i / arms
        _r = np.array([np.cos(_a), np.sin(_a)])
        _n = np.array([-_r[1], _r[0]])
        _points += [_r - _half * _n, _r + _half * _n]
        _b = _a + np.pi / arms  # where this arm meets the next
        _points.append(_half / np.sin(np.pi / arms) * np.array([np.cos(_b), np.sin(_b)]))
    _star = from_points(_points, smooth)
    _c = _star.c * (1 - opened)
    _start = _star.at(np.array([0.0]))[0]  # the circle starts at the same angle, so nothing twists on the way
    _c[1] += opened * np.exp(1j * np.angle(_start)) * abs(_start)
    _mix = Curve(_c)
    return _mix.scaled(_star.perimeter() / _mix.perimeter())


def crescent(depth=0.5, smooth=0.03):
    """A disc with a bite taken from its right side: a concave face. depth: how deep, of the radius."""
    _t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    _z = np.exp(1j * _t)
    _dent = depth * np.exp(-(np.angle(_z) / 0.55) ** 2)
    _z = _z * (1 - _dent)
    return from_points(np.c_[_z.real, _z.imag], smooth)
