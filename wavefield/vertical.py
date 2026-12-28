"""The direction along the pillars: z from the ground up, by finite elements, and open at the top.

Above everything the elements turn into the complex plane, where a wave that leaves dies out (a perfectly matched
layer), so the open space over the pillars has a finite list of modes. A region is all z above one floor: the ground
(floor 0), or the top of a pillar. Over a region a wave is sum_p c_p(x, y) mode_p(z), and each c_p obeys the plane
equation with its own wavenumber gamma_p: that is what lets the plane's methods carry over.
"""
from functools import cached_property

import numpy as np
from scipy.linalg import eig

SIGN = {"zero": -1.0, "free": 1.0}  # what a flat wall turns a wave that falls on it into


def _lobatto(degree):
    """The nodes on [-1, 1], and a function giving (values, slopes) of their polynomials at points."""
    _legendre = np.polynomial.legendre
    _p = np.zeros(degree + 1)
    _p[-1] = 1
    _nodes = np.concatenate([[-1.0], np.sort(_legendre.legroots(_legendre.legder(_p)).real), [1.0]])
    _inverse = np.linalg.inv(_legendre.legvander(_nodes, degree))
    _slope = np.stack([np.append(_legendre.legder(_row), 0.0) for _row in np.eye(degree + 1)])
    return _nodes, lambda x: (_legendre.legvander(x, degree) @ _inverse,
                              _legendre.legvander(x, degree) @ _slope.T @ _inverse)


class Vertical:
    """The elements for floors (heights above the ground, the ground itself always among them) at wavenumber k.

    layer: how far, in wavelengths, the open end goes into the complex plane. above: how far over the highest floor the space stays real. corners: the floors with a rim, where elements shrink."""

    def __init__(self, k, floors, wall="zero", ground="zero", above=None, corners=(), degree=8, layer=1.0):
        self.k, self.wall, self.ground = float(k), wall, ground
        self.floors = np.unique(np.concatenate([[0.0], np.asarray(floors, float)]))
        _length = 2 * np.pi / self.k
        self.end = self.floors[-1] + (above or 0.25 * _length)
        self.degree = degree
        _corners = {float(_c) for _c in corners}
        _edges = [0.0]
        for _low, _high in zip(self.floors, np.append(self.floors[1:], self.end)):
            _from = [_low + (_high - _low) * _s for _s in (0.02, 0.15)] if _low in _corners else []
            _to = [_high - (_high - _low) * _s for _s in (0.15, 0.02)] if _high in _corners else []
            for _next in [*_from, *_to, _high]:
                _count = int(np.ceil((_next - _edges[-1]) / (0.6 * _length)))
                _edges += list(np.linspace(_edges[-1], _next, _count + 1)[1:])
        # the turn is slight: a steep one makes modes that are huge at the end, and digits are lost between them
        _reach = max(3.0, 0.8 * self.end / _length)
        _layer = self.end + (_reach + 1j * layer) * _length * np.linspace(0, 1, int(np.ceil(_reach / 0.6)) + 1)[1:]
        self.edges = np.concatenate([_edges, _layer]).astype(complex)
        _unit, self._basis = _lobatto(degree)
        _x, _w = np.polynomial.legendre.leggauss(degree + 2)
        _value, _slope = self._basis(_x)
        self._gauss = (_x, _w, _value)
        self._mass = (_value.T * _w) @ _value
        self._stiff = (_slope.T * _w) @ _slope
        _low, _size = self.edges[:-1], np.diff(self.edges)
        self.count = degree * len(_size) + 1               # nodes; the last is held at 0
        self.z = np.append((_low[:, None] + _size[:, None] * (_unit[None, :-1] + 1) / 2).ravel(), self.edges[-1])
        self._regions = {}

    def region(self, floor):
        _which = int(np.argmin(np.abs(self.floors - floor)))
        if _which not in self._regions:
            self._regions[_which] = Region(self, _which)
        return self._regions[_which]

    def sample(self, z):
        """The matrix from node values to values at real heights z (0 to end)."""
        _z = np.asarray(z, float)
        _real = self.edges.real
        _e = np.clip(np.searchsorted(_real, _z, side="right") - 1, 0, len(_real) - 2)
        _value, _ = self._basis(2 * (_z - _real[_e]) / (_real[_e + 1] - _real[_e]) - 1)
        _ret = np.zeros((len(_z), self.count))
        _ret[np.arange(len(_z))[:, None], _e[:, None] * self.degree + np.arange(self.degree + 1)] = _value
        return _ret

    def weigh(self, function, low=0.0, high=None):
        """The integral of function(z) times each node's polynomial, over the elements from low to high (or to the end)."""
        _x, _w, _value = self._gauss
        _ret = np.zeros(self.count, complex)
        for _i, (_a, _b) in enumerate(zip(self.edges[:-1], self.edges[1:])):
            _middle = (_a + _b).real / 2
            if _middle > low and (high is None or _middle < high):
                _ret[_i * self.degree:(_i + 1) * self.degree + 1] += _value.T @ (
                    _w * function(_a + (_b - _a) * (_x + 1) / 2)) * (_b - _a) / 2
        return _ret


class Region:
    """All z above one floor. first: its lowest free node. modes: columns of node values, mass-normalized."""

    def __init__(self, vertical, which):
        _v = self.vertical = vertical
        self.floor = float(_v.floors[which])
        self.rest = _v.wall if which else _v.ground        # the condition on the floor itself
        self.sign = SIGN[self.rest]
        _element = int(np.argmin(np.abs(_v.edges - self.floor)))
        self.first = _element * _v.degree + (self.rest == "zero")
        self.nodes = np.arange(self.first, _v.count - 1)
        _mass, _stiff = (np.zeros((_v.count, _v.count), complex) for _ in range(2))
        for _i in range(_element, len(_v.edges) - 1):
            _size = _v.edges[_i + 1] - _v.edges[_i]
            _s = slice(_i * _v.degree, (_i + 1) * _v.degree + 1)
            _mass[_s, _s] += _v._mass * _size / 2
            _stiff[_s, _s] += _v._stiff * 2 / _size
        _cut = np.ix_(self.nodes, self.nodes)
        self.mass = _mass[_cut]
        _square, _modes = eig(_stiff[_cut], self.mass)
        _modes = _modes / np.sqrt(np.einsum("ip,ij,jp->p", _modes, self.mass, _modes))
        _gamma = np.sqrt(_v.k ** 2 - _square)
        _gamma = np.where(_gamma.imag < 0, -_gamma, _gamma)
        _order = np.argsort(_gamma.imag)
        self.gamma, self.modes = _gamma[_order], _modes[:, _order]

    @cached_property
    def weights(self):
        """From node values to mode coefficients."""
        return self.modes.T @ self.mass

    def background(self, rise):
        """The wave that comes down with vertical wavenumber `rise`, and what this floor alone returns: as f(z)."""
        return lambda z: np.exp(-1j * rise * z) + self.returned(rise)(z)

    def returned(self, rise):
        return lambda z: self.sign * np.exp(1j * rise * (z - 2 * self.floor))
