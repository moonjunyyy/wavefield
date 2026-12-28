"""Boundary integrals on one closed smooth outline: what layers on it do to the wave and its slope on it.

The logarithm is split off (Kress), so digits are gained exponentially with the nodes. k may be complex (a wave that
dies out): the split is then kept to where the kernel is not yet negligible, or it would cancel huge numbers."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import hankel1e, jv

_EULER = 0.5772156649015329


class Outline:
    def __init__(self, curve, count):
        self.curve = curve
        _n = self.half = count // 2
        self.count = 2 * _n
        self.t = np.pi * np.arange(2 * _n) / _n
        self.z, self.first, self.second = (curve.at(self.t, _i) for _i in range(3))
        self.speed = np.abs(self.first)
        self.normal = -1j * self.first / self.speed
        self.step = np.pi / _n
        self.bend = np.imag(np.conj(self.first) * self.second) / self.speed ** 3
        _diff = self.z[None, :] - self.z[:, None]  # source - point
        self._r = np.abs(_diff)
        self._same = np.eye(2 * _n, dtype=bool)
        self._r[self._same] = 1.0
        _lag = self.t[:, None] - self.t[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            self._log = np.log(4 * np.sin(_lag / 2) ** 2)
            _j = np.arange(2 * _n)
            self._along = 0.5 * (-1.0) ** (_j[:, None] - _j[None, :]) / np.tan(_lag / 2)
        self._log[self._same] = self._along[self._same] = 0.0
        self._along = self._along / self.speed[:, None]
        # the quadrature of log(4 sin^2) times a smooth function
        _q = np.arange(1, _n)
        _w = -(2 * np.pi / _n) * (np.cos(np.outer(_j, _q) * np.pi / _n) / _q).sum(axis=1) \
            - (np.pi / _n ** 2) * (-1.0) ** _j
        self._weight = _w[(_j[:, None] - _j[None, :]) % (2 * _n)]
        self._to_source = np.real(np.conj(-1j * self.first)[None, :] * _diff)
        self._to_point = np.real(np.conj(-1j * self.first)[:, None] * -_diff) * self.speed[None, :] / self.speed[:, None]
        self._to_source[self._same] = self._to_point[self._same] = 0.0
        self._aligned = np.real(np.conj(self.normal)[:, None] * self.normal[None, :])

    def _kernels(self, k):
        """H_0, H_1 / r, J_0, J_1 / r between the nodes, J only where it is needed."""
        _r, _same = self._r, self._same
        _low, _high = _r.min() * 0.99, _r.max() * 1.01
        _at = np.linspace(np.log(_low), np.log(_high), 1200 + int(8 * abs(k) * _high))
        _x = np.exp(_at)
        _h = CubicSpline(_at, np.stack([hankel1e(0, k * _x), hankel1e(1, k * _x)], axis=1))(np.log(_r))
        _turn = np.exp(1j * k * _r)
        if k.imag == 0:
            _j0, _j1 = jv(0, k.real * _r), jv(1, k.real * _r)
        else:
            _short = np.exp(-np.minimum((k.imag * _r / 6) ** 8, 700.0))
            _reach = _short > 1e-18
            _j0, _j1 = np.zeros(_r.shape, complex), np.zeros(_r.shape, complex)
            _j0[_reach], _j1[_reach] = (jv(_i, k * _r[_reach]) * _short[_reach] for _i in (0, 1))
        _j0[_same] = 1.0
        return _h[..., 0] * _turn, _h[..., 1] * _turn / _r, _j0, _j1 / _r

    def _operator(self, whole, logarithmic, diagonal):
        _rest = whole - logarithmic * self._log
        _rest[self._same] = diagonal
        return self._weight * logarithmic + self.step * _rest

    def operators(self, k):
        """(single, double, slope, hyper): twice the single and double layer on the wall, and their slopes across it."""
        k = complex(k)
        _h0, _h1, _j0, _j1 = self._kernels(k)
        _curl = np.imag(np.conj(self.first) * self.second) / (2 * np.pi * self.speed ** 2)  # minus is the diagonal limit
        _single = self._operator(0.5j * _h0 * self.speed, -_j0 / (2 * np.pi) * self.speed,
                                 (0.5j - _EULER / np.pi - np.log(k * self.speed / 2) / np.pi) * self.speed)
        _double, _slope = (self._operator(-0.5j * k * _h1 * _dot, k / (2 * np.pi) * _j1 * _dot, -_curl)
                           for _dot in (self._to_source, self._to_point))
        # the slope of the double layer, by Maue: d/ds S d/ds + k^2 n.S n, with the derivative of the interpolant
        _hyper = self._along @ _single @ self._along + k ** 2 * _single * self._aligned
        return _single, _double, _slope, _hyper
