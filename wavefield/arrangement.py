"""The wave among many shapes, from where they stand: what each scatters is what the others meet (Foldy-Lax).

An arrangement is any set of places; the shapes standing there come only as their matrices T (shape.ShapeWave), so
nothing here knows what they look like. Exact as long as no shape reaches into the circle around another."""
from dataclasses import dataclass

import numpy as np
from scipy.special import hankel1

from .shape import HankelTable, outgoing, plane_wave


@dataclass(frozen=True)
class Places:
    """position: complex x + iy. size: which of the given shapes stands there. turn: its angle."""
    position: np.ndarray
    size: np.ndarray
    turn: np.ndarray

    def __post_init__(self):
        if not len(self.position):
            raise ValueError("the arrangement is empty")

    def __len__(self):
        return len(self.position)


def _cycle(sequence, index):
    """The sizes of a repeating order such as 1,2,3,4 taken along `index`, each as an index into its distinct values."""
    _values = np.asarray(sequence, float)
    _distinct, _which = np.unique(_values, return_inverse=True)
    return _distinct, _which[np.asarray(index) % len(_values)]


def lattice(columns, rows, order=(1.0,), angle=90.0):
    """Rows of places a distance 1 apart, the next row 1 away in the direction `angle` (90 square, 60 triangular)."""
    _i, _j = np.meshgrid(np.arange(columns), np.arange(rows), indexing="ij")
    _step = np.exp(1j * np.deg2rad(angle))
    _shift = np.round(_j * _step.real)  # keep a slanted lattice within a block instead of a long slope
    _z = ((_i - _shift) + _j * _step).ravel()
    _distinct, _size = _cycle(order, (_i + _j).ravel())
    return Places(_z - _z.mean(), _size, np.zeros(_z.size)), _distinct


def rings(sides, count=1, order=(1.0,), twist=0.0):
    """`count` polygons one in another, neighbours on the innermost 1 apart, each next a distance 1 farther out and
    turned by `twist` degrees; the sizes follow `order` around each."""
    _inner = 0.5 / np.sin(np.pi / sides)
    _a = 2 * np.pi * np.arange(sides) / sides
    _z = np.concatenate([(_inner + _r) * np.exp(1j * (_a + np.deg2rad(twist) * _r)) for _r in range(count)])
    _distinct, _size = _cycle(order, np.tile(np.arange(sides), count))
    return Places(_z, _size, np.tile(_a, count)), _distinct


def from_table(table):
    """Rows of x, y[, size[, angle in degrees]]."""
    _t = np.atleast_2d(np.asarray(table, float))
    _distinct, _size = np.unique(_t[:, 2] if _t.shape[1] > 2 else np.ones(len(_t)), return_inverse=True)
    return Places(_t[:, 0] + 1j * _t[:, 1], _size,
                  np.deg2rad(_t[:, 3]) if _t.shape[1] > 3 else np.zeros(len(_t))), _distinct


def disordered(places, shift=0.0, turn=0.0, seed=0):
    """Each place moved by a normal error of `shift` along x and y, and turned by one of `turn` degrees."""
    _g = np.random.default_rng(seed)
    _n = len(places)
    return Places(places.position + shift * (_g.normal(size=_n) + 1j * _g.normal(size=_n)), places.size,
                  places.turn + np.deg2rad(turn) * _g.normal(size=_n))


class ArrangementWave:
    """The solution for places, the ShapeWave of each size, and a plane wave going toward `angle` (radians)."""

    def __init__(self, places, shapes, angle=0.0):
        self.places, self.shapes, self.angle = places, shapes, angle
        self.k = shapes[0].k
        if any(_s.k != self.k for _s in shapes):
            raise ValueError("the shapes were solved at different wavelengths")
        _z, _n = places.position, len(places)
        _radius = np.array([_s.radius for _s in shapes])[places.size]
        _gap = np.abs(_z[:, None] - _z[None, :]) - _radius[:, None] - _radius[None, :]
        _gap[np.diag_indices(_n)] = np.inf
        if _gap.min() <= 0:
            _i, _j = np.unravel_index(_gap.argmin(), _gap.shape)
            raise ValueError(f"shapes {_i} and {_j} are too near each other: the circles around them overlap")
        _most = max(_s.orders for _s in shapes)
        self.m = np.arange(-_most, _most + 1)
        _q = len(self.m)
        # T of each place, in the frame of the plane
        self._t = np.zeros((_n, _q, _q), complex)
        for _i, _shape in enumerate(shapes):
            _pad = _most - _shape.orders
            _full = np.zeros((_q, _q), complex)
            _full[_pad:_q - _pad, _pad:_q - _pad] = _shape.T
            _here = places.size == _i
            _turn = np.exp(-1j * np.outer(places.turn[_here], self.m))
            self._t[_here] = _turn[:, :, None] * _full * np.conj(_turn)[:, None, :]
        # what the outgoing order n of place l is as an incident order m at place j
        _d = _z[:, None] - _z[None, :]
        _far = np.abs(_d) + np.eye(_n)
        _h = {_v: hankel1(_v, self.k * _far) * np.exp(1j * _v * np.angle(_d)) * (1 - np.eye(_n))
              for _v in range(-2 * _most, 2 * _most + 1)}
        self._between = np.empty((_n, _q, _n, _q), complex)
        for _a in range(_q):
            for _b in range(_q):
                self._between[:, _a, :, _b] = _h[_b - _a]
        self.plane = plane_wave(self.k, self.m, angle, _z)
        _met = np.einsum("jab,jblc->jalc", self._t, self._between).reshape(_n * _q, _n * _q)
        self.out = np.linalg.solve(np.eye(_n * _q) - _met,
                                   np.einsum("jab,jb->ja", self._t, self.plane).ravel()).reshape(_n, _q)
        self.met = self.plane + np.einsum("jalc,lc->ja", self._between, self.out)

    def _own(self, index, coefficients):
        """Coefficients at a place, seen by the shape that stands there (its own axes and orders)."""
        _shape = self.shapes[self.places.size[index]]
        _pad = (len(self.m) - len(_shape.m)) // 2
        return _shape, (coefficients * np.exp(1j * self.m * self.places.turn[index]))[_pad:len(self.m) - _pad]

    def gain(self):
        """The wall signal at each place over that of the same shape standing alone in the plane wave."""
        _ret = np.empty(len(self.places))
        for _i in range(len(self.places)):
            _shape, _met = self._own(_i, self.met[_i])
            _, _alone = self._own(_i, self.plane[_i])
            _ret[_i] = _shape.response(_met) / _shape.response(_alone)
        return _ret

    def far(self, angles):
        """The amplitude f of the scattered wave: psi -> sqrt(2 / (pi k r)) exp(i k r - i pi / 4) f(angle)."""
        _a = np.atleast_1d(angles)
        _phase = np.exp(-1j * self.k * np.real(np.conj(np.exp(1j * _a))[:, None] * self.places.position[None, :]))
        return np.einsum("aj,jm,am->a", _phase, self.out * (-1j) ** (self.m % 4), np.exp(1j * np.outer(_a, self.m)))

    def cross_section(self):
        """(all that is scattered, how far it is from all that the plane wave lost): lengths; the second a fraction."""
        _reach = np.abs(self.places.position).max() + max(_s.radius for _s in self.shapes)
        _n = 4 * int(np.ceil(self.k * _reach)) + 64
        _all = (np.abs(self.far(2 * np.pi * np.arange(_n) / _n)) ** 2).mean() * 4 / self.k
        _lost = -4 / self.k * self.far(self.angle)[0].real
        return float(_all), float(abs(_all - _lost) / _all) if _all else 0.0

    def field(self, x, y, pool=None, detail=8, chunk=1500):
        """psi on the grid of x and y (rows of y, the lowest first); NaN inside the shapes. pool: an executor to share.

        Close to a wall its error grows within about 1 / (detail * nodes) of the outline."""
        _grid = np.asarray(x)[None, :] + 1j * np.asarray(y)[:, None]
        _z = _grid.ravel()
        _psi = np.exp(1j * self.k * np.real(np.conj(np.exp(1j * self.angle)) * _z))
        _most = self.k * (np.abs(_z).max() + np.abs(self.places.position).max() + max(_s.radius for _s in self.shapes))
        _table = HankelTable(1e-6 * _most, 1.01 * _most, 40000)
        _jobs = []
        for _i, _at in enumerate(self.places.position):
            _shape, _met = self._own(_i, self.met[_i])
            _close = np.abs(_z - _at) <= _shape.radius * 1.02
            _jobs += [(self._far_part, _i, _part) for _part in np.array_split(np.flatnonzero(~_close), 1 + _z.size // 200000)]
            _close = np.flatnonzero(_close)
            _own = (_z[_close] - _at) * np.exp(-1j * self.places.turn[_i])
            _solid = _shape.curve.contains(_own)
            _psi[_close[_solid]] = np.nan
            _close, _own = _close[~_solid], _own[~_solid]
            _layers = _shape.layers(_met, detail)
            _jobs += [(self._near_part, _shape, _layers, _close[_c:_c + chunk], _own[_c:_c + chunk])
                      for _c in range(0, len(_close), chunk)]
        for _index, _value in (pool.map if pool else map)(lambda _job: _job[0](_z, _table, *_job[1:]), _jobs):
            _psi[_index] += _value
        return _psi.reshape(_grid.shape)

    def _far_part(self, z, table, place, index):
        return index, outgoing(z[index] - self.places.position[place], self.k, self.m, self.out[place], table)

    def _near_part(self, _z, table, shape, layers, index, own):
        return index, shape.near(own, layers, table)
