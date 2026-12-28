"""The wave among pillars that stand on the ground, each of its own height: what each scatters is what the others meet.

The plane's method (arrangement.py) once for every mode of the vertical: between pillars the modes do not mix, at a
pillar they do. Exact, for any heights, as long as no pillar reaches into the circle around another. The equation of
all pillars together is solved by m00nny_utils.blocks (vector instructions, or a card: M00NNY_DEVICE=opencl or cuda)."""
import numpy as np
from scipy.special import hankel1e, jve

from m00nny_utils.blocks.solver import Blocks, solve

from .pillar import REACH


class StandingWave:
    """places, the Pillar of each kind (places.size says which), and the azimuth (radians) the wave goes toward."""

    def __init__(self, places, pillars, angle=0.0, tolerance=1e-8, threads=1):
        self.places, self.pillars, self.angle = places, pillars, angle
        _first = pillars[0]
        self.vertical, self.m, self.along, self.rise = _first.vertical, _first.m, _first.along, _first.rise
        self.outside, self.kept = _first.outside, max(_p.kept for _p in pillars)
        _n, _q, _all, _kept = len(places), len(self.m), len(self.outside.gamma), self.kept
        _z, _which = places.position, places.size
        _radius = np.array([_p.radius for _p in pillars])
        _d = _z[:, None] - _z[None, :]
        _gap = np.abs(_d) - _radius[_which][:, None] - _radius[_which][None, :]
        _gap[np.diag_indices(_n)] = np.inf
        if _gap.min() <= 0:
            _i, _j = np.unravel_index(_gap.argmin(), _gap.shape)
            raise ValueError(f"pillars {_i} and {_j} are too near each other: the circles around them overlap")
        self._turn = np.exp(-1j * np.outer(places.turn, self.m))   # from a pillar's own axes to the plane's
        _shift = np.exp(1j * self.along * np.real(np.conj(np.exp(1j * angle)) * _z))
        self.plane = _shift[:, None] * 1j ** (self.m % 4) * np.exp(-1j * self.m * angle)
        # a round pillar keeps the orders apart: a small matrix for each, instead of a large one for all
        self._round = all(hasattr(_p, "by_order") for _p in pillars)
        if self._round:
            _parts = [_p.by_order() for _p in pillars]
            self._t, self._base = np.stack([_t for _t, _ in _parts]), [_b for _, _b in _parts]
        else:
            _parts = [_p.scatter() for _p in pillars]
            self._t = [_t[:, :, :_kept].reshape(_all * _q, -1) for _t, _ in _parts]
            self._base = [_b for _, _b in _parts]
        _own = self._each(lambda _i, _here: self._lone(_i, self.plane[_here] * np.conj(self._turn[_here])))
        self.met, self.how = np.zeros((_n, _kept, _q), complex), None
        if _n > 1 and _kept:
            _between = self._couple(_d, _radius)
            self.met, self.how = solve([_between, self._scatterers()], _between @ _own[:, :_kept].ravel(), tolerance=tolerance, threads=threads)
            self.met = self.met.reshape(_n, _kept, _q)
        self.out = _own + (self._scatter(self.met) if _kept else 0)

    def _lone(self, kind, plane):
        """What a pillar of this kind makes of the wave from above alone: [place, mode, order]."""
        _base = self._base[kind]
        return np.einsum("ap,ja->jpa", _base, plane) if self._round else np.einsum("pab,jb->jpa", _base, plane)

    def _each(self, make):
        _ret = np.zeros((len(self.places), len(self.outside.gamma), len(self.m)), complex)
        for _i in range(len(self.pillars)):
            _here = np.flatnonzero(self.places.size == _i)
            if len(_here):
                _ret[_here] = make(_i, _here) * self._turn[_here][:, None]
        return _ret

    def _scatter(self, met):
        """What the pillars make of what they meet, in every mode."""
        _turned = met * np.conj(self._turn)[:, None]
        if self._round:
            return self._each(lambda _i, _here: np.einsum("apk,jka->jpa", self._t[_i][np.abs(self.m)], _turned[_here]))
        return self._each(lambda _i, _here: (_turned[_here].reshape(len(_here), -1) @ self._t[_i].T).reshape(
            len(_here), -1, len(self.m)))

    def _scatterers(self):
        """The same as a matrix, in the kept modes alone. A number's place: pillar, mode, order."""
        _n, _kept, _q = self.met.shape
        _start = np.arange(_n) * _kept * _q
        if self._round:         # order and its opposite scatter alike
            _orders = np.arange(_q)
            _bank = self._t[:, :, :_kept].reshape(-1, _kept, _kept)
            _place = (_start[:, None] + _orders).ravel()
            _kind = (self.places.size[:, None] * self._t.shape[1] + np.abs(self.m)).ravel()
            return Blocks(_bank, np.stack([_place, _place, _kind], axis=1), (_n * _kept * _q,) * 2, _q, _q)
        _kinds, _first, _kind = np.unique(np.stack([self.places.size, self.places.turn], axis=1), axis=0,
                                          return_index=True, return_inverse=True)
        _bank = []
        for _i in _first:
            _turn = np.tile(self._turn[_i], _kept)
            _bank.append(_turn[:, None] * self._t[self.places.size[_i]][:_kept * _q] * np.conj(_turn))
        return Blocks(np.stack(_bank), np.stack([_start, _start, _kind.ravel()], axis=1), (_n * _kept * _q,) * 2)

    def _couple(self, d, radius):
        """What leaves order b of one place as what comes in at order a of another, for each kept mode, as a matrix; both
        over their size at R. Two pairs that stand alike share their block: a lattice has few."""
        _n, _kept, _q = self.met.shape
        _most, _r = int(self.m[-1]), radius[self.places.size]
        _j, _l = np.nonzero(~np.eye(_n, dtype=bool))
        _alike = np.stack([np.round(d[_j, _l].real, 9), np.round(d[_j, _l].imag, 9), _r[_j], _r[_l]], axis=1) + 0.0
        _, _first, _pair = np.unique(_alike, axis=0, return_index=True, return_inverse=True)
        _pair, _apart = _pair.ravel(), d[_j[_first], _l[_first]]
        _to, _from, _far, _angle = _r[_j[_first]], _r[_l[_first]], np.abs(_apart), np.angle(_apart)
        _orders = np.arange(-2 * _most, 2 * _most + 1)
        _pick = self.m[None, :] - self.m[:, None] + 2 * _most
        _spin = np.exp(1j * _orders[:, None] * _angle)
        _bank, _entries, _made = [], [], 0
        for _p in range(_kept):
            _g = self.outside.gamma[_p]
            _near = np.flatnonzero(_g.imag * (_far - _to - _from) < REACH)
            _h = hankel1e(_orders[:, None], _g * _far[_near]) * _spin[:, _near] \
                * np.exp(1j * _g * (_far[_near] - _from[_near]) + _g.imag * _to[_near])
            _bank.append((_h[_pick] * jve(self.m[:, None], _g * _to[_near])[:, None]
                          / hankel1e(self.m[:, None], _g * _from[_near])[None]).transpose(2, 0, 1))
            _number = np.full(len(_far), -1)
            _number[_near] = _made + np.arange(len(_near))
            _made += len(_near)
            _here = np.flatnonzero(_number[_pair] >= 0)
            _entries.append(np.stack([(_j[_here] * _kept + _p) * _q, (_l[_here] * _kept + _p) * _q, _number[_pair[_here]]], axis=1))
        return Blocks(np.concatenate(_bank), np.concatenate(_entries), (_n * _kept * _q,) * 2)

    def _seen(self, index):
        """(the pillar, what leaves it, what it meets, the plane wave there), in its own axes."""
        _back = np.conj(self._turn[index])
        return self.pillars[self.places.size[index]], self.out[index] * _back, self.met[index] * _back, self.plane[index] * _back

    def tips(self):
        """The size of the wave at every tip, the wave from above being 1."""
        return np.array([_p.tip(_o, _m, _w) for _p, _o, _m, _w in map(self._seen, range(len(self.places)))])

    def alone(self):
        """The same, were each pillar the only one."""
        _ret = np.empty(len(self.places))
        for _i in range(len(self.places)):
            _p, _, _met, _plane = self._seen(_i)
            _ret[_i] = _p.tip(self._lone(self.places.size[_i], _plane[None])[0], np.zeros_like(_met), _plane)
        return _ret

    def _modes(self, z):
        """The mode coefficients of all that is scattered, at places outside every circle."""
        _gamma = self.outside.gamma
        _sum = np.zeros((len(_gamma), len(z)), complex)
        for _i, _at in enumerate(self.places.position):
            _off = z - _at
            _r, _own = np.abs(_off), self.pillars[self.places.size[_i]].radius
            for _p in range(len(_gamma)):
                _here = np.flatnonzero(_gamma[_p].imag * (_r - _own) < 14)
                if not len(_here):
                    break                                   # the modes come in the order they die out
                _sum[_p, _here] += _outgoing(_off[_here], _gamma[_p], self.m, self.out[_i, _p], _own)
        return _sum

    def field(self, z, heights, pool=None, chunk=4000):
        """The whole wave at every place z (complex) and height: rows of heights. NaN in the pillars and in the ground."""
        z, heights = np.asarray(z), np.asarray(heights, float)
        _parts = np.array_split(z, max(1, -(-len(z) // chunk), min(len(z) // 40, 32) if pool else 1))
        return np.concatenate(list((pool.map if pool else map)(lambda _z: self._field(_z, heights), _parts)), axis=1)

    def _field(self, z, heights):
        _ret = np.full((len(heights), len(z)), np.nan + 0j)
        _open = np.flatnonzero(heights >= 0)
        _heights = heights[_open]
        _free = np.ones(len(z), bool)
        for _i, _at in enumerate(self.places.position):
            _pillar, _, _met, _plane = self._seen(_i)
            _here = np.flatnonzero(np.abs(z - _at) <= _pillar.radius)
            if len(_here):
                _free[_here] = False
                _own = (z[_here] - _at) * np.exp(-1j * self.places.turn[_i])
                _ret[np.ix_(_open, _here)] = _pillar.inside(_own, _met[:_pillar.kept], _plane, _heights)
        _here = np.flatnonzero(_free)
        _shapes = self.vertical.sample(_heights)[:, self.outside.nodes] @ self.outside.modes
        _back = np.exp(1j * self.along * np.real(np.conj(np.exp(1j * self.angle)) * z[_here]))
        _ret[np.ix_(_open, _here)] = _shapes @ self._modes(z[_here]) + np.outer(self.outside.background(self.rise)(_heights), _back)
        return _ret


def _outgoing(z, gamma, m, coefficients, radius):
    """sum_m coefficients[m] H_m(gamma |z|) / H_m(gamma R) e^{i m arg z}, by the recurrence of H."""
    _r = np.abs(z)
    _x, _turn, _most = gamma * _r, z / _r, int(m[-1])
    _c = coefficients / hankel1e(m, gamma * radius)
    _low, _high = hankel1e(0, _x), hankel1e(1, _x)
    _sum, _spin = _c[_most] * _low, np.ones_like(_turn)
    for _m in range(1, _most + 1):
        _spin = _spin * _turn
        _sum = _sum + _high * (_c[_most + _m] * _spin + (-1) ** _m * _c[_most - _m] * np.conj(_spin))
        _low, _high = _high, 2 * _m / _x * _high - _low
    return _sum * np.exp(1j * gamma * (_r - radius))
