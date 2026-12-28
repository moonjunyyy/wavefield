"""The wave among pillars that stand on the ground, each of its own height: what each scatters is what the others meet.

The plane's method (arrangement.py) once for every mode of the vertical: between pillars the modes do not mix, at a
pillar they do. Exact, for any heights, as long as no pillar reaches into the circle around another."""
import numpy as np
from scipy.sparse import csr_array
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.special import hankel1e, jve

from .pillar import REACH


class StandingWave:
    """places, the Pillar of each kind (places.size says which), and the azimuth (radians) the wave goes toward."""

    def __init__(self, places, pillars, angle=0.0, tolerance=1e-8):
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
        _parts = [_p.scatter() for _p in pillars]
        self._t = [_t[:, :, :_kept].reshape(_all * _q, -1) for _t, _ in _parts]
        self._base = [_b for _, _b in _parts]
        _own = self._each(lambda _i, _here: np.einsum("pab,jb->jpa", self._base[_i], self.plane[_here] * np.conj(self._turn[_here])))
        self.met, self.rounds, self.left = np.zeros((_n, _kept, _q), complex), 0, 0.0
        if _n > 1 and _kept:
            self._between = self._couple(_d, _radius)
            _right = self._meet(_own[:, :_kept]).ravel()

            def step(met):
                _met = met.reshape(_n, _kept, _q)
                return met.ravel() - self._meet(self._scatter(_met, _kept)).ravel()

            def count(_):
                self.rounds += 1

            _size = _right.size
            _met, _ = gmres(LinearOperator((_size, _size), matvec=step, dtype=complex), _right, rtol=tolerance,
                            restart=400, maxiter=3, callback=count, callback_type="pr_norm")
            self.left = float(np.linalg.norm(step(_met) - _right) / np.linalg.norm(_right))
            self.met = _met.reshape(_n, _kept, _q)
        self.out = _own + (self._scatter(self.met, _all) if _kept else 0)

    def _each(self, make):
        _ret = np.zeros((len(self.places), len(self.outside.gamma), len(self.m)), complex)
        for _i in range(len(self.pillars)):
            _here = np.flatnonzero(self.places.size == _i)
            if len(_here):
                _ret[_here] = make(_i, _here) * self._turn[_here][:, None]
        return _ret

    def _scatter(self, met, modes):
        _ret = np.empty((len(met), modes, len(self.m)), complex)
        _q = len(self.m)
        for _i, _t in enumerate(self._t):
            _here = np.flatnonzero(self.places.size == _i)
            if len(_here):
                _own = (met[_here] * np.conj(self._turn[_here])[:, None]).reshape(len(_here), -1)
                _ret[_here] = (_own @ _t[:modes * _q].T).reshape(len(_here), modes, _q) * self._turn[_here][:, None]
        return _ret

    def _couple(self, d, radius):
        """For each kept mode: the outgoing order b of place l as an incident order a at place j, both over their size at R."""
        _n, _q = len(d), len(self.m)
        _far, _angle = np.abs(d) + np.eye(_n), np.angle(d)
        _r = radius[self.places.size]
        _ret = []
        _orders = np.arange(-2 * self.m[-1], 2 * self.m[-1] + 1)
        for _p in range(self.kept):
            _g = self.outside.gamma[_p]
            _j, _l = np.nonzero((_g.imag * (_far - _r[:, None] - _r[None, :]) < REACH) & ~np.eye(_n, dtype=bool))
            _h = hankel1e(_orders[:, None], _g * _far[_j, _l]) * np.exp(1j * _orders[:, None] * _angle[_j, _l])
            _h *= np.exp(1j * _g * (_far[_j, _l] - _r[_l]) + _g.imag * _r[_j])
            _pick = self.m[None, :] - self.m[:, None] + 2 * self.m[-1]
            _block = _h[_pick] * jve(self.m[:, None], _g * _r)[:, None, _j] / hankel1e(self.m[:, None], _g * _r)[None, :, _l]
            if len(_j) > _n * _n // 3:
                _full = np.zeros((_n, _q, _n, _q), complex)
                _full[_j, :, _l] = _block.transpose(2, 0, 1)
                _ret.append(_full.reshape(_n * _q, _n * _q))
            else:                                                               # reaches only the nearest
                _a, _b = np.meshgrid(np.arange(_q), np.arange(_q), indexing="ij")
                _ret.append(csr_array((_block.ravel(), ((_j * _q + _a[..., None]).ravel(), (_l * _q + _b[..., None]).ravel())),
                                      shape=(_n * _q, _n * _q)))
        return _ret

    def _meet(self, out):
        _shape = (len(self.places), len(self.m))
        return np.stack([(_g @ out[:, _p].ravel()).reshape(_shape) for _p, _g in enumerate(self._between)], axis=1)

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
            _ret[_i] = _p.tip(np.einsum("pab,b->pa", self._base[self.places.size[_i]], _plane), np.zeros_like(_met), _plane)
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
