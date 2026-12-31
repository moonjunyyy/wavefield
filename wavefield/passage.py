"""An electron that comes in from a side of the box: how much of it passes, how much is thrown back, where the rest goes.

    -(h^2 / 2) div (1/m grad psi) + U psi = E psi      by finite volumes on the cells of a Box, as in states.py

Beside its way the box is one of three things.

"closed"    the electron cannot be at the sides (walls, or U above E): a guide. The two ends go on without end as they are at the edge, and what
            goes through them is made of the waves of that cross-section (Lent and Kirkner's boundary, of the cells themselves: what passes and
            what is thrown back are 1 together, to the rounding). Each of these waves that can move is a channel.
"repeat"    a lattice: the same with a phase from one side to the other, so that it may come in at an angle.
"open"      a structure that stands alone: it scatters, into layers round the box that swallow what reaches them. What it takes out of the
            wave is a width. What reaches both sides is a layer without end, and the wave that comes is that of the layers.

Lengths are in any unit L; `scale` = h^2 / 2 m0 in eV L^2. The energy that is asked is that of its motion where it comes in.
"""
import math
from dataclasses import dataclass

import numpy as np
from m00nny_utils.util.words import say
from scipy.linalg import eigh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

LAYER = 24                                      # cells of what swallows, on each side
FINE = 24                                       # cells for a wavelength
CHANNELS = 80                                   # of a guide, at the most


@dataclass
class Passed:
    """wave: [y][x], of 1 where the one that comes in is strongest. passed, reflected: shares of it (None where the box is open).
    channels: how many ways in are open; whole: what passes of all of them together, in quanta 2 e^2 / h of conductance; first: eV where the first one opens.
    slit: where layers from side to side let next to nothing through by themselves, what comes through all the same, as a length.
    width: what is scattered, as a length; angles: (degrees from straight on, width for a radian), where nothing but the structure stands."""
    energy: float
    wave: np.ndarray = None
    passed: float = None
    reflected: float = None
    channels: int = 0
    whole: float = None
    first: float = None
    slit: float = None
    width: float = None
    angles: tuple = None
    lost: float = 0.0                           # what is missing in the balance: of the reckoning, not of the electron
    note: str = ""


def step_of(faces, depth, wall):
    """A wall of so many eV round what is open; a cell that the edge runs through has its share of it."""
    (_fx, _fy) = faces
    _x, _y = (_fx[1:] + _fx[:-1]) / 2, (_fy[1:] + _fy[:-1]) / 2
    _ry, _rx = np.gradient(np.where(np.isfinite(depth), depth, 0.0), _y, _x)
    _across = np.abs(_rx) * np.diff(_fx)[None, :] + np.abs(_ry) * np.diff(_fy)[:, None]
    return wall * np.clip(0.5 - depth / np.maximum(_across, 1e-9 * np.diff(_fx).min()), 0, 1)


def _outward(mu):
    """The factor from one cell to the next of a wave that leaves: 2 cos(k d) = mu."""
    _root = np.sqrt((mu / 2 + 0j) ** 2 - 1)
    return np.where(np.abs(mu) < 2, mu / 2 + 1j * np.sqrt(np.maximum(1 - mu**2 / 4, 0)), np.where(mu > 0, mu / 2 - _root, mu / 2 + _root))


class Passage:
    """faces: (x, y); depth, energy, mass: [y][x], how deep in the open part (0 or less: it cannot be there), U in eV, against the free one's.
    side: where it comes from; beside: "closed", "repeat", "open", or None: closed where it cannot be at the sides of its way in, at `least` eV."""

    def __init__(self, faces, depth, energy, mass, scale, side="top", beside=None, least=0.1, angle=0.0, flux=0.0, about=None):
        self._to = {"left": lambda _v: _v.T, "right": lambda _v: _v.T[::-1], "bottom": lambda _v: _v, "top": lambda _v: _v[::-1]}[side]
        self._back = {"left": lambda _v: _v.T, "right": lambda _v: _v[::-1].T, "bottom": lambda _v: _v, "top": lambda _v: _v[::-1]}[side]
        _along, _wide = (faces[0], faces[1]) if side in ("left", "right") else (faces[1], faces[0])
        self._sign = -1 if side in ("right", "top") else 1
        self.faces = faces
        self.along, self.beside_faces = (_along if self._sign > 0 else -_along[::-1]), _wide
        self.depth, self.u, self.mass = (np.ascontiguousarray(self._to(np.asarray(_v, float))) for _v in (depth, energy, mass))
        self.side, self.scale, self.angle, self.flux, self.about = side, scale, math.radians(angle), flux, about
        self.free = self.depth > 0
        _in = self.free[0]
        if not _in.any():
            raise ValueError(say("the side it comes from is closed to it", "들어오는 변이 전자가 있을 수 없는 재료로 막혀 있습니다"))
        self.floor = float(self.u[0][_in].min())
        _shut = lambda _j: (~self.free[:, _j]) | (self.u[:, _j] > self.floor + least)        # noqa: E731
        if beside is None:
            beside = "closed" if _shut(0)[0] and _shut(-1)[0] else "open"
        self.beside = beside
        self.note = say("The sides of the way are not all closed to it; they are taken as walls.", "길의 옆변에 전자가 닿을 수 있는 곳이 있습니다. 그곳을 벽으로 두고 풀었습니다.") if beside == "closed" and not (_shut(0) & _shut(-1)).all() else ""
        if flux and (beside != "closed" or about is None):
            raise ValueError(say("a flux is put through a ring in a guide: about=(x, y), and walls at the sides", "자속은 옆이 막힌 길 안의 고리에 넣습니다: about=(x, y) 와 막힌 옆변이 있어야 합니다"))
        if angle and beside == "closed":
            raise ValueError(say("in a guide it comes along the way: angle=0", "옆이 막힌 길에서는 길을 따라 들어옵니다: angle=0"))
        self._first = None

    # ── the cells ──

    def _links(self, da, db, depth, free, mass, u):
        """(coupling along, coupling beside, the diagonal without E): of cells with the widths da and db, which may be complex."""
        _a, _b = da[:, None] * mass, db[None, :] * mass
        _ga, _gb = 2 * db[None, :] / (_a[:-1] + _a[1:]), 2 * da[:, None] / (_b[:, :-1] + _b[:, 1:])
        _own = u / self.scale * da[:, None] * db[None, :]
        for _g, _p, _q in ((_ga, (slice(None, -1), slice(None)), (slice(1, None), slice(None))), (_gb, (slice(None), slice(None, -1)), (slice(None), slice(1, None)))):
            _both = free[_p] & free[_q]
            for _in, _out in ((_p, _q), (_q, _p)):
                _cut = free[_in] & ~free[_out]
                _t = np.clip(depth[_in] / np.maximum(depth[_in] - depth[_out], 1e-300), 0.02, 1)
                _own[_in] += np.where(_both, _g, 0) + np.where(_cut, _g / _t, 0)
            _g[~_both] = 0
        return _ga, _gb, _own

    @staticmethod
    def _matrix(free, ga, gb, own, more=()):
        """more: (rows, columns, values) of cells by their numbers in the whole."""
        _n = np.arange(free.size).reshape(free.shape)
        _r, _c, _v = [_n[free]], [_n[free]], [own[free]]
        for _g, _i, _j in ((ga, _n[:-1], _n[1:]), (gb, _n[:, :-1], _n[:, 1:])):
            _up, _down = _g if isinstance(_g, tuple) else (_g, _g)
            _on = _up != 0
            _r += [_i[_on], _j[_on]]
            _c += [_j[_on], _i[_on]]
            _v += [-_up[_on], -_down[_on]]
        for _rows, _columns, _values in more:
            _r.append(_rows)
            _c.append(_columns)
            _v.append(_values)
        _at = np.full(free.size, -1)
        _at[free.ravel()] = np.arange(free.sum())
        _m = coo_matrix((np.concatenate([np.asarray(_x, complex) for _x in _v]), (_at[np.concatenate(_r)], _at[np.concatenate(_c)])), shape=(free.sum(),) * 2).tocsc()
        return splu(_m, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}, diag_pivot_thresh=0.0)

    # ── a guide, or a lattice ──

    def _end(self, which, energy, turn):
        """The waves of the cross-section at an end: (places, G, waves with waves^H G waves = 1, 2 cos(k d))."""
        _da, _db, _free = np.diff(self.along)[which], np.diff(self.beside_faces), self.free[which]
        _m, _j = self.mass[which], np.flatnonzero(_free)
        _g = _db / (_da * _m)
        _one = (slice(which, which + 1) if which >= 0 else slice(-1, None),)
        _, _gb, _own = self._links(np.array([_da]), _db, self.depth[_one], self.free[_one], self.mass[_one], self.u[_one])
        self._sides(_own, np.array([_da]), _db, self.mass[_one], self.free[_one])
        _h = np.diag(_own[0] - energy / self.scale * _da * _db).astype(complex)
        _k = np.arange(len(_db) - 1)
        _h[_k, _k + 1] -= _gb[0]
        _h[_k + 1, _k] -= _gb[0]
        if self.beside == "repeat" and _free[0] and _free[-1]:
            _c = 2 * _da / (_db[0] * _m[0] + _db[-1] * _m[-1])
            _h[0, -1] -= _c * np.conj(turn)
            _h[-1, 0] -= _c * turn
        _h = _h[np.ix_(_j, _j)]
        _h = _h.real if abs(np.imag(turn)) < 1e-14 else _h
        _root = np.sqrt(_g[_j])
        _mu, _v = eigh(_h / _root[:, None] / _root[None, :] + 2 * np.eye(len(_j)))
        return _j, _g[_j], _v / _root[:, None], _mu

    def _sides(self, own, da, db, mass, free):
        """What the two sides beside the way add to the diagonal."""
        if self.beside == "closed":
            for _j in (0, -1):
                own[:, _j] += da / (db[_j] / 2 * mass[:, _j])
        else:
            _both = free[:, 0] & free[:, -1]
            _c = 2 * da / (db[0] * mass[:, 0] + db[-1] * mass[:, -1])
            for _j in (0, -1):
                own[:, _j] += np.where(_both, _c, 0)

    @property
    def first(self):
        """eV of motion that the first channel begins with."""
        if self._first is None:
            _da, _db = np.diff(self.along)[0], np.diff(self.beside_faces)
            _j, _g, _, _mu = self._end(0, self.floor, 1.0)
            _one = eigh(self._across(), np.diag((_da * _db)[_j]), eigvals_only=True, subset_by_index=[0, 0])[0]
            self._first = float(_one * self.scale - self.floor)
        return self._first

    def _across(self):
        _da, _db = np.diff(self.along)[:1], np.diff(self.beside_faces)
        _, _gb, _own = self._links(_da, _db, self.depth[:1], self.free[:1], self.mass[:1], self.u[:1])
        self._sides(_own, _da, _db, self.mass[:1], self.free[:1])
        _h = np.diag(_own[0]) - np.diag(_gb[0], 1) - np.diag(_gb[0], -1)
        if self.beside == "repeat" and self.free[0, 0] and self.free[0, -1]:
            _c = 2 * _da[0] / (_db[0] * self.mass[0, 0] + _db[-1] * self.mass[0, -1])
            _h[0, -1] -= _c
            _h[-1, 0] -= _c
        _j = np.flatnonzero(self.free[0])
        return _h[np.ix_(_j, _j)]

    def _guided(self, energy, channel):
        _e, _da, _db = self.floor + energy, np.diff(self.along), np.diff(self.beside_faces)
        _shape, _long = self.free.shape, self.beside_faces[-1] - self.beside_faces[0]
        _q = math.sqrt(max(energy, 0) * self.mass[0, 0] / self.scale) * math.sin(self.angle) if self.beside == "repeat" else 0.0
        _turn = np.exp(1j * _q * _long)
        _in, _out = (self._end(_w, _e, _turn) for _w in (0, -1))
        _li, _lo = _outward(_in[3]), _outward(_out[3])
        _can, _go = np.flatnonzero(np.abs(_in[3]) < 2 - 1e-9), np.flatnonzero(np.abs(_out[3]) < 2 - 1e-9)
        if not len(_can):
            return Passed(energy, None, 0.0, 1.0, 0, 0.0, note=self.note)
        _can = _can[np.argsort(_in[3][_can])][:CHANNELS]              # the one that moves fastest along the way is the first
        _ga, _gb, _own = self._links(_da, _db, self.depth, self.free, self.mass, self.u)
        self._sides(_own, _da, _db, self.mass, self.free)
        _own = _own.astype(complex) - _e / self.scale * _da[:, None] * _db[None, :]
        _n, _more = np.arange(self.free.size).reshape(_shape), []
        for _row, (_j, _g, _v, _), _l in ((0, _in, _li), (-1, _out, _lo)):
            _own[_row, _j] += _g
            _s = _g[:, None] * ((_v * _l) @ _v.conj().T) * _g[None, :]
            _more.append((np.repeat(_n[_row, _j], len(_j)), np.tile(_n[_row, _j], len(_j)), -_s.ravel()))
        if self.beside == "repeat":
            _on = self.free[:, 0] & self.free[:, -1]
            _c = (2 * _da / (_db[0] * self.mass[:, 0] + _db[-1] * self.mass[:, -1]))[_on]
            _more += [(_n[_on, 0], _n[_on, -1], -_c * np.conj(_turn)), (_n[_on, -1], _n[_on, 0], -_c * _turn)]
        if self.flux:                           # a phase on what crosses a line from the point to the side
            _a, _b = self._point()
            _i = int(np.clip(np.searchsorted((self.along[1:] + self.along[:-1]) / 2, _a) - 1, 0, _shape[0] - 2))
            _p = np.ones(_ga.shape, complex)
            _p[_i, (self.beside_faces[1:] + self.beside_faces[:-1]) / 2 > _b] = np.exp(2j * np.pi * self.flux)
            _ga = (_ga * np.conj(_p), _ga * _p)
        _lu = self._matrix(self.free, _ga, _gb, _own, _more)
        _j, _g, _v, _mu = _in
        if self.beside == "repeat":             # a plane wave, of those of its cross-section that are as fast
            _x = (self.beside_faces[1:] + self.beside_faces[:-1]) / 2
            _a = _v.conj().T @ (_g * np.exp(1j * _q * (_x[_j] - _x[0])))
            _best = int(np.argmax(np.abs(_a)))
            _alike = (np.abs(_mu - _mu[_best]) < 1e-7) & (np.abs(_mu) < 2 - 1e-9)
            _come = np.where(_alike, _a, 0)[:, None]
            if not _alike.any():
                return Passed(energy, None, 0.0, 1.0, 0, 0.0, note=self.note)
            _come /= np.sqrt((np.abs(_come) ** 2).sum())
            _which = 0
        else:
            _come = np.eye(len(_mu))[:, _can]
            _which = min(channel, len(_can)) - 1
        _b = np.zeros((self.free.size, _come.shape[1]), complex)
        _b[_n[0, _j]] = _g[:, None] * (_v @ (_come * (1 / _li - _li)[:, None]))
        _psi = _lu.solve(_b[self.free.ravel()])
        _whole = np.zeros((self.free.size, _come.shape[1]), complex)
        _whole[self.free.ravel()] = _psi
        _whole = _whole.reshape(*_shape, -1)
        _speed_in, _speed_out = np.sqrt(np.maximum(1 - _mu**2 / 4, 0)), np.sqrt(np.maximum(1 - _out[3] ** 2 / 4, 0))
        _r = _v.conj().T @ (_g[:, None] * _whole[0, _j]) - _come
        _t = _out[2].conj().T @ (_out[1][:, None] * _whole[-1, _out[0]])
        _came = (np.abs(_come) ** 2 * _speed_in[:, None]).sum(0)
        _on = np.abs(_mu) < 2 - 1e-9
        _back = (np.abs(_r[_on]) ** 2 * _speed_in[_on, None]).sum(0) / _came
        _through = (np.abs(_t[_go]) ** 2 * _speed_out[_go, None]).sum(0) / _came
        _most = np.abs(_v @ _come[:, _which]).max()
        return Passed(energy, self._back(_whole[..., _which] / _most), float(_through[_which]), float(_back[_which]), len(_can) if self.beside == "closed" else 1, float(_through.sum()), None,
                      lost=float(1 - _through[_which] - _back[_which]), note=self.note)

    def _point(self):
        _x, _y = self.about
        _a, _b = (_x, _y) if self.side in ("left", "right") else (_y, _x)
        return self._sign * _a, _b

    # ── what stands alone ──

    def _alone(self, energy):
        """The wave in the layers that go from side to side: ([along], what passes, what is thrown back, k where it comes in, its part beside the way)."""
        _u, _m, _free = self.u[:, 0], self.mass[:, 0], self.free[:, 0]
        for _v in (self.u, self.mass):
            if np.abs(_v[:, 0] - _v[:, -1]).max() > 1e-6 * (1 + np.abs(_v).max()) or (self.free[:, 0] != self.free[:, -1]).any():
                raise ValueError(say("what reaches one side of the way reaches the other too: a layer goes from side to side; or repeat, or walls at the sides",
                                     "길의 한쪽 변에 닿은 것은 반대쪽 변에도 닿아야 합니다. 층은 끝에서 끝까지입니다. 아니면 repeat 으로 되풀이하거나 옆을 벽으로 막습니다"))
        _e, _da, _s = self.floor + energy, np.diff(self.along), self.scale
        _k = math.sqrt((_e - _u[0]) * _m[0] / _s) if _e > _u[0] else 0.0
        if not _k:
            raise ValueError(say("it cannot move where it comes in", "들어오는 곳에서 움직일 수 없는 에너지입니다"))
        _q = _k * math.sin(self.angle)
        _g = 2 / (_da[:-1] * _m[:-1] + _da[1:] * _m[1:]) * (_free[1:] & _free[:-1])
        _own = ((_u - _e) / _s + _q * _q / _m) * _da + 0j
        for _p, _o in ((slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1))):
            _d = self.depth[:, 0]
            _wall = 2 / (_da[:-1] * _m[:-1] + _da[1:] * _m[1:]) / np.clip(_d[_p] / np.maximum(_d[_p] - _d[_o], 1e-300), 0.02, 1)
            _own[_p] += _g + np.where(_free[_p] & ~_free[_o], _wall, 0)
        _ends = [1 / (_da[_i] * _m[_i]) for _i in (0, -1)]
        _mu = [((_u[_i] - _e) / _s + _q * _q / _m[_i]) * _da[_i] / _ends[_j] + 2 for _j, _i in enumerate((0, -1))]
        _l = [complex(_outward(np.float64(_v))) for _v in _mu]
        _own[0] += _ends[0] * (1 - _l[0])
        _own[-1] += _ends[1] * (1 - _l[1])
        _b = np.zeros(len(_da), complex)
        _b[0] = _ends[0] * (1 / _l[0] - _l[0])
        _on = np.flatnonzero(_free)
        _tri = np.diag(_own) - np.diag(_g, 1) - np.diag(_g, -1) if len(_da) < 400 else None
        _psi = np.zeros(len(_da), complex)
        if _tri is not None:
            _psi[_on] = np.linalg.solve(_tri[np.ix_(_on, _on)], _b[_on])
        else:
            _one = np.ones((len(_da), 1), bool) & _free[:, None]
            _psi[_on] = self._matrix(_one, _g[:, None], np.zeros((len(_da), 0)), _own[:, None]).solve(_b[_on])
        _speed = [_ends[_j] * (_l[_j].imag if abs(_mu[_j]) < 2 else 0.0) for _j in (0, 1)]
        return _psi, float(abs(_psi[-1]) ** 2 * _speed[1] / _speed[0]), float(abs(_psi[0] - 1) ** 2), _k, _q, _l

    def _scattered(self, energy):
        _psi, _pass, _back, _k, _q, _l = self._alone(energy)
        _da, _db = np.diff(self.along), np.diff(self.beside_faces)
        _grow = 2 * math.pi / _k * 1.2 / LAYER
        _far = 1j * 3 * ((np.arange(LAYER) + 0.5) / LAYER) ** 2 * 10.0 / (_k * _grow * LAYER)
        _wide = lambda _d: np.concatenate([_grow * (1 + _far[::-1]), _d, _grow * (1 + _far)])        # noqa: E731
        _pad = lambda _v: np.pad(_v, LAYER, mode="edge")        # noqa: E731
        _ca, _cb = _wide(_da), _wide(_db)
        _depth, _free, _mass, _u = map(_pad, (self.depth, self.free, self.mass, self.u))
        _line = lambda _v: np.broadcast_to(_v[:, LAYER:LAYER + 1], _v.shape)        # noqa: E731  what the layers alone are
        _e = self.floor + energy
        _area = _e / self.scale * _ca[:, None] * _cb[None, :]
        _all = self._links(_ca, _cb, _depth, _free, _mass, _u.astype(complex))
        _bare = self._links(_ca, _cb, *(_line(_v) for _v in (_depth, _free, _mass)), _line(_u).astype(complex))
        _b = np.concatenate([self.beside_faces[0] - _grow * (np.arange(LAYER)[::-1] + 0.5), (self.beside_faces[1:] + self.beside_faces[:-1]) / 2, self.beside_faces[-1] + _grow * (np.arange(LAYER) + 0.5)])
        _t = _grow * (np.arange(LAYER) + 1)
        _kz, _r = math.sqrt(max(_k * _k - _q * _q, 0)), _psi[0] - 1
        _on = np.concatenate([(np.exp(-1j * _kz * _t) + _r * np.exp(1j * _kz * _t))[::-1], _psi, _psi[-1] * np.exp(np.log(_l[1]) * _t / _da[-1])])
        _come = _on[:, None] * np.exp(1j * _q * (_b - _b[len(_b) // 2]))[None, :]

        def act(of, v, free):
            _ga, _gb, _own = of
            _o = (_own - _area) * v
            _o[:-1] -= _ga * v[1:]
            _o[1:] -= _ga * v[:-1]
            _o[:, :-1] -= _gb * v[:, 1:]
            _o[:, 1:] -= _gb * v[:, :-1]
            return np.where(free, _o, 0)
        _came = np.where(_free, _come, 0)       # where it cannot be there is none of it
        _rhs = -(act(_all, _came, _free) - np.where(_free & _line(_free), act(_bare, np.where(_line(_free), _come, 0), _line(_free)), 0))
        _s = np.zeros(_free.size, complex)
        _s[_free.ravel()] = self._matrix(_free, _all[0], _all[1], _all[2] - _area).solve(_rhs[_free])
        _s = _s.reshape(_free.shape)
        _core = (slice(LAYER, -LAYER),) * 2
        _total, _m0 = (_came + _s), self.mass[0, 0]

        def out(v):
            """What leaves through a frame just within the box, against what comes through a length of 1."""
            _i0, _i1, _j0, _j1 = LAYER + 1, _free.shape[0] - LAYER - 2, LAYER + 1, _free.shape[1] - LAYER - 2
            _ja = lambda _i: (np.conj(v[_i]) * _all[0][_i] * (v[_i + 1] - v[_i])).imag[_j0:_j1 + 1].sum()       # noqa: E731
            _jb = lambda _j: (np.conj(v[:, _j]) * _all[1][:, _j] * (v[:, _j + 1] - v[:, _j])).imag[_i0:_i1 + 1].sum()       # noqa: E731
            return float((_ja(_i1) - _ja(_i0 - 1) + _jb(_j1) - _jb(_j0 - 1)) / (_k / _m0))
        # what it cannot enter hides the wave that comes: there the scattered one is less that wave
        _only = np.where(_free, _s, 0)
        _width = out(_only)
        _made = Passed(energy, self._back(_total[_core]), width=_width, lost=-out(_total), note=self.note)
        _same = (np.ptp(self.u[:, 0]) < 1e-9 * (1 + abs(self.u).max()) and np.ptp(self.mass[:, 0]) < 1e-12 and self.free[:, 0].all())
        if _same:
            _made.angles = self._where_to(_only[_core], _k, _da, _db)
        else:
            _made.passed, _made.reflected = _pass, _back        # of the layers by themselves
            if _pass < 1e-3:
                _i = LAYER + int(np.argmin(np.abs(_psi)[1:-1])) + 1
                _made.slit = float((np.conj(_total[_i]) * _all[0][_i] * (_total[_i + 1] - _total[_i])).imag[LAYER:-LAYER].sum() / (_k / _m0))
        return _made

    def _where_to(self, s, k, da, db):
        """(degrees, width for a radian) of what is far away, from the wave on a frame."""
        _a, _b = (self.along[1:] + self.along[:-1]) / 2, (self.beside_faces[1:] + self.beside_faces[:-1]) / 2
        _t = np.radians(np.linspace(-180, 180, 720, endpoint=False))
        _ca, _cb, _sum = np.cos(_t), np.sin(_t), np.zeros(_t.size, complex)
        _i0, _i1, _j0, _j1 = 1, len(_a) - 2, 1, len(_b) - 2
        for _i, _way in ((_i1, 1), (_i0 - 1, -1)):
            _v, _d, _at, _j = (s[_i] + s[_i + 1]) / 2, (s[_i + 1] - s[_i]) / (_a[_i + 1] - _a[_i]), (_a[_i] + _a[_i + 1]) / 2, slice(_j0, _j1 + 1)
            _p = np.exp(-1j * k * (_ca[:, None] * _at + _cb[:, None] * _b[None, _j]))
            _sum += _way * (_p * (_d[_j] + 1j * k * _ca[:, None] * _v[_j]) * db[_j]).sum(1)
        for _j, _way in ((_j1, 1), (_j0 - 1, -1)):
            _v, _d, _at, _i = (s[:, _j] + s[:, _j + 1]) / 2, (s[:, _j + 1] - s[:, _j]) / (_b[_j + 1] - _b[_j]), (_b[_j] + _b[_j + 1]) / 2, slice(_i0, _i1 + 1)
            _p = np.exp(-1j * k * (_ca[:, None] * _a[None, _i] + _cb[:, None] * _at))
            _sum += _way * (_p * (_d[_i] + 1j * k * _cb[:, None] * _v[_i]) * da[_i]).sum(1)
        _from = np.degrees(_t) - math.degrees(self.angle)
        _from = (_from + 180) % 360 - 180
        _order = np.argsort(_from, kind="stable")
        return _from[_order], (np.abs(_sum) ** 2 / (8 * math.pi * k))[_order]

    # ──

    def solve(self, energy, channel=1):
        """The Passed of an energy of motion, eV. Where no channel is open yet, all of it is thrown back and there is no wave."""
        if self.beside == "open":
            return self._scattered(energy)
        _made = self._guided(energy, channel)
        _made.first = self.first
        return _made
