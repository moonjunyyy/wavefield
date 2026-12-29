"""What the shape of an interface does in a field that is put on from above, in space that is open above and beside.

Round pillars stand on a ground that is held at 0 V. The unknown is the charge on their surface itself: its pull on itself, on the
other pillars and on their images in the ground is summed, and it settles so that the field along the normal jumps as the two
materials ask (a conductor lets none in). Nothing ends at a box, and the rim of a hollow tip is as sharp as it is said to be.

    c / 2 s - K s = E_n        c = (e + 1) / (e - 1), 1 for a conductor

K holds the shape alone and no size: where c / 2 meets an eigenvalue of K (e below 0, as of a metal in light) the interface
resonates by its shape. This is the field of standing charge: right while all is small against the length of the light.

Lengths are of any unit; the field that is put on is 1, downward, and potentials are of field times length.
"""
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy.linalg import lu_factor, lu_solve, qr, solve_triangular
from scipy.sparse.linalg import LinearOperator, gmres

from .native import native

ORDER = 12                                      # nodes of a panel
CLOSE = 1e-7                                    # how much of what a pillar sends to its neighbours may be left out
DIRECT = 3000                                   # unknowns up to which the pillars are solved together at once


# ── the line that goes round ──

@dataclass(frozen=True)
class Piece:
    """An arc about (r, z) from one angle to another, or, without a radius, a line between two points."""
    begin: tuple
    end: tuple
    radius: float = 0.0
    centre: tuple = (0.0, 0.0)

    @property
    def length(self):
        if not self.radius:
            return float(np.hypot(*np.subtract(self.end, self.begin)))
        return abs(self.end[0] - self.begin[0]) * self.radius

    def at(self, t):
        """(r, z, normal r, normal z) at shares t of it; the normal is to the right of the way: out of the pillar."""
        if not self.radius:
            _d = np.subtract(self.end, self.begin)
            _p, _u = np.multiply.outer(t, _d) + self.begin, _d / np.hypot(*_d)
            return _p[..., 0], _p[..., 1], np.full(np.shape(t), _u[1]), np.full(np.shape(t), -_u[0])
        _way = 1 if self.end[0] > self.begin[0] else -1
        _a = self.begin[0] + np.asarray(t) * (self.end[0] - self.begin[0])
        _c, _s = np.cos(_a), np.sin(_a)
        return self.centre[0] + self.radius * _c, self.centre[1] + self.radius * _s, _way * _c, _way * _s


def line(a, b):
    return Piece(tuple(a), tuple(b))


def arc(centre, radius, begin, end):
    return Piece((begin,), (end,), radius, tuple(centre))


def tip(radius, height, hollow=0.0, rim=0.05):
    """The line of a pillar, from the ground up its side, over a rim of that radius of curvature, down into a hollow of that depth, to the
    axis. A hollow no deeper than wide is part of a ball; a deeper one is a tube with a round bottom."""
    if not 0 < rim < radius / 2:
        raise ValueError("the rim's radius of curvature is above 0 and below half the pillar's radius")
    if not 0 <= hollow < height:
        raise ValueError("the hollow is less deep than the pillar is high")
    _in, _at = radius - rim, height - rim       # the middle of the rim's circle
    _side = line((radius, 0.0), (radius, _at))
    if hollow <= 1e-9 * radius:
        return [_side, arc((_in, _at), rim, 0.0, np.pi / 2), line((_in, height), (0.0, height))]
    if hollow <= _in:
        _both = (_in**2 + hollow**2) / (2 * hollow)             # the two circles touch: ball's radius + rim
        _ball, _middle = _both - rim, height - hollow + _both - rim
        _turn = np.arctan2(_middle - _at, -_in)                 # from the rim's middle to the ball's
        return [_side, arc((_in, _at), rim, 0.0, _turn), arc((0.0, _middle), _ball, _turn - np.pi, -np.pi / 2)]
    _wide = radius - 2 * rim
    _floor = height - hollow + _wide
    return [_side, arc((_in, _at), rim, 0.0, np.pi), line((_wide, _at), (_wide, _floor)), arc((0.0, _floor), _wide, 0.0, -np.pi / 2)]


class Pillar:
    """The nodes on the surface of a line that goes round, and what they do to each other. longest: of a panel. sharp: lengths about which
    the panels are small, as (how far along the line, how small)."""

    def __init__(self, pieces, longest, sharp=(), threads=1):
        self.pieces, self.threads = pieces, threads
        _x, _w = np.polynomial.legendre.leggauss(ORDER)
        _x, _w = (_x + 1) / 2, _w / 2
        _begin, _rows = 0.0, []
        for _p in pieces:
            _t = 0.0
            while _t < 1 - 1e-12:
                _s = _begin + _t * _p.length
                _most = min([longest, *(0.7 * (abs(_s - _where) + _small) for _where, _small in sharp)])
                _next = _s + _most                              # toward a sharp place they shrink before they are there
                _most = min([_most, *(max(0.45 * (_where - _s) + 0.5 * _small, _small * 0.7) for _where, _small in sharp if _where > _s)])
                if _p.radius:
                    _most = min(_most, 0.7 * _p.radius)
                _step = _most / _p.length
                _rest = (1 - _t) / _step
                _step = (1 - _t) / np.ceil(_rest) if _rest < 3 else _step
                _to = min(1.0, _t + _step)
                _r, _z, _nr, _nz = _p.at(_t + (_to - _t) * _x)
                _rows.append(np.stack([_r, _z, _nr, _nz, _w * (_to - _t) * _p.length, _begin + (_t + (_to - _t) * _x) * _p.length]))
                _t = _to
            _begin += _p.length
        self.r, self.z, self.nr, self.nz, self.weight, self.along = (np.ascontiguousarray(_a) for _a in np.concatenate(_rows, 1))
        self.length = _begin

    def __len__(self):
        return len(self.r)

    @property
    def surface(self):
        return ORDER, self.r, self.z, self.weight

    @lru_cache(maxsize=2)
    def own(self, turns):
        """K [turns + 1][nodes][nodes]."""
        _out = np.empty((turns + 1, len(self), len(self)))
        native.normal_field(self.surface, turns, np.ascontiguousarray([self.r, self.z, self.nr, self.nz]), _out, self.threads)
        return _out

    def outline(self, fine=40):
        """[n][2] r, z of its line, from the ground to the axis."""
        return np.concatenate([np.stack(_p.at(np.linspace(0, 1, fine if _p.radius else 2))[:2], -1) for _p in self.pieces])

    def inside(self, r, z):
        """Is it in the pillar?"""
        _p = np.concatenate([[[0.0, 0.0]], self.outline(200)])
        r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
        _in, _some = np.zeros(r.shape, bool), (r <= self.r.max()) & (z <= self.z.max() * (1 + 1e-9)) & (z >= 0)
        _r, _z, _odd = r[_some], z[_some], np.zeros(int(_some.sum()), bool)
        for (_ar, _az), (_br, _bz) in zip(_p, np.roll(_p, -1, 0)):
            if _az != _bz:
                _odd ^= ((_az > _z) != (_bz > _z)) & (_r < _ar + (_z - _az) / (_bz - _az) * (_br - _ar))
        _in[_some] = _odd
        return _in


# ── what is far apart needs few nodes ──

def _few(matrix, close):
    """(columns, how all are made of them): matrix ~ matrix[:, columns] @ made."""
    _, _r, _order = qr(matrix, mode="economic", pivoting=True)
    _d = np.abs(np.diag(_r))
    _k = max(1, int((_d > close * _d[0]).sum()))
    _made = np.empty((_k, matrix.shape[1]))
    _made[:, _order] = np.hstack([np.eye(_k), solve_triangular(_r[:_k, :_k], _r[:_k, _k:])])
    return _order[:_k], _made


class Sender:
    """A pillar as others see it that are at least `apart` from its axis: few nodes that send as all of them do, and few that hear for all."""

    def __init__(self, pillar, turns, apart, tallest):
        _z = tallest * 0.65 * (1 - np.cos(np.pi * (np.arange(60) + 0.5) / 60))
        _at = np.stack([np.full(60, apart), np.zeros(60), _z], -1)
        _rows = []
        for _n in ((1.0, 0, 0), (0, 0, 1.0)):
            _out = np.empty((60, len(pillar), 2 * turns + 1), complex)
            native.normal_far(pillar.surface, turns, _at, np.tile(np.array(_n), (60, 1)), _out, pillar.threads)
            _rows += [_out[:, :, turns + _m].real / max(np.abs(_out[:, :, turns + _m].real).max(), 1e-300) for _m in range(turns + 1)]
        self.sends, self.gathered = _few(np.concatenate(_rows), CLOSE)
        _out = np.empty((len(pillar), 60, 2 * turns + 1), complex)
        _zero = np.zeros(len(pillar))
        native.normal_far((1, np.full(60, apart), _z, np.ones(60)), turns, np.stack([pillar.r, _zero, pillar.z], -1), np.stack([pillar.nr, _zero, pillar.nz], -1), _out, pillar.threads)
        _rows = [_out[:, :, turns + _m].real.T / max(np.abs(_out[:, :, turns + _m]).max(), 1e-300) for _m in range(turns + 1)]
        self.hears, _spread = _few(np.concatenate(_rows), CLOSE)
        self.spread = _spread.T


class Interfaces:
    """Pillars where they stand. places: complex x + i y; kinds: the Pillars; which: the kind of each place."""

    def __init__(self, places, which, kinds, threads=1, turns=None):
        self.places, self.which, self.kinds, self.threads = np.asarray(places, complex), np.asarray(which, int), list(kinds), threads
        _wide = np.array([_k.r.max() for _k in self.kinds])[self.which]
        self.tallest = max(float(_k.z.max()) for _k in self.kinds)
        if len(self.places) > 1:
            _far = np.abs(self.places[:, None] - self.places[None, :])
            np.fill_diagonal(_far, np.inf)
            _gap = (_far - _wide[:, None] - _wide[None, :]).min()
            if _gap <= 0:
                raise ValueError("two pillars run into each other: make them thinner, or put them farther apart")
            self.apart = float((_far - _wide[None, :]).min())
            _share = (_wide.max() / self.apart)
            self.turns = turns if turns is not None else int(np.clip(np.ceil(np.log(1e-5) / np.log(_share)), 1, 12))
        else:
            self.apart, self.turns = np.inf, turns or 0

    @cached_property
    def senders(self):
        return [Sender(_k, self.turns, self.apart, self.tallest) for _k in self.kinds]

    @cached_property
    def between(self):
        """{(kind that hears, kind that sends, where it is from it): [hears x turns][sends x turns]}, and which of them each pair is."""
        _m, _wide = self.turns, 2 * self.turns + 1
        _round = 4 * _m + 4
        _a = 2 * np.pi * np.arange(_round) / _round
        _known, _pairs = {}, []
        for _i, (_p, _k) in enumerate(zip(self.places, self.which)):
            for _j, (_q, _l) in enumerate(zip(self.places, self.which)):
                if _i == _j:
                    continue
                _d = _p - _q
                _key = _k, _l, round(_d.real / self.apart, 9), round(_d.imag / self.apart, 9)
                if _key not in _known:
                    _to, _from, _h, _s = self.kinds[_k], self.kinds[_l], self.senders[_k].hears, self.senders[_l].sends
                    _r, _nr = _to.r[_h][:, None], _to.nr[_h][:, None]
                    _at = np.stack([_d.real + _r * np.cos(_a), _d.imag + _r * np.sin(_a), np.repeat(_to.z[_h][:, None], _round, 1)], -1).reshape(-1, 3)
                    _n = np.stack([_nr * np.cos(_a), _nr * np.sin(_a), np.repeat(_to.nz[_h][:, None], _round, 1)], -1).reshape(-1, 3)
                    _out = np.empty((len(_at), len(_s), _wide), complex)
                    native.normal_far((1, _from.r[_s], _from.z[_s], _from.weight[_s]), _m, _at, _n, _out, self.threads)
                    _back = np.exp(-1j * np.outer(np.arange(-_m, _m + 1), _a)) / _round
                    _known[_key] = np.einsum("ma,hasn->hmsn", _back, _out.reshape(len(_h), _round, len(_s), _wide), optimize=True).reshape(len(_h) * _wide, -1)
                _pairs.append((_i, _j, _key))
        return _known, _pairs

    def solve(self, permittivity=None):
        """The charge on them; permittivity: of the pillars against that around them, complex where it loses, None: conductors; or a list, one of each kind."""
        _all = list(permittivity) if isinstance(permittivity, (list, tuple)) else [permittivity] * len(self.kinds)
        _m, _alone, _solved = self.turns, [], []
        for _k, _e in zip(self.kinds, _all):
            _c = 1.0 if _e is None else (_e + 1) / (_e - 1)
            _own = _k.own(_m)
            _solved.append([lu_factor(_c / 2 * np.eye(len(_k)) - _own[_n]) for _n in range(_m + 1)])
            _alone.append(lu_solve(_solved[-1][0], -_k.nz.astype(complex)))
        _charge = [np.zeros((len(self.kinds[_w]), 2 * _m + 1), complex) for _w in self.which]
        for _s, _w in zip(_charge, self.which):
            _s[:, _m] = _alone[_w]
        if len(self.places) > 1:
            self._meet(_charge, _alone, _solved)
        return Charged(self, _all, _charge, _alone)

    def _meet(self, charge, alone, solved):
        _m, _wide = self.turns, 2 * self.turns + 1
        _known, _pairs = self.between
        _answers, _spreads, _first = [], [], []
        for _k, _s in enumerate(self.senders):
            _spread = [lu_solve(solved[_k][_n], _s.spread.astype(complex)) for _n in range(_m + 1)]     # the charge that what is heard brings
            _spreads.append(_spread)
            _t = np.zeros((len(_s.sends), _wide, len(_s.hears), _wide), complex)
            for _n in range(-_m, _m + 1):
                _t[:, _m + _n, :, _m + _n] = _s.gathered @ _spread[abs(_n)]
            _answers.append(_t.reshape(len(_s.sends) * _wide, -1))
            _q = np.zeros((len(_s.sends), _wide), complex)
            _q[:, _m] = _s.gathered @ alone[_k]
            _first.append(_q.ravel())
        _size = [len(_first[_w]) for _w in self.which]
        _at = np.append(0, np.cumsum(_size))
        _right = np.concatenate([_first[_w] for _w in self.which])

        def heard(q):
            _all = [np.zeros(len(self.senders[_w].hears) * _wide, complex) for _w in self.which]
            for _i, _j, _key in _pairs:
                _all[_i] += _known[_key] @ q[_at[_j]:_at[_j + 1]]
            return _all

        if _at[-1] <= DIRECT:
            _a = np.eye(_at[-1], dtype=complex)
            for _i, _j, _key in _pairs:
                _a[_at[_i]:_at[_i + 1], _at[_j]:_at[_j + 1]] = -_answers[self.which[_i]] @ _known[_key]
            _q = np.linalg.solve(_a, _right)
        else:
            _step = lambda _v: _v - np.concatenate([_answers[_w] @ _h for _w, _h in zip(self.which, heard(_v))])     # noqa: E731
            _q, _bad = gmres(LinearOperator((_at[-1],) * 2, _step, dtype=complex), _right, rtol=1e-8, restart=80, maxiter=20)
            if _bad:
                raise RuntimeError("the pillars did not settle with each other: more loss, or fewer of them")
        for _i, (_w, _h) in enumerate(zip(self.which, heard(_q))):
            _h = _h.reshape(-1, _wide)
            for _n in range(-_m, _m + 1):
                charge[_i][:, _m + _n] += _spreads[_w][abs(_n)] @ _h[:, _m + _n]


class Charged:
    """Pillars, the permittivity of each kind, and the charge on them (of eps0 times the field that is put on). charge: [nodes][2 turns + 1] of each; alone: [nodes] of each kind."""

    def __init__(self, stand, permittivity, charge, alone):
        self.stand, self.permittivity, self.charge, self.alone = stand, permittivity, charge, alone

    def field(self, places, mutual=True):
        """[n][4]: potential and field (x, y, z) at places [n][3]. mutual False: were each charged as if it stood alone."""
        _s, places = self.stand, np.asarray(places, float)
        _out = np.zeros((len(places), 4), complex)
        for _at, _w, _charge in zip(_s.places, _s.which, self.charge):
            if not mutual:
                _charge = self.alone[_w][:, None]
            _own = np.ascontiguousarray(places - [_at.real, _at.imag, 0.0])
            native.field(_s.kinds[_w].surface, _s.turns if mutual else 0, np.ascontiguousarray(_charge), _own, _out, _s.threads)
        _out[:, 0] += places[:, 2]
        _out[:, 3] -= 1
        return _out

    def outside(self, pillar, angle=0.0, mutual=True):
        """The field along the normal just outside the interface, at the nodes of one pillar, on the side of that angle."""
        _m = self.stand.turns
        _s = self.charge[pillar] @ np.exp(1j * np.arange(-_m, _m + 1) * angle) if mutual else self.alone[self.stand.which[pillar]]
        _e = self.permittivity[self.stand.which[pillar]]
        return _s if _e is None else _s * _e / (_e - 1)

    def strongest(self):
        """Of the field along the normal, over all that the pillars show: a number for each pillar."""
        return np.array([max(np.abs(self.outside(_i, _a)).max() for _a in np.linspace(0, 2 * np.pi, 8 if self.stand.turns else 1, endpoint=False)) for _i in range(len(self.charge))])

    def astray(self):
        """Of conductors: how far their potential is from 0, against what the field makes of their height; None: there is none."""
        _most = None
        for _i, (_at, _w) in enumerate(zip(self.stand.places, self.stand.which)):
            if self.permittivity[_w] is not None:
                continue
            _k = self.stand.kinds[_w]
            _n = np.arange(ORDER // 2, len(_k), ORDER)
            _p = np.stack([_at.real + _k.r[_n] * np.cos(1.0), _at.imag + _k.r[_n] * np.sin(1.0), _k.z[_n]], -1)
            _most = max(_most or 0.0, float(np.abs(self.field(_p)[:, 0]).max() / _k.z.max()))
        return _most
