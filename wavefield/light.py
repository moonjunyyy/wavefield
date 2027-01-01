"""Light on a structure at one wavelength: Maxwell's equations with the permittivity that each material has there, losses and all.

In the plane (what goes on along z without end) by finite volumes, one sparse system: polarization "s" has E along z, "p" has H along z. In
three dimensions step by step in time (csrc/light.cpp), coming straight down, E along x ("p") or z ("s"). What reaches a side of the box
from end to end goes on beyond it, so a layer is a layer without end; an open side swallows what comes, one that repeats is a lattice.

Lengths are in one unit, of the caller's. Fields are against E of the wave that comes in, areas (in the plane: widths) are those that take as
much power out of it.
"""
import functools
import math
import os
from dataclasses import dataclass

import numpy as np
from m00nny_utils.util import devices
from m00nny_utils.util.words import say
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from .boxes import spaced

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "optical.txt")
LAYER = 16                                      # cells of what swallows the light, in the plane
FINE = 48                                       # cells for a wavelength in the material, in the plane
MOST = 30_000_000                               # cells in three dimensions


@functools.cache
def tables():
    """{name: (source, wavelengths in um, n + i k)}"""
    _all, _name = {}, None
    with open(TABLE, encoding="utf-8") as f:
        for _line in f:
            if _line.startswith("["):
                _name, _source = _line[1:].strip().split("] ", 1)
                _all[_name] = _source, []
            elif not _line.startswith("#"):
                _all[_name][1].append(tuple(map(float, _line.split())))
    return {_n: (_s, *(np.array(_v) for _v in ([_r[0] for _r in _rows], [_r[1] + 1j * _r[2] for _r in _rows]))) for _n, (_s, _rows) in _all.items()}


def index(name, wavelength):
    """n + i k of a table at a wavelength in um."""
    _source, _l, _n = tables()[name]
    if not _l[0] * 0.999 <= wavelength <= _l[-1] * 1.001:
        raise ValueError(say(f"{name}: its optical constants are known from {_l[0]:.3g} to {_l[-1]:.3g} µm, not at {wavelength:.3g}. Give them: material(.., n=.., k=..)",
                             f"{name}: 광학 상수가 {_l[0]:.3g} ~ {_l[-1]:.3g} µm 에만 있고 {wavelength:.3g} µm 에는 없습니다. material(.., n=.., k=..) 로 주십시오"))
    return complex(np.interp(math.log(wavelength), np.log(_l), _n.real), np.interp(math.log(wavelength), np.log(_l), _n.imag))


@dataclass
class Lit:
    """What came of it. at(kind, x, y, z): "power" (|E|^2) or "field" (E or H across the plane, in three dimensions E along that of the wave)."""
    at: object
    absorbed: float                             # an area (a width), or of a lattice the share
    scattered: float = None                     # of open sides
    reflected: float = None                     # of a lattice
    passed: float = None
    most: float = 0.0
    where: tuple = ()
    cells: int = 0
    left: float = 0.0                           # of the light that still rings when the reckoning ends
    note: str = ""


def _held(middles, size, faces):
    """Where a cell is asked what it is: beyond the box, what is a cell inside of its edge goes on."""
    if isinstance(faces, int):
        return middles
    _in = np.diff(faces)[(middles > size[0]) & (middles < size[1])]
    return np.clip(middles, size[0] + 1.01 * _in[0], size[1] - 1.01 * _in[-1])


# ── a stack of layers alone ──

def stack(edges, permittivities, k, across, polarization):
    """What a wave of 1 from above is in layers. edges: from the top down, one fewer than permittivities. Gives u(y)."""
    _kz = [np.sqrt(_e * k * k - across**2 + 0j) for _e in permittivities]
    _q = [_z if polarization == "s" else _z / _e for _z, _e in zip(_kz, permittivities)]
    _back = [0j] * len(_kz)                     # what goes up against what goes down, at the top of each layer
    for _j in range(len(_kz) - 2, -1, -1):
        _r = (_q[_j] - _q[_j + 1]) / (_q[_j] + _q[_j + 1])
        _under = _back[_j + 1]
        _at = (_r + _under) / (1 + _r * _under)
        _back[_j] = _at * np.exp(2j * _kz[_j] * (edges[_j - 1] - edges[_j])) if _j else _at      # of the uppermost: at its lower end
    _down = [1.0 + 0j]
    for _j in range(1, len(_kz)):
        _before = _down[-1] * (1 + _back[0]) if _j == 1 else _down[-1] * np.exp(1j * _kz[_j - 1] * (edges[_j - 2] - edges[_j - 1])) * (1 + _back[_j - 1] * np.exp(-2j * _kz[_j - 1] * (edges[_j - 2] - edges[_j - 1])))
        _down.append(_before / (1 + _back[_j]))

    def of(y):
        y = np.asarray(y, float)
        _out = np.zeros(y.shape, complex)
        for _j, (_z, _d, _u) in enumerate(zip(_kz, _down, _back)):
            _high = math.inf if _j == 0 else edges[_j - 1]
            _low = -math.inf if _j == len(_kz) - 1 else edges[_j]
            _in = (y <= _high) & (y > _low)
            _t = (edges[0] if edges else 0.0) if _j == 0 else _high
            _s = _t - y[_in]                    # how far under the top; of the uppermost, under its lower end (less than 0)
            _out[_in] = _d * (np.exp(1j * _z * _s) + _u * np.exp(-1j * _z * _s))
        return _out
    return of, _back[0]


# ── in the plane ──

class Plane:
    """sizes: {"x": (a, b), "y": (a, b)}; parts: [(Region, permittivity)], the later over the earlier; ground: where nothing stands."""

    def __init__(self, sizes, parts, ground, wavelength, angle=0.0, polarization="p", repeats=False, most=None, finer=()):
        self.sizes, self.parts, self.ground, self.repeats, self.polarization = sizes, parts, complex(ground), repeats, polarization
        self.wavelength, self.k = wavelength, 2 * math.pi / wavelength
        (_x0, _x1), (_y0, _y1) = sizes["x"], sizes["y"]
        _marks = {"x": [(_a, _b, _s) for _n, _a, _b, _s in finer if _n == "x"], "y": [(_a, _b, _s) for _n, _a, _b, _s in finer if _n == "y"]}
        for _r, _e in parts:
            _b = _r.bounds()
            _n = np.sqrt(complex(_e))
            _skin = wavelength / (2 * math.pi * max(_n.imag, 1e-9))
            _thin = min(_b[1] - _b[0], _b[3] - _b[2])
            _edge = min(_thin / 24, wavelength / FINE / abs(_n), max(_skin / 1.5, _thin / 400))
            if _r.round and _r.circle is None:
                _edge = min(_edge, _r.round / 3)
            _turned = _r.circle is not None or any(len(_l) != 4 for _l in _r.outlines) or _r.tilted
            for _a, (_p, _q) in (("x", _b[:2]), ("y", _b[2:4])):
                _marks[_a] += [(_p, _p, _edge), (_q, _q, _edge), (_p, _q, min(wavelength / FINE / max(_n.real, 1e-9), wavelength / FINE))]
                if _turned:
                    _marks[_a].append((_p, _q, max(min(_edge, _thin / 90) if complex(_e).real < 0 else _edge, _thin / 180)))
        _step = min(most or math.inf, wavelength / FINE / max(1.0, math.sqrt(abs(self.ground.real))))
        _scale = 1.0
        while True:
            _fx, _fy = spaced(_x0, _x1, _step, _marks["x"], _scale), spaced(_y0, _y1, _step, _marks["y"], _scale)
            if len(_fx) * len(_fy) < 420_000:
                break
            _scale *= 1.15
        self.coarser = _scale
        _grow = np.full(LAYER, 0.9 * wavelength / LAYER / max(1.0, math.sqrt(abs(self.ground.real))))
        self.inner = (0 if repeats else LAYER, LAYER)
        _far = lambda _f: np.concatenate([_f[0] - np.cumsum(_grow)[::-1], _f, _f[-1] + np.cumsum(_grow)])      # noqa: E731
        self.faces = [_fx if repeats else _far(_fx), _far(_fy)]
        self.x, self.y = ((_f[1:] + _f[:-1]) / 2 for _f in self.faces)
        self.across = self.k * np.sqrt(self.ground).real * math.sin(math.radians(angle))

    def _widths(self, axis):
        """Of the cells; in the layers that swallow they are complex, and a wave dies in them."""
        _f = self.faces[axis]
        _w = np.diff(_f).astype(complex)
        if axis == 0 and self.repeats:
            return _w
        _t = (np.arange(LAYER) + 0.5) / LAYER
        _deep = 1j * 3 * _t**2 * 9.0 / (self.k * (_f[-1] - _f[-1 - LAYER]))        # e^-9 on the way in
        _w[-LAYER:] *= 1 + _deep
        _w[:LAYER] *= 1 + _deep[::-1]
        return _w

    def solve(self):
        _p, _s = self.polarization == "p", self.polarization == "s"
        _x, _y = _held(self.x, self.sizes["x"], 0 if self.repeats else self.faces[0])[None, :], _held(self.y, self.sizes["y"], self.faces[1])[:, None]
        _shape = len(self.y), len(self.x)
        _rw, _rh = np.diff(self.faces[0]), np.diff(self.faces[1])
        _w, _h = self._widths(0), self._widths(1)
        _e = np.full(_shape, self.ground)                       # what each cell is
        _mean = _e.copy()                                       # and on the whole, where an edge runs through
        _sx, _sy = np.full(_shape, 0.5), np.full(_shape, 0.5)   # what part of the way from the one before is before the edge
        _sx[:], _sy[:] = (_rw / (_rw + np.roll(_rw, 1)))[None, :] , (_rh / (_rh + np.roll(_rh, 1)))[:, None]
        _sx, _sy = 1 - _sx, 1 - _sy
        for _r, _of in self.parts:
            _d = np.broadcast_to(_r.depth(_x, _y), _shape)
            _in = _d > 0
            for _share, _axis in ((_sx, 1), (_sy, 0)):
                _back = np.roll(_d, 1, _axis)
                _cut = _in != np.roll(_in, 1, _axis)
                if _p:                          # between a metal and what is none the mean could come to 0, a resonance that is not there: half way
                    _cut &= np.where(_in, np.roll(_e, 1, _axis), _e).real * complex(_of).real > 0
                _share[_cut] = np.clip(np.abs(_back[_cut]) / np.maximum(np.abs(_back[_cut]) + np.abs(_d[_cut]), 1e-300), 0.02, 0.98)
            _ry, _rx = np.gradient(_d, self.y, self.x)
            _f = np.clip(0.5 + _d / np.maximum(np.abs(_rx) * _rw[None, :] + np.abs(_ry) * _rh[:, None], 1e-9 * _rw.min()), 0, 1)
            _mean = _mean * (1 - _f) + _of * _f
            _e[_in] = _of
        self.e, self.mean = _e, _mean
        _ground_e, _ground_mean = (np.repeat(_v[:, :1], _shape[1], 1) for _v in (_e, _mean))
        if not np.allclose(_e[:, 0], _e[:, -1]) and not self.repeats:
            raise ValueError(say("what reaches the left side reaches the right one too: a layer goes from end to end", "왼쪽 변에 닿은 것은 오른쪽 변에도 닿아야 합니다. 층은 끝에서 끝까지입니다"))
        _plain = self.repeats                   # a lattice: against the open space above alone, unless layers go through
        _ground_shares = _sx * 0 + (1 - (_rw / (_rw + np.roll(_rw, 1))))[None, :], np.repeat(_sy[:, :1], _shape[1], 1)

        def through(e, sx, sy):
            _a, _b = (np.roll(e, 1, 1), e), (np.roll(e, 1, 0), e)
            _gx, _gy = (_w + np.roll(_w, 1)) / 2, (_h + np.roll(_h, 1)) / 2
            _one = (lambda _v: _v) if _p else (lambda _v: np.ones(_shape))
            _cx = _h[:, None] / (_gx[None, :] * (sx * _one(_a[0]) + (1 - sx) * _one(_a[1])))
            _cy = _w[None, :] / (_gy[:, None] * (sy * _one(_b[0]) + (1 - sy) * _one(_b[1])))
            _cy[0] = 0
            if not self.repeats:
                _cx[:, 0] = 0
            return _cx, _cy

        _all, _alone = through(_e, _sx, _sy), through(_ground_e, *_ground_shares)
        _area = _h[:, None] * _w[None, :]
        _own = self.k**2 * _area * (np.ones(_shape) if _p else _mean)
        _own0 = self.k**2 * _area * (np.ones(_shape) if _p else _ground_mean)
        # the stack alone
        _ys = np.unique(np.concatenate([[self.sizes["y"][0], self.sizes["y"][1]], *(_r.bounds()[2:4] for _r, _ in self.parts)]))
        _left = self.sizes["x"][0]
        _low, _high = self.sizes["y"][0] + 1e-9 * self.wavelength, self.sizes["y"][1] - 1e-9 * self.wavelength

        def of(y):
            _v = self.ground
            for _r, _given in self.parts:
                if _r.depth(np.array([_left + 1e-9 * self.wavelength]), np.array([float(np.clip(y, _low, _high))]))[0] > 0:
                    _v = complex(_given)
            return _v
        _probe = np.concatenate([[_ys[0] - 1], (_ys[1:] + _ys[:-1]) / 2, [_ys[-1] + 1]])
        _v = [of(_t) for _t in _probe]
        _edges = [_ys[_i] for _i in range(len(_ys)) if _v[_i] != _v[_i + 1]][::-1]
        _layers = [_v[-1]] + [_v[_i] for _i in range(len(_ys) - 1, -1, -1) if _v[_i] != _v[_i + 1]]
        self.top, self.under = _layers[0], _layers[-1]
        self._layers, self._layers_mean = _alone, _ground_mean
        _u, self.mirror = stack(_edges, _layers, self.k, self.across, self.polarization)
        _phase = np.exp(1j * self.across * (self.x - self.x[len(self.x) // 2]))
        _come = _u(self.y)[:, None] * _phase[None, :]
        self.come = _come
        _turn = np.exp(1j * self.across * (self.faces[0][-1] - self.faces[0][0])) if self.repeats else 0.0

        def act(couple, own, u):
            _cx, _cy = couple
            _left_u, _low_u = np.roll(u, 1, 1), np.roll(u, 1, 0)
            _left_u = np.concatenate([_left_u[:, :1] / (_turn or 1), _left_u[:, 1:]], 1)
            _fx, _fy = _cx * (_left_u - u), _cy * (_low_u - u)
            _nx = np.roll(_fx, -1, 1)
            _nx = np.concatenate([_nx[:, :-1], _nx[:, -1:] * (_turn or 1)], 1)
            return _fx - _nx + _fy - np.roll(_fy, -1, 0) + own * u
        _b = -(act(_all, _own, _come) - act(_alone, _own0, _come))
        _n = np.arange(_e.size).reshape(_shape)
        _rows, _columns, _values, _diagonal = [], [], [], _own.copy()
        for _c, _axis, _t in ((_all[0], 1, _turn), (_all[1], 0, 0.0)):
            _i, _j = np.roll(_n, 1, _axis), _n
            _there = _c != 0
            _there_b = np.ones(_shape, complex)
            if _t:
                _there_b[:, 0] = _t
            _diagonal -= _c + np.roll(_c, -1, _axis)
            _rows += [_j[_there], _i[_there]]
            _columns += [_i[_there], _j[_there]]
            _values += [(_c / _there_b)[_there], (_c * _there_b)[_there]]
        _m = coo_matrix((np.concatenate([_diagonal.ravel(), *_values]), (np.concatenate([_n.ravel(), *_rows]), np.concatenate([_n.ravel(), *_columns]))), shape=(_e.size,) * 2).tocsc()
        self.added = splu(_m, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}, diag_pivot_thresh=0.0).solve(_b.ravel()).reshape(_shape)
        self.u, self._through, self._turn = _come + self.added, _all, _turn
        return self._told()

    def _flow(self, u, axis, line):
        """The power that goes through a face of all cells of a line, towards larger numbers."""
        _c = self._through[axis]
        if axis == 0:
            _a, _b = u[:, line - 1], u[:, line]
            return (np.conj(_b) * _c[:, line] * (_b - _a)).imag / self.k
        _a, _b = u[line - 1], u[line]
        return (np.conj(_b) * _c[line] * (_b - _a)).imag / self.k

    def _told(self):
        _p, _n = self.polarization == "p", np.sqrt(self.top)
        _i, _j = self.inner
        _nx, _ny = len(self.x), len(self.y)
        _w, _h = np.diff(self.faces[0]), np.diff(self.faces[1])
        if _p:                                  # E = i / (k e) curl H, against that of the wave
            _cx, _cy = self._through
            _left = np.roll(self.u, 1, 1)
            if self.repeats:
                _left[:, 0] /= self._turn
            _fx, _fy = _cx * (self.u - _left) / _h[:, None], _cy * (self.u - np.roll(self.u, 1, 0)) / _w[None, :]
            _nxt = np.roll(_fx, -1, 1)
            if self.repeats:
                _nxt[:, -1] *= self._turn
            _dx, _dy = (_fx + _nxt) / 2, (_fy + np.roll(_fy, -1, 0)) / 2           # 1/e dH/dx in the middle; across an edge it goes on, and is read there
            _ey, _ex = -1j / self.k * _dx * _n, 1j / self.k * _dy * _n
            _power = np.abs(_ex) ** 2 + np.abs(_ey) ** 2
            self.parts_of_e = _ex, _ey
        else:
            _power = np.abs(self.u) ** 2
        self.power = _power
        _in = (slice(_j, _ny - _j), slice(_i, _nx - _i if _i else None))
        _come = (1 / _n if _p else _n).real if not _p else (_n / self.top).real       # the power of the wave through an area across it
        _cos = math.sqrt(max(0.0, 1 - (self.across / (self.k * _n.real)) ** 2))
        # what goes in through a frame round all of it and does not come out
        _x0, _x1, _y0, _y1 = _i + 1, _nx - _i - 1, _j + 1, _ny - _j - 1

        def out(u):
            _all = self._flow(u, 1, _y1)[_x0 if _i else 0:_x1 if _i else None].sum() - self._flow(u, 1, _y0)[_x0 if _i else 0:_x1 if _i else None].sum()
            return _all + (self._flow(u, 0, _x1)[_y0:_y1].sum() - self._flow(u, 0, _x0)[_y0:_y1].sum() if _i else 0.0)
        _k = np.unravel_index(int(np.argmax(_power[_in])), _power[_in].shape)
        _most = float(_power[_in][_k]), (float(self.x[_in[1]][_k[1]]), float(self.y[_in[0]][_k[0]]))
        _lit = Lit(self.at, 0.0, most=_most[0], where=_most[1], cells=self.u.size)
        _lost = self._lost(self.u, *self._through, self.mean)
        if self.repeats:
            _down = self._alone_down()
            _whole = float(-self._flow(_down, 1, _y1).sum())                       # through the same cells, so that their size falls out
            _lit.reflected = float(self._flow(self.u - _down, 1, _y1).sum() / _whole)
            _kz, _step = np.sqrt(self.under * self.k**2 - self.across**2 + 0j).real, self.y[_y0] - self.y[_y0 - 1]
            _lit.passed = float(-self._flow(self.u, 1, _y0).sum() / (np.sinc(_kz * _step / np.pi) if _kz else 1.0) / (_come * _cos * (self.faces[0][-1] - self.faces[0][0])))
            _lit.absorbed = float(_lost / (_come * _cos * (self.faces[0][-1] - self.faces[0][0])))
        else:
            _lit.scattered = float(out(self.added) / _come)
            _lit.absorbed = float((_lost - self._lost(self.come, *self._layers, self._layers_mean)) / _come)     # what the layers alone take is not theirs
        return _lit

    def _lost(self, u, cx, cy, mean):
        """The power that becomes heat in the box: of H by its slopes through 1 / e, of E by itself."""
        _i, _j = self.inner
        _in = (slice(_j, len(self.y) - _j), slice(_i, len(self.x) - _i if _i else None))
        if self.polarization == "s":
            return self.k * float((mean.imag * np.abs(u) ** 2 * np.diff(self.faces[1])[:, None] * np.diff(self.faces[0])[None, :])[_in].sum())
        _left = np.roll(u, 1, 1)
        if self.repeats:
            _left[:, 0] /= self._turn
        _slow = -(cx.imag * np.abs(u - _left) ** 2 + cy.imag * np.abs(u - np.roll(u, 1, 0)) ** 2)
        return float(_slow[_in].sum()) / self.k

    def _alone_down(self):
        """The wave that comes, by itself."""
        _kz = np.sqrt(self.top * self.k**2 - self.across**2 + 0j)
        _edge = self.y[-1]
        _i = len(self.y) - 1
        _t = self.come[_i, len(self.x) // 2] / self._u_factor(_kz)
        return _t * np.exp(-1j * _kz * (self.y - _edge))[:, None] * np.exp(1j * self.across * (self.x - self.x[len(self.x) // 2]))[None, :]

    def _u_factor(self, kz):
        """1 + what the stack throws back, at the uppermost cell."""
        _a, _b = self.come[-1, len(self.x) // 2], self.come[-2, len(self.x) // 2]
        _s = self.y[-1] - self.y[-2]            # u = d (e^{-i kz y} + r e^{i kz y}) with y from the uppermost
        _r = (_b - _a * np.exp(1j * kz * _s)) / (_a * np.exp(-1j * kz * _s) - _b)
        return 1 + _r

    def at(self, kind, x, y, z=None):
        _v = self.power if kind == "power" else self.u
        _i, _j = (np.clip(np.searchsorted(_m, _q) - 1, 0, len(_m) - 2) for _m, _q in ((self.x, x), (self.y, y)))
        _fx, _fy = np.clip((x - self.x[_i]) / (self.x[_i + 1] - self.x[_i]), 0, 1), np.clip((y - self.y[_j]) / (self.y[_j + 1] - self.y[_j]), 0, 1)
        return (1 - _fy) * ((1 - _fx) * _v[_j, _i] + _fx * _v[_j, _i + 1]) + _fy * ((1 - _fx) * _v[_j + 1, _i] + _fx * _v[_j + 1, _i + 1])


# ── in three dimensions ──

class Space:
    """The same with z; the wave comes straight down. cell: how large each is; layer: cells that swallow at each open side."""

    def __init__(self, sizes, parts, ground, wavelength, polarization="p", repeats=(False, False), cell=None, layer=10, periods=None, threads=1):
        self.sizes, self.parts, self.ground = sizes, [(_r, complex(_e)) for _r, _e in parts], complex(ground)
        self.wavelength, self.polarization, self.threads, self.periods = wavelength, polarization, threads, periods or 14 + max((min(60, 0.6 / _g) for _g in (drude(_e, 1.0)[1] for _, _e in self.parts if _e.real < 1)), default=0)
        # the reckoning has E along x: for one along z the two change places
        self.turned = polarization == "s"
        self.names = ("z", "y", "x") if self.turned else ("x", "y", "z")
        self.repeats = repeats[::-1] if self.turned else tuple(repeats)
        _slow = max([math.sqrt(max(abs(self.ground.real), 1.0)), *(math.sqrt(max(_e.real, 1.0)) for _, _e in self.parts if _e.real > 0)])
        _spans = [_b[2 * _i + 1] - _b[2 * _i] for _r, _ in self.parts for _b in (_r.bounds(),) for _i, _a in enumerate("xyz") if _b[2 * _i] is not None and _b[2 * _i + 1] - _b[2 * _i] < 0.999 * (sizes[_a][1] - sizes[_a][0])]
        _want = cell or min(wavelength / 16 / _slow, min(_spans, default=wavelength) / 8)
        _long = [sizes[_a][1] - sizes[_a][0] for _a in self.names]
        self.gap, self.layer = 3, layer         # cells between the box of the wave and what swallows

        def count(step):
            return [max(4, round(_l / step)) if _i != 1 and self.repeats[_i // 2] else math.ceil(_l / step) + 2 * (self.gap + layer) for _i, _l in enumerate(_long)]
        self.coarser = 1.0
        while math.prod(count(_want)) > MOST:
            _want, self.coarser = _want * 1.05, self.coarser * 1.05
        self.h = _want
        if any(self.repeats):                   # so many whole cells for a period
            _p = [_l for _i, _l in ((0, _long[0]), (1, _long[2])) if self.repeats[_i]]
            self.h = _p[0] / round(_p[0] / self.h)
            if len(_p) > 1 and abs(_p[1] / self.h - round(_p[1] / self.h)) > 0.02:
                raise ValueError(say("two periods that no cell divides: make mesh(..) a part of both", "두 주기를 함께 나누는 칸이 없습니다. mesh(..) 를 둘의 약수로 주십시오"))
        self.shape = tuple(count(self.h))       # along x, y, z
        self.edge = [0 if _i != 1 and self.repeats[_i // 2] else self.gap + layer for _i in range(3)]       # the cell in which the box begins
        self.begin = [sizes[_a][0] - _e * self.h for _a, _e in zip(self.names, self.edge)]

    def places(self, off):
        """x, y, z of the script at points `off` cells from the corner of each cell; beyond the box what is at its side goes on."""
        _all = {}
        for _i, _a in enumerate(self.names):
            _s = [1, 1, 1]
            _s[2 - _i] = -1
            _p = self.begin[_i] + (np.arange(self.shape[_i]) + off[_i]) * self.h
            _all[_a] = (_p if _i != 1 and self.repeats[_i // 2] else np.clip(_p, self.sizes[_a][0] + self.h, self.sizes[_a][1] - self.h)).reshape(_s)
        return _all["x"], _all["y"], _all["z"]

    def _share(self, region, off, d=None):
        _d = region.depth(*self.places(off)) if d is None else d
        return np.clip(0.5 + np.broadcast_to(_d, self.shape[::-1]) / self.h, 0, 1).astype(np.float32)

    def solve(self):
        native = _native()
        _nx, _ny, _nz = self.shape
        _h, _dt = self.h, 0.55 * self.h         # below 1 / sqrt 3
        _c, _w = 0.55, 2 * math.pi / self.wavelength
        _hard = [_e for _, _e in self.parts if self._as_mirror(_e)]
        _keep, _give, _lose, _drive = [], [], [], []
        _any = any(_e.real < 1 and not self._as_mirror(_e) for _, _e in self.parts)
        for _f in range(3):
            _off = [0.0, 0.0, 0.0]
            _off[_f] = 0.5
            _e = np.full(self.shape[::-1], self.ground.real, np.float32)
            _s = np.full(_e.shape, _w * self.ground.imag, np.float32)
            _plasma, _slows, _mirror = np.zeros(_e.shape, np.float32), np.zeros(_e.shape, np.float32), np.zeros(_e.shape, bool)
            for _r, _of in self.parts:
                _part = self._share(_r, _off)
                if self._as_mirror(_of):
                    _mirror |= _part >= 0.5
                    continue
                _mirror &= _part < 0.5
                if _of.real >= 1:
                    _e += _part * (_of.real - _e)
                    _s += _part * (_w * _of.imag - _s)
                    _plasma *= 1 - _part
                else:                           # free charges that have just this permittivity at this frequency
                    _p, _g = drude(_of, _w)
                    _part = (_part >= 0.5).astype(np.float32)       # half of it in a cell would ring by itself
                    _e += _part * (1 - _e)
                    _s *= 1 - _part
                    _plasma += _part * (_p**2 - _plasma)
                    _slows += _part * (_g - _slows)
            _a = _s * _dt / (2 * _e)
            _keep.append(np.where(_mirror, 0, (1 - _a) / (1 + _a)).astype(np.float32).ravel())
            _give.append(np.where(_mirror, 0, _c / _e / (1 + _a)).astype(np.float32).ravel())
            if _any:
                _lose.append(((1 - _slows * _dt / 2) / (1 + _slows * _dt / 2)).astype(np.float32).ravel())
                _drive.append((_plasma * _dt * _h / (1 + _slows * _dt / 2)).astype(np.float32).ravel())
        # what swallows
        _l = self.layer
        _q = np.stack([np.concatenate([(_l - np.arange(_l) - _o) / _l, (np.arange(_l) + 1 + _o) / _l]) for _o in (0.0, 0.5)])
        _q = np.clip(np.stack([_q[0], np.concatenate([(_l - np.arange(_l) - 0.5) / _l, (np.arange(_l) + 1.5 - 0.5) / _l])]), 0, 1)
        _deep = 0.8 * 4 / _h * _q**3
        _decay = np.exp(-(_deep + 0.05 * _w) * _dt)
        _push = (_deep / (_deep + 0.05 * _w) * (_decay - 1))
        # the wave by itself, on the same cells along y, over what goes on at the sides
        _from, _to = [_e for _e in self.edge], [_n - 1 - _e for _n, _e in zip(self.shape, self.edge)]
        _corner = slice(0, _nx * _ny, _nx)      # the first column
        _row = lambda _v: _v[0][_corner]        # noqa: E731
        _travel = (self.sizes["y"][1] - self.sizes["y"][0])
        _steps = int((self.periods * self.wavelength + 4 * _travel) / _dt)
        _each = max(1, int(self.wavelength / _dt / 14))
        _steps -= _steps % _each
        _n0 = math.sqrt(self.ground.real)
        _wide = 1.1 * self.wavelength
        _pulse = lambda _t: np.exp(-(((_t - 3.2 * _wide) / _wide) ** 2)) * np.cos(_w * (_t - 3.2 * _wide))      # noqa: E731
        _js = _to[1] + 2
        _we, _wh = np.zeros((_steps, _ny), np.float32), np.zeros((_steps, _ny), np.float32)
        _E, _H, _J, _me, _mh = np.zeros(_ny), np.zeros(_ny), np.zeros(_ny), np.zeros(_ny), np.zeros(_ny)
        _inward = np.zeros((2, 2, _ny))         # decay, push at E and at H
        _inward[0] = 1.0
        for _k in (0, 1):
            _inward[0, _k, :_l], _inward[0, _k, -_l:] = _decay[_k, :_l], _decay[_k, _l:]
            _inward[1, _k, :_l], _inward[1, _k, -_l:] = _push[_k, :_l], _push[_k, _l:]
        _k0, _g0 = _row(_keep).astype(float), _row(_give).astype(float)
        _lo, _dr = (_row(_lose).astype(float), _row(_drive).astype(float)) if _any else (np.zeros(_ny), np.zeros(_ny))
        for _n in range(_steps):
            _we[_n] = _E
            _s = np.append(_E[1:], 0.0) - _E
            _mh = _inward[0, 1] * _mh + _inward[1, 1] * _s
            _H = _H + _c * (_s + np.where(_inward[1, 1] != 0, _mh, 0))
            _H[_js] += _c * _pulse(_n * _dt)
            _wh[_n] = _H
            _s = _H - np.append(0.0, _H[:-1])
            _me = _inward[0, 0] * _me + _inward[1, 0] * _s
            _J = _lo * _J + _dr * _E
            _E = _k0 * _E + _g0 * (_s + np.where(_inward[1, 0] != 0, _me, 0) - _J)
            _E[_js] += _g0[_js] * _n0 * _pulse((_n + 0.5) * _dt + 0.5 * _h * _n0)
        _t = np.arange(0, _steps, _each)
        _turn = np.stack([np.cos(_w * (_t + 1) * _dt), np.sin(_w * (_t + 1) * _dt), np.cos(_w * (_t + 0.5) * _dt), np.sin(_w * (_t + 0.5) * _dt)], -1)
        _out = np.zeros(12 * _nx * _ny * _nz, np.float32)
        _work = lambda _on: native.light(self.shape, _c, tuple(_keep), tuple(_give), tuple(_lose) or None, tuple(_drive) or None, self.repeats, tuple(_from), tuple(_to), _decay.astype(np.float32),
                             _push.astype(np.float32), _we, _wh, _each, np.ascontiguousarray(_turn), _out, self.threads, _on.device)        # noqa: E731
        _solver = say("light in space", "3차원 빛")
        _left = devices.run(_solver, devices.choose(_solver, _nx * _ny * _nz * _steps, 50_000_000, ("single",), "single", cpu=("single",)), _work)
        _one = (_pulse(_t * _dt) * np.exp(1j * _w * _t * _dt)).sum()        # the same sum of the wave that comes, where it is let in
        _f = _out.view(np.complex64).reshape(6, _nz, _ny, _nx) / np.complex64(_one)
        self.fields, self.hard = _f, _hard
        self.alone = (_we[_t] * np.exp(1j * _w * _t * _dt)[:, None]).sum(0) / _one, (_wh[_t] * np.exp(1j * _w * (_t + 0.5) * _dt)[:, None]).sum(0) / _one
        return self._told(float(_left), _from, _to, _w, _n0)

    def _as_mirror(self, e):
        """A metal in which light dies within less than a cell: a mirror, whose losses are found from H at its face."""
        return e.real < 0 and self.wavelength / (2 * math.pi * np.sqrt(e).imag) < 1.5 * self.h

    def _told(self, left, first, last, w, n0):
        _f, _h = self.fields, self.h
        _mean = lambda _v, *_axes: functools.reduce(lambda _a, _b: (_a + np.roll(_a, -1, 2 - _b)) / 2, _axes, _v)       # noqa: E731  from where it is to the middle of cells
        _e = [_mean(_f[0], 1, 2), _mean(_f[1], 0, 2), _mean(_f[2], 0, 1)]
        _mirror = np.zeros(_e[0].shape, bool)
        _metal = np.full(_e[0].shape, -1, np.int16)
        _eps = np.full(_e[0].shape, self.ground.imag, np.float32)
        for _k, (_r, _of) in enumerate(self.parts):
            _in = self._share(_r, (0.5, 0.5, 0.5)) >= 0.5
            if self._as_mirror(_of):
                _mirror |= _in
                _metal[_in] = _k
            else:
                _mirror &= ~_in
                _metal[_in] = -1
                _eps[_in] = _of.imag
        self.mirror = _mirror
        self.power = sum(np.abs(_v) ** 2 for _v in _e)
        self.power[_mirror] = 0
        self.wave = _e[0]
        _box = tuple(slice(_a, _b + (1 if _r else 0)) for _a, _b, _r in zip(first[::-1], last[::-1], (self.repeats[1], False, self.repeats[0])))
        _heat = float((_eps * self.power)[_box].sum()) * _h**3 * w
        # at the face of a mirror: Re Z |H along it|^2, over the area that the face has and not the steps that stand for it
        _parts = [_k for _k, (_, _of) in enumerate(self.parts) if self._as_mirror(_of)]
        if _parts:
            _hm = [_mean(_f[3], 0), _mean(_f[4], 1), _mean(_f[5], 2)]
            _size = sum(np.abs(_v) ** 2 for _v in _hm)
            for _k in _parts:
                _r, _of = self.parts[_k]
                _d = np.broadcast_to(_r.depth(*self.places((0.5, 0.5, 0.5))), _mirror.shape)
                for _axis in range(3):
                    for _way in (1, -1):
                        _next = np.roll(_mirror, -_way, 2 - _axis)
                        _face = (_metal == _k) & ~_next
                        _face_box = np.zeros(_face.shape, bool)
                        _face_box[_box] = _face[_box]
                        _at = np.nonzero(_face_box)
                        if not len(_at[0]):
                            continue
                        _n = [((_d[tuple(np.clip(_v + (_a == _g), 0, _d.shape[_g] - 1) for _g, _v in enumerate(_at))] - _d[tuple(np.clip(_v - (_a == _g), 0, _d.shape[_g] - 1) for _g, _v in enumerate(_at))])) for _a in (2, 1, 0)]
                        _norm = np.sqrt(sum(_v**2 for _v in _n))
                        _lean = np.where(_norm > 0, np.abs(_n[_axis]) / np.maximum(_norm, 1e-30), 1.0)
                        _out = tuple((_v + (_way if _g == 2 - _axis else 0)) % _d.shape[_g] for _g, _v in enumerate(_at))
                        _heat += float((_size[_out] * _lean).sum()) * _h**2 * (1 / np.sqrt(_of)).real
        if not any(self.repeats):               # what the layers alone take is not of the bodies
            _heat -= self._alone_heat(w, _metal, _eps, first, last)
        _lit = Lit(self.at, _heat / n0, cells=_mirror.size, left=left)
        _p = self.power[_box]
        _i = np.unravel_index(int(np.argmax(_p)), _p.shape)
        _lit.most = float(_p[_i])
        _place = {_a: self.begin[_g] + (_i[2 - _g] + (_box[2 - _g].start) + 0.5) * _h for _g, _a in enumerate(self.names)}
        _lit.where = tuple(_place[_a] for _a in "xyz")

        def flow(axis, at, fields, low, high):
            """The power through a plane across an axis, towards larger numbers: at the places of E on it."""
            _u, _v = (axis + 1) % 3, (axis + 2) % 3
            _cut = lambda _x, _k: np.take(_x, _k, 2 - axis)     # noqa: E731
            _hu, _hv = ((_cut(fields[3 + _o], at) + _cut(fields[3 + _o], at - 1)) / 2 for _o in (_u, _v))
            _eu, _ev = _cut(fields[_u], at), _cut(fields[_v], at)
            _one, _two = (_eu * np.conj(_hv)).real, (_ev * np.conj(_hu)).real
            _ways = [_g for _g in (2, 1, 0) if _g != axis]          # the two axes of the plane, as the arrays have them

            def whole(x, half):
                """Over the plane from low to high: what stands half a cell on along `half` counts once, on the other way the ends count half."""
                for _n, _g in enumerate(_ways):
                    _x = np.moveaxis(x, _n, 0)
                    if _g != 1 and self.repeats[_g // 2]:
                        continue
                    _w = np.zeros(_x.shape[0])
                    _w[low[_g]:high[_g] + (_g != half)] = 1.0
                    if _g != half:
                        _w[[low[_g], high[_g]]] = 0.5
                    x = np.moveaxis(_x * _w[:, None], 0, _n)
                return float(x.sum())
            return (whole(_one, _u) - whole(_two, _v)) * _h**2
        if all(self.repeats):
            _wide = self.shape[0] * self.shape[2] * _h**2 * n0
            _up = np.array(_f[:, :, last[1] + 3 - 1:last[1] + 5])             # above where the wave is let in, the stack alone has only what goes up
            for _i, _alone in ((0, self.alone[0]), (5, self.alone[1])):
                _up[_i] += _alone[None, last[1] + 2:last[1] + 5, None]
            _between = lambda _e: math.cos(min(w * math.sqrt(max(_e.real, 0.0)) * _h / 2, 1.0))      # noqa: E731  H is the mean of two places
            _lit.reflected = flow(1, 2, _up, [0, 0, 0], [_n - 1 for _n in self.shape]) / _wide / _between(self.ground)
            _under = next((_e for _r, _e in reversed(self.parts) if self._through(_r) and _r.bounds()[2] <= self.sizes["y"][0]), self.ground)
            _down = -flow(1, first[1] + 1, _f, [0, 0, 0], [_n - 1 for _n in self.shape]) / _wide
            _lit.passed = max(_down, 0.0) / _between(_under) if not self._shut() else 0.0
            _lit.absorbed = _heat / _wide
        elif not any(self.repeats):
            _low, _high = [_a - 2 for _a in first], [_b + 2 for _b in last]
            _all = 0.0
            for _axis in range(3):
                _all += flow(_axis, _high[_axis], _f, _low, _high) - flow(_axis, _low[_axis], _f, _low, _high)
            _lit.scattered = _all / n0
        return _lit

    def _alone_heat(self, w, metal, eps, first, last):
        """What the layers take of the wave when nothing else is there, over the box."""
        _area = (last[0] - first[0]) * (last[2] - first[2]) * self.h**2
        _e, _h = np.abs(self.alone[0]) ** 2, np.abs(self.alone[1]) ** 2
        _k, _sum = metal[first[2] + 1, :, first[0] + 1], 0.0
        _of = eps[first[2] + 1, :, first[0] + 1]
        for _j in range(first[1], last[1]):
            if _k[_j] < 0:
                _sum += w * float(_of[_j] * (_e[_j] + _e[_j + 1]) / 2) * self.h * _area
            for _next in (_j - 1, _j + 1):
                if _k[_j] >= 0 and _k[_next] < 0:
                    _sum += float((1 / np.sqrt(self.parts[_k[_j]][1])).real * _h[_next]) * _area
        return _sum

    def _shut(self):
        return any(self._as_mirror(_e) and self._through(_r) for _r, _e in self.parts)

    def _through(self, region):
        _b = region.bounds()
        return _b[0] <= self.sizes["x"][0] and _b[1] >= self.sizes["x"][1] and (_b[4] is None or (_b[4] <= self.sizes["z"][0] and _b[5] >= self.sizes["z"][1]))

    def at(self, kind, x, y, z):
        """Straight lines between the middles of cells: of those in the box, since outside of it is only what is scattered."""
        _v = self.power if kind == "power" else self.wave
        _p = {"x": x, "y": y, "z": z}
        _all = [np.clip((np.asarray(_p[_a], float) - self.begin[_i]) / self.h - 0.5, self.edge[_i], self.shape[_i] - self.edge[_i] - (1.001 if self.edge[_i] == 0 else 2)) for _i, _a in enumerate(self.names)]
        _low = [_q.astype(int) for _q in _all]
        _t = [_q - _l for _q, _l in zip(_all, _low)]
        _sum = 0.0
        for _c in range(8):
            _b = [(_c >> _i) & 1 for _i in range(3)]
            _weight = functools.reduce(lambda _a, _i: _a * (_t[_i] if _b[_i] else 1 - _t[_i]), range(3), 1.0)
            _sum = _sum + _weight * _v[_low[2] + _b[2], _low[1] + _b[1], _low[0] + _b[0]]
        return _sum


def drude(permittivity, w):
    """(plasma frequency, damping) of free charges that have this permittivity at the frequency w."""
    _x = -1 / (permittivity - 1)
    return w / math.sqrt(_x.real), w * _x.imag / _x.real


def _native():
    from .native import native
    return native
