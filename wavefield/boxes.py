"""The potential between contacts at their voltages, in a box of materials: -div (e grad V) = 0, by finite volumes.

The cells are small at the edges of what stands there and grow away from them. Where an edge runs through between two cells, how far it is
from each is kept, so a round or a slanted edge is no staircase to the field. A side of the box that is `open` goes on: the cells beyond it
grow until they are far from everything.

Lengths are in µm and potentials in V, so fields are in V/µm.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from m00nny_utils.util.words import say

from .native import native

VACUUM = 8.8541878e-18                          # F/µm
SIDES = {"left": (0, 0), "right": (0, 1), "bottom": (1, 0), "top": (1, 1), "front": (2, 0), "back": (2, 1)}
GROWS = 0.18                                    # of the distance: how much larger a cell is away from an edge
BEYOND, FARTHER = 30.0, 1.35                    # an open side goes on for so many boxes, each cell so much longer than the one before
MOST = {2: 350_000, 3: 2_500_000}               # cells
FLOATS = 1e6                                    # the permittivity that stands for a conductor on no contact, in three dimensions


def spaced(low, high, most, marks, scale=1.0):
    """The faces between cells from low to high. marks: (from, to, step) where cells are no larger than step; each end of them is a face."""
    marks = [(max(_a, low), min(_b, high), min(_s, most) * scale) for _a, _b, _s in marks if _b >= low and _a <= high]
    most *= scale
    _points = sorted({low, high, *(_p for _a, _b, _ in marks for _p in (_a, _b))})
    _kept = [low]
    for _p in _points[1:]:                      # edges that all but meet are one
        _near = min([most, *(_s for _a, _b, _s in marks if _a - _s <= _p <= _b + _s)])
        if _p - _kept[-1] > 0.3 * _near:
            _kept.append(_p)
        elif _p == high:
            _kept[-1:] = [high] if len(_kept) > 1 else [low, high]
    _all = [np.array([low])]
    for _p, _q in zip(_kept, _kept[1:]):
        _t = np.linspace(_p, _q, 400)
        _h = np.full(400, most)
        for _a, _b, _s in marks:
            np.minimum(_h, _s + GROWS * np.maximum(0, np.maximum(_a - _t, _t - _b)), out=_h)
        _n = np.concatenate([[0], np.cumsum((1 / _h[1:] + 1 / _h[:-1]) / 2 * np.diff(_t))])
        _count = max(1, math.ceil(_n[-1] - 1e-9))
        _all.append(np.interp(np.arange(1, _count + 1) / _count * _n[-1], _n, _t))
    return np.concatenate(_all)


@dataclass
class Box:
    """What is solved. sizes: {"x": (from, to), ..}; parts: [(Region, permittivity or None for a conductor, volts or None)], the later over
    the earlier; sides: {"top": volts, "left": "open" / "mirror" / "repeat", ..}, open where nothing is said; ground: the permittivity
    where nothing stands; most: the largest cell; finer: [(axis, from, to, step)]; round: x is the distance from an axis."""
    sizes: dict
    parts: list
    sides: dict
    ground: float = 1.0
    most: float = None
    finer: list = field(default_factory=list)
    round: bool = False
    threads: int = 1

    def __post_init__(self):
        self.axes = [_a for _a in "xyz" if _a in self.sizes]
        self.faces, self.beyond = self._mesh()

    # ── the cells ──

    def _mesh(self):
        _side = max(_b - _a for _a, _b in self.sizes.values())
        _most = self.most or _side / (90 if len(self.axes) == 2 else 40)
        _marks = {_a: [(_from, _to, _s) for _n, _from, _to, _s in self.finer if _n == _a] for _a in self.axes}
        for _region, _, _ in self.parts:
            _b = _region.bounds()
            _spans = {_a: _b[2 * _i:2 * _i + 2] for _i, _a in enumerate("xyz") if _a in self.axes and _b[2 * _i] is not None}
            _thin = min(_q - _p for _p, _q in _spans.values())
            _turned = _region.circle is not None or any(len(_l) != 4 for _l in _region.outlines)
            for _a, (_p, _q) in _spans.items():
                if _region.round and _region.circle is None:
                    _fine, _wide = _region.round / (5 if len(self.axes) == 2 else 2.5), _region.round
                else:
                    _fine, _wide = _thin / (30 if len(self.axes) == 2 else 10), 0.0
                _flat = _region.circle is not None and _region.stands and _a == "y"     # the ends of what stands up
                for _e in (_p, _q):
                    _marks[_a].append((_e - (0 if _flat else _wide), _e + (0 if _flat else _wide), _fine))
                    _marks[_a].append((_e, _e, _fine))
                if _turned and not _flat and not _region.round * 4 < _q - _p:
                    _marks[_a].append((_p, _q, _fine if _region.circle is None else _thin / (36 if len(self.axes) == 2 else 12)))
        _scale = 1.0
        while True:
            _all, _in = {}, {}
            for _i, _a in enumerate(self.axes):
                _f = spaced(*self.sizes[_a], _most, _marks[_a], _scale)
                _far = [None, None]
                for _end in (0, 1):
                    if self._side(_i, _end) == "open" and not (self.round and (_i, _end) == (0, 0)):
                        _step, _to, _far[_end] = abs(_f[1] - _f[0] if not _end else _f[-1] - _f[-2]), BEYOND * _side, []
                        while _to > 0:
                            _step *= FARTHER
                            _far[_end].append(_step)
                            _to -= _step
                _f = np.concatenate([_f[0] - np.cumsum(_far[0])[::-1] if _far[0] else [], _f, _f[-1] + np.cumsum(_far[1]) if _far[1] else []])
                _all[_a], _in[_a] = _f, (len(_far[0] or ()), len(_far[1] or ()))
            _count = math.prod(len(_f) - 1 for _f in _all.values())
            if _count <= MOST[len(self.axes)]:
                self.coarser = _scale
                return _all, _in
            _scale *= 1.12

    def _side(self, axis, end):
        return self.sides.get(next(_n for _n, _v in SIDES.items() if _v == (axis, end)), "open")

    @property
    def middles(self):
        return {_a: (_f[1:] + _f[:-1]) / 2 for _a, _f in self.faces.items()}

    # ── the solution ──

    def solve(self):
        _w = [np.diff(self.faces[_a]) if _a in self.axes else np.ones(1) for _a in "xyz"]
        _c = [self.middles[_a] if _a in self.axes else np.zeros(1) for _a in "xyz"]
        _shape = tuple(len(_v) for _v in _w[::-1])              # [z][y][x]
        _x, _y, _z = _c[0][None, None, :], _c[1][None, :, None], _c[2][:, None, None] if "z" in self.axes else None
        _e, _what = np.full(_shape, float(self.ground)), np.full(_shape, -1, np.int32)
        _way = {0: 2, 1: 1, 2: 0}                               # the axis x, y, z of an array
        _gap, _share = [], []                                   # from middle to middle through each face, and what of it is before the edge
        for _i in range(3):
            _v, _s = _w[_i], [1, 1, 1]
            _s[_way[_i]] = -1
            _before = np.roll(_v, 1)
            _gap.append(((_before + _v) / 2).reshape(_s))
            _share.append(np.broadcast_to((_before / (_before + _v)).reshape(_s), _shape).copy())
        for _k, (_region, _given, _volts) in enumerate(self.parts):
            _d = np.broadcast_to(_region.depth(_x, _y, _z), _shape)
            _in = _d > 0
            _what[_in] = _k
            _e[_in] = np.inf if _given is None or _volts is not None else _given
            for _i in range(3):
                if _shape[_way[_i]] == 1:
                    continue
                _back, _was = np.roll(_d, 1, _way[_i]), np.roll(_in, 1, _way[_i])
                _cut = _in != _was
                _t = np.abs(_back[_cut]) / np.maximum(np.abs(_back[_cut]) + np.abs(_d[_cut]), 1e-300)
                _share[_i][_cut] = np.clip(_t, 0.02, 0.98)
        self.what, _metal = _what, np.isinf(_e)
        _through, _couple = [], []
        _r = np.maximum(_c[0], 0) if self.round else None
        for _i in range(3):
            _ea, _eb = np.roll(_e, 1, _way[_i]), _e
            with np.errstate(divide="ignore"):
                _g = 1 / (_gap[_i] * (_share[_i] / _ea + (1 - _share[_i]) / _eb))       # e / length; between conductors infinite
            _g[np.isinf(_ea) & np.isinf(_eb)] = 0
            _first = [slice(None)] * 3
            _first[_way[_i]] = 0
            if self._side(_i, 0) != "repeat" or _shape[_way[_i]] == 1:
                _g[tuple(_first)] = 0
            _through.append(_g)
            _area = 1.0
            for _j in range(3):
                if _j != _i:
                    _s = [1, 1, 1]
                    _s[_way[_j]] = -1
                    _area = _area * _w[_j].reshape(_s)
            if self.round:
                _s = 2 * np.pi * (self.faces["x"][:-1] if _i == 0 else _r)
                _area = _area * np.maximum(_s, 0)[None, None, :]
            _couple.append(_g * _area)
        self._cells, self._e, self._metal, self._through = _w, _e, _metal, _through

        # held: at a voltage. group: a conductor on no contact is one unknown.
        _volts = np.full(_shape, np.nan)
        for _k, (_, _given, _v) in enumerate(self.parts):
            if _v is not None:
                _volts[_what == _k] = _v
        _held = np.isfinite(_volts)
        _own, _right, self._walls = np.zeros(_shape), np.zeros(_shape), {}
        for _name, (_i, _end) in SIDES.items():
            _v = self.sides.get(_name)
            if not isinstance(_v, (int, float)) or "xyz"[_i] not in self.axes:
                continue
            _at = [slice(None)] * 3
            _at[_way[_i]] = -1 if _end else 0
            _at = tuple(_at)
            _area = np.ones(_shape)
            for _j in range(3):
                if _j != _i:
                    _s = [1, 1, 1]
                    _s[_way[_j]] = -1
                    _area = _area * _w[_j].reshape(_s)
            if self.round:
                _area = _area * 2 * np.pi * (abs(self.faces["x"][-1 if _end else 0]) if _i == 0 else _r[None, None, :])
            with np.errstate(invalid="ignore"):
                _g = np.where(np.isinf(_e[_at]), 0, _e[_at]) * _area[_at] / (_w[_i][-1 if _end else 0] / 2)
            _own[_at] += _g
            _right[_at] += _g * _v
            self._walls[_name] = _at, _g, float(_v)
        self._couple = _couple
        self.volts = (self._direct if len(self.axes) == 2 else self._turning)(_couple, _own, _right, _held, _volts, _metal)
        return self

    def _groups(self, metal, held):
        """Of each cell in a conductor that is on no contact, which conductor; parts of the same name are one."""
        _names = {}
        _group = np.full(self.what.shape, -1)
        for _k, (_region, _, _v) in enumerate(self.parts):
            _here = (self.what == _k) & metal & ~held
            if _here.any():
                _group[_here] = _names.setdefault(_region.name, len(_names))
        return _group, len(_names)

    def _direct(self, couple, own, right, held, volts, metal):
        _shape = own.shape
        _group, _count = self._groups(metal, held)
        _free = ~held & (_group < 0)
        _at = np.full(_shape, -1)
        _at[_free] = np.arange(_free.sum()) + _count
        _at[_group >= 0] = _group[_group >= 0]
        _n = int(_free.sum()) + _count
        _own, _b = np.zeros(_n), np.zeros(_n)
        np.add.at(_own, _at[~held], own[~held])
        np.add.at(_b, _at[~held], right[~held])
        _rows, _columns, _values = [], [], []
        for _g, _axis in zip(couple, (2, 1, 0)):
            _i, _j, _hi, _hj, _vi = np.roll(_at, 1, _axis), _at, np.roll(held, 1, _axis), held, np.roll(volts, 1, _axis)
            _both = (_g > 0) & ~_hi & ~_hj & (_i != _j)
            _p, _q, _c = _i[_both], _j[_both], _g[_both]
            _rows += [_p, _q]
            _columns += [_q, _p]
            _values += [-_c, -_c]
            np.add.at(_own, _p, _c)
            np.add.at(_own, _q, _c)
            for _one, _mask, _v in ((_i, (_g > 0) & ~_hi & _hj, volts), (_j, (_g > 0) & _hi & ~_hj, _vi)):
                np.add.at(_own, _one[_mask], _g[_mask])
                np.add.at(_b, _one[_mask], _g[_mask] * _v[_mask])
        if not _b.any() and not held.any() and not self._walls:
            raise ValueError(say("no contact has a voltage: contact(\"top\", 10)", "전압을 건 곳이 없습니다: contact(\"top\", 10)"))
        _out = np.where(held, volts, 0.0)
        if _n:
            _own[_own == 0] = 1.0
            _all = np.arange(_n)
            _a = coo_matrix((np.concatenate([_own, *_values]), (np.concatenate([_all, *_rows]), np.concatenate([_all, *_columns]))), shape=(_n, _n)).tocsc()
            _found = splu(_a, permc_spec="MMD_AT_PLUS_A", options={"SymmetricMode": True}, diag_pivot_thresh=0.0).solve(_b)
            _out[~held] = _found[_at[~held]]
        self.left = 0.0
        return _out

    def _turning(self, couple, own, right, held, volts, metal):
        if not held.any() and not self._walls:
            raise ValueError(say("no contact has a voltage: contact(\"top\", 10)", "전압을 건 곳이 없습니다: contact(\"top\", 10)"))
        _loose = metal & ~held
        _faces, _own, _b = [], own.copy(), right.copy()
        for _g, _axis, _i in zip(couple, (2, 1, 0), range(3)):
            _g = _g.copy()
            _lb = np.roll(_loose, 1, _axis) & _loose
            if _lb.any():                       # within a conductor on no contact
                _g[_lb] = FLOATS * np.median(_g[_g > 0])
            _hb = np.roll(held, 1, _axis)
            _vb = np.roll(volts, 1, _axis)
            _next = lambda _v: np.roll(_v, -1, _axis)       # noqa: E731, B023  what belongs to the cell before the face
            _own += _g + _next(_g)
            _b += np.where(_hb, _g * np.nan_to_num(_vb), 0) + _next(np.where(held, _g * np.nan_to_num(volts), 0))
            _faces.append(np.ascontiguousarray(np.where(held | _hb, 0.0, _g)))
        _own[held], _b[held] = 1.0, volts[held]
        _own[_own == 0] = 1.0
        _x = np.where(held, volts, float(np.mean([*(_v for _, _, _v in self._walls.values()), *np.unique(volts[held])])))
        _root = np.sqrt(_own)                   # cells are of very different sizes: each row is divided so that what is left of it counts alike
        _faces = [np.ascontiguousarray(_f / (_root * np.roll(_root, 1, _axis))) for _f, _axis in zip(_faces, (2, 1, 0))]
        _x, _b = np.ascontiguousarray(_x * _root).ravel(), np.ascontiguousarray(_b / _root).ravel()
        self.turns, self.left = native.solve((*_faces, np.ones(own.shape)), _b, _x, 1e-9, 20000, False, self.threads)
        _x = _x / _root.ravel()
        if self.left > 1e-5:
            raise RuntimeError(say(f"the potential did not settle ({self.left:.0e} is left)", f"전위가 수렴하지 않았습니다 (남은 것 {self.left:.0e})"))
        return _x.reshape(own.shape)

    # ── what is read of it ──

    def strength(self):
        """[3][cells] field in V/µm along x, y, z in the middle of each cell, and [cells] its size at the strongest face; 0 in a conductor."""
        if not hasattr(self, "_field"):
            _all, _most = [], np.zeros(self.volts.shape)
            with np.errstate(divide="ignore", invalid="ignore"):
                _one = np.where(self._metal, 0.0, 1 / self._e)
            for _i, _axis in enumerate((2, 1, 0)):
                _d = self._through[_i] * (np.roll(self.volts, 1, _axis) - self.volts)
                _next = np.roll(_d, -1, _axis)
                for _name, (_at, _, _v) in self._walls.items():
                    if SIDES[_name][0] == _i:
                        _half = self._cells[_i][-1 if SIDES[_name][1] else 0] / 2
                        _e = np.where(self._metal[_at], 0, self._e[_at])
                        if SIDES[_name][1]:
                            _next[_at] = _e * (self.volts[_at] - _v) / _half
                        else:
                            _d[_at] = _e * (_v - self.volts[_at]) / _half
                if self.volts.shape[_axis] > 1:         # at a mirror nothing goes through; there the cell has one side
                    for _end, _side in ((0, _d), (1, _next)):
                        if self._side(_i, _end) in ("open", "mirror"):
                            _at = [slice(None)] * 3
                            _at[_axis] = -1 if _end else 0
                            if not any(SIDES[_n] == (_i, _end) for _n in self._walls):
                                _side[tuple(_at)] = 0
                _all.append((_d + _next) / 2 * _one)
                _most += np.maximum(np.abs(_d), np.abs(_next)) ** 2 * _one**2
            self._field = np.stack(_all), np.sqrt(_most)
        return self._field

    def charge(self):
        """{name: C} on each conductor, and on each side that is a contact as far as the box reaches: C for each µm of depth in two
        dimensions."""
        _all = {}
        _flow = np.zeros(self.volts.shape)
        for _g, _axis in zip(self._couple, (2, 1, 0)):
            _q = _g * (self.volts - np.roll(self.volts, 1, _axis))
            _flow += _q - np.roll(_q, -1, _axis)
        for _name, (_at, _g, _v) in self._walls.items():
            _all[_name] = float((_g * (_v - self.volts[_at]) * self.within[_at]).sum()) * VACUUM
            _flow[_at] += _g * (self.volts[_at] - _v)
        for _k, (_region, _, _) in enumerate(self.parts):
            _in = (self.what == _k) & self._metal
            if _in.any():
                _all[_region.name] = _all.get(_region.name, 0.0) + float(_flow[_in].sum()) * VACUUM
        return _all

    @property
    def within(self):
        """[cells]: which are in the box, and not beyond an open side."""
        _in = np.ones(self.volts.shape, bool)
        for _i, _a in enumerate("xyz"):
            if _a in self.axes:
                _s = [1, 1, 1]
                _s[2 - _i] = -1
                _in &= ((self.middles[_a] >= self.sizes[_a][0]) & (self.middles[_a] <= self.sizes[_a][1])).reshape(_s)
        return _in

    def at(self, values, x, y, z=None, blind=None):
        """values [cells] between the middles of cells at places; blind: cells that have no say, as those in a conductor."""
        _where = []
        for _a, _p in zip("xyz", (x, y, z)):
            if _a not in self.axes:
                _where.append((0, 0, 0.0))
                continue
            _m = self.middles[_a]
            _i = np.clip(np.searchsorted(_m, _p) - 1, 0, max(len(_m) - 2, 0))
            _j = np.minimum(_i + 1, len(_m) - 1)
            _where.append((_i, _j, np.clip((_p - _m[_i]) / np.maximum(_m[_j] - _m[_i], 1e-300), 0, 1)))
        _sum, _weight = 0.0, 0.0
        for _ci in (0, 1):
            for _cj in (0, 1):
                for _ck in ((0, 1) if "z" in self.axes else (0,)):
                    _t = 1.0
                    _index = []
                    for (_i, _j, _f), _c in zip(_where, (_ci, _cj, _ck)):
                        _index.append(_j if _c else _i)
                        _t = _t * (_f if _c else 1 - _f)
                    _cell = tuple(_index[::-1])
                    if blind is not None:
                        _t = _t * ~blind[_cell]
                    _sum, _weight = _sum + _t * values[_cell], _weight + _t
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(_weight > 1e-9, _sum / _weight, np.nan)
