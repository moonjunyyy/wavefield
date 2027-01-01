"""Electrons in a solid: where each of them can be, with what energy, and how they push each other.

    - div (C / m) grad psi + (band + U) psi = E psi          C = hbar^2 / 2 m_e
    - div (permittivity grad U) = (e / epsilon0) (n - donors)
    n(r) = sum over the levels of |psi(r)|^2 times how many electrons are in it at this temperature

The three are solved again and again until U is the one that its own electrons make. Lengths in nm, energies in eV; U is the energy of
an electron in the field, minus the voltage. Without a height the solid goes on for ever along z, where electrons run freely, and
everything is counted for a nanometre of it.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.linalg import eigh
from scipy.ndimage import zoom
from scipy.sparse import csr_array

from . import cells
from .native import native

C = 0.0380998212                                # hbar^2 / 2 m_e, eV nm^2
Q = 18.0951281                                  # e / epsilon0, V nm
K = 8.617333262e-5                              # Boltzmann, eV / kelvin


@dataclass
class Solid:
    """What the electrons are in, on the cells of a box, [nz][ny][nx]; nz = 1: endless along z.

    mass: of an electron there, in its own mass. band: the lowest energy it can have there. donors: per nm^3. gates: the voltage of a
    metal, not a number where there is none. repeats: what leaves on one side comes in on the other (x and y); else a wall.
    ground: where the field is held at 0: "bottom", "sides", "all" or "" (then the electrons and the donors have to cancel, and what they lack is spread evenly)."""
    step: float
    mass: np.ndarray
    band: np.ndarray
    permittivity: np.ndarray
    donors: np.ndarray
    gates: np.ndarray
    repeats: bool = False
    ground: str = "bottom"
    easy: np.ndarray | None = None              # how much 1 / mass is above that of `mass` along a thread
    way: np.ndarray | None = None               # [3][nz][ny][nx]: x, y, z of where the thread there goes

    @property
    def shape(self):
        return self.band.shape

    @property
    def flat(self):
        return self.shape[0] == 1

    @property
    def cell(self):
        """nm^3 of a cell; of a flat one nm^2, which is nm^3 for a nanometre of it."""
        return self.step ** (2 if self.flat else 3)


@dataclass
class Filling:
    """How many electrons there are, or up to which energy they come in from outside (then count is None). temperature: kelvin."""
    count: float | None = None
    level: float = 0.0
    temperature: float = 77.0
    push: bool = True                           # they feel each other
    single: bool = False                        # the levels are filtered in 32 bits


@dataclass
class Electrons:
    """What was found. levels: eV; waves: [level][nz][ny][nx], the sum of the squares times a cell is 1. held: electrons in each level.
    density: electrons per nm^3. field: U. fermi: up to where the levels are filled. off: eV that U is from its own electrons'."""
    solid: Solid
    levels: np.ndarray
    waves: np.ndarray
    held: np.ndarray
    density: np.ndarray
    field: np.ndarray
    fermi: float
    rounds: int = 0
    off: float = math.inf
    doubt: float = 0.0                          # eV that the levels may be off as solutions of the matrix
    notes: list = field(default_factory=list)

    @property
    def count(self):
        return float(self.density.sum() * self.solid.cell)

    @property
    def chance(self):
        """How likely one of the electrons is in a nm^3 at each place."""
        return self.density / max(self.count, 1e-300)

    def within(self, share):
        """How likely one of the electrons is in there; share: how much of each cell belongs to it."""
        return float((self.density * share).sum() / max(self.density.sum(), 1e-300))

    def at(self, energy, wide):
        """How likely an electron of this energy is in a nm^3 at each place: the levels round it, each as near as it is."""
        _w = np.exp(-0.5 * ((self.levels - energy) / wide) ** 2)
        _w = _w / _w.sum() if _w.sum() > 1e-12 else np.eye(len(_w))[np.argmin(np.abs(self.levels - energy))]
        return np.tensordot(_w, self.waves**2, 1)


# ── the matrices ──

def _faces(along, solid, axis, wrap):
    """The coupling of each cell with the one before it on this axis, of what is `along` in each: one after the other."""
    _n = along.shape[axis]
    if _n == 1:
        return np.zeros_like(along)
    _before = np.roll(along, 1, axis)
    _face = 2 * along * _before / (along + _before) / solid.step**2
    if not wrap:
        _face[(slice(None),) * axis + (0,)] = 0.0
    return _face


def _matrix(faces, own):
    """(x, y, z, own) as native has it; own: what the diagonal has beside the faces."""
    _own = own.copy()
    for _axis, _f in zip((2, 1, 0), faces):
        _own += _f + np.roll(_f, -1, _axis)
    return (*(np.ascontiguousarray(_f) for _f in faces), np.ascontiguousarray(_own))


def motion(solid, potential):
    """The matrix of one electron: 0 on the walls of the box, half a cell beyond the last centres."""
    _along = C / solid.mass
    _faces_ = [_faces(_along, solid, _axis, solid.repeats and _axis) for _axis in (2, 1, 0)]
    _own = potential.copy()
    for _axis in (2, 1, 0):
        if solid.shape[_axis] > 1 and not (solid.repeats and _axis):
            for _end in (0, -1):
                _at = (slice(None),) * _axis + (_end,)
                _own[_at] += 2 * _along[_at] / solid.step**2
    return (*_matrix(_faces_, _own), *(_threads(solid) if solid.easy is not None else ()))


def _threads(solid):
    """What a wave has less to pay along the threads, - div t (C easy) t grad, as the sparse part of a matrix. Its steps go from the cell
    behind to the cell ahead, since one-sided ones would take what changes across a slanted thread for a change along it; a tenth of those is
    left in, because a wave that turns over from cell to cell would else go free."""
    _there = np.flatnonzero(solid.easy.ravel() > 1e-9)
    _nz, _ny, _nx = solid.shape
    _k, _j, _i = np.unravel_index(_there, solid.shape)
    _t, _much, _sum, _all = solid.way.reshape(3, -1)[:, _there], np.sqrt(C * solid.easy.ravel()[_there]) / solid.step, None, solid.band.size
    _steps = {}
    for _s in (1, -1):
        _rows, _columns, _values = [np.arange(len(_there))], [_there], [-_s * _t.sum(0) * _much]
        for _axis, (_a, _b, _c, _wraps) in enumerate(((_i + _s, _j, _k, solid.repeats), (_i, _j + _s, _k, solid.repeats), (_i, _j, _k + _s, False))):
            _in = np.ones(len(_there), bool) if _wraps else (_a >= 0) & (_a < _nx) & (_b >= 0) & (_b < _ny) & (_c >= 0) & (_c < _nz)
            _rows.append(np.flatnonzero(_in))
            _columns.append((((_c % _nz) * _ny + _b % _ny) * _nx + _a % _nx)[_in])
            _values.append((_s * _t[_axis] * _much)[_in])
        _steps[_s] = csr_array((np.concatenate(_values), (np.concatenate(_rows), np.concatenate(_columns))), shape=(len(_there), _all))
    _mid = (_steps[1] + _steps[-1]) * 0.5
    _sum = csr_array(0.9 * (_mid.T @ _mid) + 0.05 * (_steps[1].T @ _steps[1] + _steps[-1].T @ _steps[-1]))
    _count = np.diff(_sum.indptr)
    _used = np.flatnonzero(_count)
    return _used.astype(np.int32), np.concatenate([[0], np.cumsum(_count[_used])]).astype(np.int32), _sum.indices.astype(np.int32), _sum.data.astype(float)


class Field:
    """The equation of U: matrix, what the gates and the ground add on the right, whether nothing holds it."""

    def __init__(self, solid):
        self.solid, _e = solid, solid.permittivity
        _gate = np.isfinite(solid.gates)
        self.free = ~_gate
        _held = np.where(_gate, -np.nan_to_num(solid.gates), 0.0)
        _all = [_faces(_e, solid, _axis, solid.repeats and _axis) for _axis in (2, 1, 0)]
        _own, self.right = np.zeros(solid.shape), np.zeros(solid.shape)
        for _axis, _f in zip((2, 1, 0), _all):  # a face between a gate and what is none: the gate's side is known
            _g, _h = np.roll(_gate, 1, _axis), np.roll(_held, 1, _axis)
            _cut = _f * (_gate != _g)
            self.right += _cut * np.where(_g, _h, 0) * self.free
            _own += _cut * self.free
            _back = np.roll(_cut * np.where(_gate, _held, 0) * ~_g, -1, _axis)
            self.right += _back
            _own += np.roll(_cut * ~_g, -1, _axis)
            _f[_gate | _g] = 0.0
        _ends = {"bottom": [(0, 0)], "sides": [(_a, _b) for _a in (1, 2) for _b in (0, -1)], "all": [(_a, _b) for _a in (0, 1, 2) for _b in (0, -1)], "": []}[solid.ground]
        _grounded = False
        for _axis, _end in _ends:
            if solid.shape[_axis] > 1 and not (solid.repeats and _axis):
                _at = (slice(None),) * _axis + (_end,)
                _own[_at] += (2 * _e / solid.step**2 * self.free)[_at]
                _grounded = True
        self.floating = not _grounded and not _gate.any()
        _own[_gate] = 1.0
        self.right[_gate] = _held[_gate]
        self.matrix = _matrix(_all, _own)

    def solve(self, right, begin, more=None, tolerance=1e-8, threads=1):
        """U with this on the right; more: added to the diagonal."""
        _m = self.matrix if more is None else (*self.matrix[:3], self.matrix[3] + more)
        _x = np.array(begin, float).ravel()
        threads = min(threads, 4) if _x.size > 400000 else 1        # waiting for each other takes longer than the work of a smaller one
        cells.solve(_m, np.ascontiguousarray(right, float).ravel(), _x, tolerance, 20000, self.floating and more is None, threads)
        return _x.reshape(self.solid.shape)


# ── how many electrons a level holds ──

def _table():
    """The integral of t^(-1/2) / (1 + exp(t - eta)) over t > 0, and its slope: t = s^2 makes it smooth."""
    _eta = np.linspace(-40, 60, 4001)
    _s = np.linspace(0, 11, 4401)
    _f = 1 / (1 + np.exp(np.clip(_s[None] ** 2 - _eta[:, None], -700, 700)))
    _w = np.full(len(_s), _s[1])
    _w[[0, -1]] /= 2
    return _eta, 2 * _f @ _w, 2 * (_f * (1 - _f)) @ _w


_TABLE = None


def holds(energy, warmth, mass=None):
    """(electrons in a level this far above the Fermi level, minus the slope of it). mass: along the endless z, or None: a closed box."""
    global _TABLE
    _eta = -np.asarray(energy) / warmth
    if mass is None:
        _f = 1 / (1 + np.exp(np.clip(-_eta, -700, 700)))
        return 2 * _f, 2 * _f * (1 - _f) / warmth
    if _TABLE is None:
        _TABLE = _table()
    _many = np.sqrt(np.maximum(_eta, 1.0))
    _far = _eta > 55                            # Sommerfeld's series
    _n = np.where(_far, 2 * _many * (1 - math.pi**2 / 24 / _many**4), np.interp(_eta, _TABLE[0], _TABLE[1]))
    _slope = np.where(_far, 1 / _many * (1 + math.pi**2 / 8 / _many**4), np.interp(_eta, _TABLE[0], _TABLE[2]))
    _unit = np.sqrt(warmth * mass / C) / math.pi
    return _unit * _n, _unit * _slope / warmth


def _fermi(levels, count, warmth, mass):
    _low, _high = levels[0] - 60 * warmth - 1, levels[-1] + 60 * warmth + 1
    for _ in range(200):
        _mid = (_low + _high) / 2
        _low, _high = (_low, _mid) if holds(levels - _mid, warmth, mass)[0].sum() > count else (_mid, _high)
    return (_low + _high) / 2


def _eigen(matrix):
    """Its eigenvalues and vectors. The quick way of LAPACK (divide and conquer) now and then gives up on a sound matrix; the plain one does not."""
    try:
        return np.linalg.eigh(matrix)
    except np.linalg.LinAlgError:
        return eigh(matrix, driver="ev")


# ── the levels ──

class Lowest:
    """The lowest levels of the matrix, by filtering a few vectors more than are wanted (Chebyshev, then Rayleigh and Ritz)."""

    def __init__(self, threads, single=False):
        """single: filtered in 32 bits; what comes of it is measured in 64 all the same."""
        self.threads, self.single, self._pool = threads, single, ThreadPoolExecutor(threads)

    def _parts(self, cells):
        return [slice(_i, min(_i + 4096, cells)) for _i in range(0, cells, 4096)]

    def _gram(self, a, b):
        return sum(self._pool.map(lambda _s: a[:, _s] @ b[:, _s].T, self._parts(a.shape[1])))

    def _turn(self, by, block):
        _out = np.empty((by.shape[1], block.shape[1]))
        list(self._pool.map(lambda _s: np.matmul(by.T, block[:, _s], out=_out[:, _s]) is None, self._parts(block.shape[1])))
        return _out

    def __call__(self, matrix, wanted, begin=None, tolerance=1e-4, most=60, cancelled=lambda: False):
        """(levels, waves [wanted][cells] of length 1, what is left of the equation)."""
        _own = matrix[3]
        _cells = _own.size
        _round = sum(np.abs(_f) + np.abs(np.roll(_f, -1, _a)) for _f, _a in zip(matrix[:3], (2, 1, 0)))
        _bottom, _top = float((_own - _round).min()) - 1e-6, float((_own + _round).max()) * 1.001 + 1e-6
        if len(matrix) > 4:                     # the sparse part is above 0, and no more than its rows
            _top += float(np.add.reduceat(np.abs(matrix[7]), matrix[5][:-1]).max(initial=0.0)) if len(matrix[4]) else 0.0
        _size = min(wanted + max(6, wanted // 5), _cells)
        _block = np.random.default_rng(0).standard_normal((_size, _cells))
        if begin is not None:
            _n = min(len(begin), _size)
            _block *= 1e-3 / math.sqrt(_cells)
            _block[:_n] = begin[:_n]
            _levels, _block, _ = self._ritz(matrix, _block)
            _first, _cut = _levels[0], _levels[-1]
        else:
            _first, _cut = _bottom, _bottom + 0.1 * (_top - _bottom)
        for _ in range(most):
            _cut = min(max(_cut, _first + 1e-6 * (_top - _first)), _first + 0.5 * (_top - _first))
            _degree = int(np.clip(3 * math.sqrt((_top - _cut) / (_cut - _first)), 10, 120))
            cells.filter(matrix, _block, _degree, _first - 1e-9, _cut, _top, self.single, self.threads)
            _levels, _block, _left = self._ritz(matrix, _block)
            _first, _cut = _levels[0], _levels[-1]
            if _left[:wanted].max() < tolerance or cancelled():
                break
        return _levels[:wanted], _block[:wanted], float(_left[:wanted].max())

    def _ritz(self, matrix, block):
        _through = np.empty_like(block)
        block /= np.linalg.norm(block, axis=1, keepdims=True)
        native.apply(matrix, block, _through, self.threads)
        _s, _h = self._gram(block, block), self._gram(block, _through)
        _d, _v = _eigen(_s)
        _v = _v[:, _d > 1e-12 * _d[-1]] / np.sqrt(_d[_d > 1e-12 * _d[-1]])
        _levels, _w = _eigen(_v.T @ ((_h + _h.T) / 2) @ _v)
        _w = _v @ _w
        _new, _moved = self._turn(_w, block), self._turn(_w, _through)
        _moved -= _levels[:, None] * _new
        return _levels, _new, np.linalg.norm(_moved, axis=1)


# ── all of it together ──

def solve(solid, filling, more=12, before=None, threads=1, tolerance=1e-4, most=40, cancelled=lambda: False):
    """Yields Electrons after each round, the last with U and its electrons in agreement. more: empty levels above those that hold electrons.
    before: Electrons to begin from, of the same solid or of one much like it."""
    _lowest, _field = Lowest(threads, filling.single), Field(solid)
    _warm = K * filling.temperature
    _u = _field.solve(_field.right, np.zeros(solid.shape), threads=threads)       # the gates alone
    if before is not None:
        _u = before.field if before.solid.shape == solid.shape else _finer(before.field, solid.shape)
    _waves = None
    if before is not None:
        _waves = np.stack([_finer(_w, solid.shape) for _w in before.waves]).reshape(len(before.waves), -1)
    _wanted = more + (len(before.levels) if before is not None else math.ceil((filling.count or 0) / 2) if not solid.flat else 8)
    _wanted = min(_wanted, solid.band.size // 4)
    _off, _mixed = math.inf, Mixed()
    for _round in range(1, most + 1):
        _matrix_ = motion(solid, solid.band + _u)
        while True:
            _levels, _waves, _left = _lowest(_matrix_, _wanted, _waves, tolerance=1e-4 if _off > 1e-2 else 2e-5, cancelled=cancelled)
            _mass = 1 / ((_waves**2) @ (1 / solid.mass).ravel()) if solid.flat else None
            _mu = filling.level if filling.count is None else _fermi(_levels, filling.count, _warm, _mass)
            _last = holds(_levels[-1:] - _mu, _warm, None if _mass is None else _mass[-1:])[0][0]
            _full = 2 if _mass is None else holds(0 * _levels[:1] - 0.05, _warm, _mass[:1])[0][0]
            if _last < 1e-4 * _full or _wanted >= min(400, solid.band.size // 4) or cancelled():
                break
            _wanted = min(int(_wanted * 1.4) + 4, 400, solid.band.size // 4)      # one that holds electrons may be missing
        # psi^2 over nm^3
        _chances = (_waves**2 / solid.cell).reshape(-1, *solid.shape)
        _held = holds(_levels - _mu, _warm, _mass)[0]
        _density = np.tensordot(_held, _chances, 1)
        _new = _u
        if filling.push:
            _new, _mu_new = _agree(_field, solid, filling, _levels, _chances, _u, _mu, _warm, _mass, threads)
            _off = float(np.abs(_new - _u).max())
        else:
            _off = 0.0
        _found = Electrons(solid, _levels, _waves.reshape(-1, *solid.shape) / math.sqrt(solid.cell), _held, _density, _u, float(_mu), _round, _off, _left)
        if _last >= 1e-4 * _full:
            _found.notes.append("levels")
        yield _found
        if _off < tolerance or cancelled():
            return
        _u = _mixed(_u, _new)


class Mixed:
    """The next U from the ones before and what each of them led to (Anderson): alone, waves and field can chase each other for ever."""

    def __init__(self, depth=5):
        self._depth, self._was = depth, []

    def __call__(self, u, led_to):
        _r = led_to - u
        self._was = [*self._was, (led_to, _r)][-self._depth:]
        if len(self._was) == 1:
            return led_to
        _d = np.stack([(_r - _b).ravel() for _, _b in self._was[:-1]])
        _g = _d @ _d.T
        _c = np.linalg.lstsq(_g + 1e-10 * np.trace(_g) * np.eye(len(_g)), _d @ _r.ravel(), rcond=None)[0]
        return led_to - sum(_a * (led_to - _b) for _a, (_b, _) in zip(_c, self._was))


def _finer(values, shape):
    """The same on another grid of the same box."""
    if values.shape == shape:
        return values
    return zoom(values, [_n / _m for _n, _m in zip(shape, values.shape)], order=1, mode="nearest", grid_mode=True)


def _agree(field_, solid, filling, levels, chances, before, mu, warmth, mass, threads):
    """The U that the electrons make when each level follows it place by place (Trellakis and others 1997): Newton's way."""
    _pool, _many = ThreadPoolExecutor(threads), len(levels)
    _flat = chances.reshape(_many, -1)
    _parts = [slice(_i, min(_i + 8192, _flat.shape[1])) for _i in range(0, _flat.shape[1], 8192)]
    _mass = None if mass is None else mass[:, None]

    def electrons(u, mu):
        _d, _out = (u - before).ravel(), np.empty((2, _flat.shape[1]))

        def part(s):
            _n, _slope = holds(levels[:, None] + _d[None, s] - mu, warmth, _mass)
            _out[0, s], _out[1, s] = (_flat[:, s] * _n).sum(0), (_flat[:, s] * _slope).sum(0)
        list(_pool.map(part, _parts))
        return _out[0].reshape(solid.shape), _out[1].reshape(solid.shape)

    _free, _count = field_.free, filling.count
    _fixed = field_.right - Q * solid.donors * _free
    _still = np.zeros(solid.shape)

    def wrong(u, n):
        """What is left of the equation of U; of one that nothing holds, but for a constant."""
        _out = np.empty((1, u.size))
        native.apply(field_.matrix, np.ascontiguousarray(u).reshape(1, -1), _out, threads)
        _r = _fixed + Q * n * _free - _out.reshape(u.shape)
        return _r - _r.mean() if field_.floating else _r

    _u, _mu = before, mu
    _n, _slope = electrons(_u, _mu)
    _r = wrong(_u, _n)
    _size = lambda _r, _n: float(np.abs(_r).max()) + (0 if _count is None else Q * abs(float(_n.sum()) * solid.cell - _count) / (solid.cell * _n.size))    # noqa: E731
    for _ in range(60):
        _stiff = Q * _slope * _free + (1e-9 if field_.floating else 0)
        _b = None if _count is None else _pool.submit(field_.solve, Q * _slope * _free, _still, _stiff, 1e-4, threads)
        _a = field_.solve(_r, _still, _stiff, 1e-4, threads)        # the next round of Newton's makes good what is left
        _dmu = 0.0
        if _count is not None:
            _b = _b.result()
            _over = float((_slope * (1 - _b)).sum()) * solid.cell
            _dmu = (_count - float(_n.sum()) * solid.cell + float((_slope * _a).sum()) * solid.cell) / _over if _over > 1e-12 else 0.0
            _a = _a + _dmu * _b
        _far, _now = 1.0, _size(_r, _n)
        while True:
            _next = _u + _far * _a
            _n2, _slope2 = electrons(_next, _mu + _far * _dmu)
            _r2 = wrong(_next, _n2)
            if _size(_r2, _n2) < _now or _far < 1e-3:
                break
            _far /= 2
        _moved = _far * float(np.abs(_a).max())
        _u, _mu, _n, _slope, _r = _next, _mu + _far * _dmu, _n2, _slope2, _r2
        if _moved < 1e-6:
            break
    _pool.shutdown()
    return _u, _mu


def effective(along, step, tolerance=1e-8):
    """(x, y): what a block of such a mixture passes on as a whole, of the permittivity, the conductivity for charge or heat, or whatever goes as
    - along grad: along: [nz][ny][nx] of the places. The block repeats in x and y; nothing leaves by its floor and its top."""
    _faces_ = [_faces(along, _Step(step), _axis, _axis > 0) for _axis in (2, 1, 0)]
    _m, _all = _matrix(_faces_, np.zeros(along.shape)), []
    for _axis in (2, 1):
        _f = _faces_[2 - _axis] * step**2       # through each face for a slope of 1
        _right, _u = (np.roll(_f, -1, _axis) - _f) / step, np.zeros(along.size)
        cells.solve(_m, np.ascontiguousarray(_right).ravel(), _u, tolerance, 20000, True, 1)
        _u = _u.reshape(along.shape)
        _all.append(float((_f * (1 + (_u - np.roll(_u, 1, _axis)) / step)).mean()))
    return tuple(_all)


@dataclass
class _Step:
    step: float


def finest(found):
    """The last of what solve() yields."""
    for _found in found:
        pass
    return _found


__all__ = ["C", "K", "Q", "Electrons", "Filling", "Solid", "effective", "finest", "holds", "motion", "replace", "solve"]
