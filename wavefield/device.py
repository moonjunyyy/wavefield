"""A device written as code: what it is made of, what stands where and how high, how many electrons are in it.

    from wavefield.device import Device, around, circle, device, knob

    @device
    def ring(radius=knob(1.6, 0.6, 3, "nm"), height=knob(9, 2, 14, "nm"), depth=knob(0.3, 0, 1, "eV")):
        d = Device(width=24, height=16)
        d.fill(d.material("matrix", mass=0.067, permittivity=12.9))
        pillar = d.material("pillar", mass=0.067, permittivity=12.9, band=-depth)
        for place in around(8, 7.5):
            d.put(pillar, circle(radius), at=place, height=height)
        d.electrons(16, donors=pillar)
        return d

    if __name__ == "__main__":
        ring.run()                              # a window in which each knob is a slider, or --radius 2 --picture a.png

ring(radius=2) is the Device, and ring(radius=2).solve() its Electrons (electrons.py). Lengths in nm, energies in eV.
"""
import inspect
import math
from dataclasses import dataclass, replace

import numpy as np
from m00nny_utils.util.params import param

from . import electrons, materials
from .bodies import Ball as Grain
from .bodies import Body, Grown, Model, Swept, Thread, Turned
from .electrons import Filling, Solid
from .materials import Ball, Material, Rod
from .shapes import WORKERS, Shape, around, box, circle, crescent, folded, in_turn, outline, picture, polygon, ring, rows


class Device:
    """A box of width x depth x height nm; without a height all that is in it goes on for ever along z. step: nm between places.
    edges: "closed", a wall no electron passes, or "repeats", the same again beside it for ever (x and y)."""

    def __init__(self, width, depth=None, height=None, step=0.5, edges="closed"):
        if edges not in ("closed", "repeats"):
            raise ValueError('edges are "closed" or "repeats"')
        self.width, self.deep, self.height, self.step, self.edges = float(width), float(depth or width), height and float(height), float(step), edges
        if min(self.width, self.deep, self.height or 1, self.step) <= 0:
            raise ValueError("a length is above 0")
        self.materials, self.background, self.parts, self.doped, self.gates, self.watched = {}, None, [], [], [], {}
        self.filling, self.ground_at, self.drawn_in = Filling(1.0), ("bottom" if height else "sides" if edges == "closed" else ""), None
        self.left_in, self.coated, self.of_holes = None, [], False
        self.mixed = {}                         # what share of the place each thing that was stirred in has got

    # ── what it is made of ──

    def material(self, name, mass=1.0, permittivity=1.0, band=0.0, gap=None, hole=None, metal=None):
        """Or one of materials.py, which are put and filled as they are. gap, hole: for holes. metal: its work function."""
        if mass <= 0 or permittivity <= 0:
            raise ValueError(f"{name}: a mass and a permittivity are above 0")
        self.materials[name] = Material(name, float(mass), float(permittivity), float(band), gap, hole, metal)
        return self.materials[name]

    def fill(self, material):
        """What is where nothing else is."""
        self.background = material

    def _body(self, shape, at=(0, 0), height=None, base=0.0, **more):
        """A shape raised; a body (bodies.py) is there already."""
        if not isinstance(shape, Shape):
            if self.height is None:
                raise ValueError("a body is for a device with a height: Device(width, height=..)")
            return shape
        if self.height is None and (height is not None or base or any(more.values())):
            raise ValueError("this device has no height: Device(width, height=..) gives it one")
        if height is None and any(more.values()):
            height = self.height - base
        return Body(shape, (float(at[0]), float(at[1])), float(base), math.inf if height is None else float(height), **more)

    def put(self, material, shape, at=(0, 0), height=None, base=0.0, hollow=0.0, twist=0.0, narrow=1.0, lean=(0, 0), surface=None):
        """What is put later is there in place of what was. height None: up to the top. hollow: how much lower the top is in its middle.
        twist: degrees that the top is turned against the foot; narrow: its size, the foot's being 1; lean: how far it is moved, x and y.
        shape: also a body, as sweep(), turn() and model() make them. surface: what covers it (materials.py), outside of its own size."""
        _more = {"hollow": float(hollow), "twist": float(twist), "lean": (float(lean[0]), float(lean[1]))}
        _more = {_k: _v for _k, _v in _more.items() if np.any(_v)} | ({"narrow": float(narrow)} if narrow != 1 else {})
        _body = self._body(shape, at, height, base, **_more)
        if surface is not None:
            self.parts.append((surface.material, Grown(_body, surface.thickness)))
            self.coated.append((_body, surface))
        self.parts.append((material, _body))

    def sweep(self, material, shape, path, twist=0.0, narrow=1.0, smooth=True, closed=False, surface=None):
        """A shape carried along a path of (x, y, z), across it everywhere. smooth: a curve through the places, else straight from one to
        the next. closed: back to where it began. twist and narrow: over the whole way."""
        self.put(material, Swept(shape, path, twist, narrow, smooth, closed), surface=surface)

    def turn(self, material, shape, at=(0, 0), base=0.0, degrees=360.0, start=0.0):
        """A shape turned about an upright axis, as on a lathe: its x is how far from the axis, its y how high over the base."""
        self.put(material, Turned(shape, at, base, degrees, start))

    def model(self, material, path, width, at=(0, 0), base=0.0, turn=0.0):
        """A body from an STL or an OBJ, so many nm wide."""
        self.put(material, Model(path, width, at, base, turn))

    def mix(self, things, within=None, seed=0, gap=0.35, tries=4000):
        """Stirs things in: {Ball(..) or Rod(..): what share of the place is to be theirs}, at places drawn by `seed`, none nearer to another than
        `gap` nm, not counting what covers them. within: (material, body) or a body where they are, else everywhere. The largest go in first;
        self.mixed says what share each got, which is less than was asked where no more found room."""
        if self.height is None:
            raise ValueError("a mixture is for a device with a height: Device(width, height=..)")
        _draw, _box = np.random.default_rng(seed), np.array([self.width, self.deep, self.height])
        _inside = within[1] if isinstance(within, tuple) else within
        _room = float(_box.prod()) if _inside is None else float(self.share(_inside).sum()) * self.cells()[0] ** 3
        _wraps = self.edges == "repeats"
        _low = np.array([-self.width / 2, -self.deep / 2, 0.0])
        _known, _wide = np.zeros((0, 3)), np.zeros(0)
        _size = lambda _t: _t.radius if isinstance(_t, Ball) else (_t.radius or _t.material.radius or 0.5) + _t.length / 1000 + _t.length / 2     # noqa: E731
        for _thing, _share in sorted(things.items(), key=lambda _i: -_size(_i[0])):
            _coat = _thing.surface.thickness if _thing.surface else 0.0
            _want, _got, _failed = _share * _room, 0.0, 0
            while _got < _want and _failed < tries:
                if isinstance(_thing, Ball):
                    _r = _thing.radius * max(0.3, 1 + _thing.spread * _draw.standard_normal())
                    _ends, _volume = np.zeros((1, 3)), 4 / 3 * math.pi * _r**3
                else:
                    _r = _thing.radius or _thing.material.radius
                    if not _r:
                        raise ValueError(f"a rod of {_thing.material.name} needs a radius")
                    _t = _draw.standard_normal(3) * [1 - _thing.upright, 1 - _thing.upright, 1]
                    _half = max(_thing.length / 2 - _r, 0) * _t / np.linalg.norm(_t)
                    _ends = np.linspace(-_half, _half, 2 + int(np.linalg.norm(_half) * 2 / _r))
                    _volume = math.pi * _r**2 * (_thing.length - 2 * _r) + 4 / 3 * math.pi * _r**3
                if _got > 0 and _got + _volume / 2 > _want:     # as near as whole things come to it
                    break
                _whole = _r + _coat
                _middle = _low + _draw.random(3) * _box
                _beads = _ends + _middle
                _out = (_beads[:, 2] < _whole).any() or (_beads[:, 2] > self.height - _whole).any()
                if not _wraps:
                    _out = _out or (np.abs(_beads[:, 0]) > self.width / 2 - _whole).any() or (np.abs(_beads[:, 1]) > self.deep / 2 - _whole).any()
                if not _out and _inside is not None:
                    _out = (_inside.depth(*_beads.T) < _whole).any()
                if not _out and len(_known):
                    _d = _beads[:, None] - _known[None]
                    if _wraps:
                        _d[..., 0] -= self.width * np.round(_d[..., 0] / self.width)
                        _d[..., 1] -= self.deep * np.round(_d[..., 1] / self.deep)
                    _out = ((_d**2).sum(-1) < (_whole + _wide + gap) ** 2).any()
                if _out:
                    _failed += 1
                    continue
                _failed, _got = 0, _got + _volume
                _known, _wide = np.concatenate([_known, _beads]), np.append(_wide, np.full(len(_beads), _whole))
                self.put(_thing.material, Grain(_middle, _r) if isinstance(_thing, Ball) else Thread(_beads[0], _beads[-1], _r), surface=_thing.surface)
            self.mixed[_thing.material.name] = self.mixed.get(_thing.material.name, 0.0) + _got / _room
        return self.mixed

    def effective(self, of=lambda _m: _m.permittivity, coarser=1.0):
        """(x, y): what the whole passes on, as of one even material (electrons.effective), where of(material) is what each passes on: its permittivity,
        or a conductivity of yours. A metal has a permittivity of 1000 here."""
        return electrons.effective(sum(_s * (of(_m) if _m.metal is None or of(_m) != _m.permittivity else 1e3) for _m, _s in self.shares(coarser).items()), self.cells(coarser)[0])

    def gate(self, volts, shape, at=(0, 0), height=None, base=0.0):
        """A metal at this voltage. No electron goes in."""
        self.gates.append((float(volts), self._body(shape, at, height, base)))

    def dope(self, per_cm3, shape=None, at=(0, 0), height=None, base=0.0):
        """Donors that have given their electron away; below 0: acceptors that have taken one."""
        self.doped.append((float(per_cm3) * 1e-21, None if shape is None else self._body(shape, at, height, base)))

    def watch(self, name, shape, at=(0, 0), height=None, base=0.0):
        """A place of which it is told how likely an electron is there."""
        self.watched[name] = self._body(shape, at, height, base)

    # ── the electrons ──

    def electrons(self, count=None, level=0.0, temperature=77.0, push=True, donors=None, precision="double"):
        """count: so many (of a device without a height: in a nm of it); None: as many as come in from outside up to `level` eV.
        donors: the material they are from; it keeps the charge they left, spread evenly in it. push False: they do not feel each other.
        precision: "single" filters the levels in 32 bits and measures them in 64."""
        if precision not in ("double", "single"):
            raise ValueError('precision is "double" or "single"')
        if temperature < 1 or (count is not None and count <= 0):
            raise ValueError("a temperature of 1 kelvin or more, and more than no electrons")
        if donors is not None and count is None:
            raise ValueError("donors= is for a number of electrons; dope() says how many donors there are")
        self.left_in, self.of_holes = donors, False
        self.filling = Filling(None if count is None else float(count), float(level), float(temperature), bool(push), precision == "single")

    def holes(self, count=None, level=0.0, **more):
        """As electrons(), of holes in the highest filled band. level: of the electrons, as there; donors: here the material that took the electrons
        that are missing."""
        self.electrons(count, -level, **more)
        self.of_holes = True

    def ground(self, where):
        """Where the voltage is held at 0: "bottom", "sides", "all", or "" nowhere."""
        if where not in ("bottom", "sides", "all", ""):
            raise ValueError('the ground is at the "bottom", the "sides", "all" or ""')
        self.ground_at = where

    # ── on a grid ──

    def cells(self, coarser=1.0):
        """(step, x [nx], y [ny], z [nz] or None): the middles of the cells; x and y from the middle of the box, z from its floor."""
        _nx = max(4, round(self.width / (self.step * coarser)))
        _h = self.width / _nx
        _ny, _nz = max(1, round(self.deep / _h)), None if self.height is None else max(2, round(self.height / _h))
        return _h, (np.arange(_nx) + 0.5 - _nx / 2) * _h, (np.arange(_ny) + 0.5 - _ny / 2) * _h, None if _nz is None else (np.arange(_nz) + 0.5) * _h

    def _where(self, body, coarser=1.0):
        """Yields (slices, x, y, z): the places near a body, once for each time it is there (a device that repeats has it beside itself too)."""
        _h, _x, _y, _z = self.cells(coarser)
        _low, _high = body.bounds() if hasattr(body, "bounds") and _z is not None else (np.full(3, -np.inf), np.full(3, np.inf))
        _off = [(0, 0)] if self.edges == "closed" else [(_i, _j) for _i in (-1, 0, 1) for _j in (-1, 0, 1)]
        for _i, _j in _off:
            _some = []
            for _places, _a, _b, _moved in ((_z if _z is not None else np.zeros(1), _low[2], _high[2], 0.0), (_y, _low[1], _high[1], _j * self.deep), (_x, _low[0], _high[0], _i * self.width)):
                _in = np.flatnonzero((_places - _moved > _a - _h) & (_places - _moved < _b + _h))
                if not len(_in):
                    break
                _some.append((slice(_in[0], _in[-1] + 1), _places[_in[0]:_in[-1] + 1] - _moved))
            else:
                _at = np.ix_(*(_p for _, _p in _some))
                yield tuple(_s for _s, _ in _some), _at[2], _at[1], None if _z is None else _at[0]

    def _shape(self, coarser):
        return tuple(1 if _a is None else len(_a) for _a in self.cells(coarser)[:0:-1])

    def share(self, body, coarser=1.0):
        """[nz][ny][nx]: how much of each cell lies in it."""
        _all, _h = np.zeros(self._shape(coarser)), self.cells(coarser)[0]
        for _s, *_at in self._where(body, coarser):
            _all[_s] = np.maximum(_all[_s], np.clip(0.5 + body.depth(*_at) / _h, 0.0, 1.0))
        return _all

    def shares(self, coarser=1.0):
        """{material: how much of each cell it is}"""
        if self.background is None:
            raise ValueError("what the device is filled with is missing: d.fill(material)")
        _shape, _h = self._shape(coarser), self.cells(coarser)[0]
        _all = {self.background: np.ones(_shape)}
        for _material, _body in self.parts:
            _all.setdefault(_material, np.zeros(_shape))
            for _where, *_at in self._where(_body, coarser):
                _s = np.clip(0.5 + _body.depth(*_at) / _h, 0.0, 1.0)
                for _v in _all.values():
                    _v[_where] *= 1 - _s
                _all[_material][_where] += _s
        return _all

    def stuff(self):
        """What it is made of, with the bands that are found for the threads, as electrons (or holes) have it."""
        _all = {self.background: None, **{_m: None for _m, _ in self.parts}}
        _own = [_m.of_holes() if self.of_holes else _m for _m in _all]
        return [replace(_m, band=_own[0].band if _m.metal is not None else _m.standing_in(_own[0])) for _m in _own]

    def _surfaces(self, coarser):
        """e per nm^3 of the groups on what is covered."""
        _h, _rho = self.cells(coarser)[0], np.zeros(self._shape(coarser))
        _wraps = self.edges == "repeats"
        _p = np.zeros((3, *_rho.shape))         # dipoles, in each nm^3
        for _body, _surface in self.coated:
            _near = np.full(_rho.shape, -np.inf)        # of a body that repeats, the nearest counts
            _charge, _dipole = np.zeros(_rho.shape), np.zeros(_p.shape) if _surface.dipole else None
            _area = np.zeros(_rho.shape)
            for _where, *_at in self._where(Grown(_body, _surface.thickness + 2 * _h), coarser):
                _d = _body.depth(*_at)
                _d = np.broadcast_to(_d, np.broadcast_shapes(*(np.shape(_a) for _a in _at if _a is not None)))
                _over = _d > _near[_where]
                _in = np.clip(0.5 + (_d + _surface.thickness) / _h, 0, 1) - np.clip(0.5 + _d / _h, 0, 1)
                _near[_where] = np.where(_over, _d, _near[_where])
                _charge[_where] = np.where(_over, _in, _charge[_where])
                _area[_where] = np.where(_over, np.clip(1 + _d / _h, 0, 1) - np.clip(_d / _h, 0, 1), _area[_where])
                if _surface.dipole:
                    _out = np.stack([-np.gradient(_d, axis=_axis) if _d.shape[_axis] > 1 else np.zeros_like(_d) for _axis in (2, 1, 0)])
                    _out *= _in / np.maximum(np.linalg.norm(_out, axis=0), 1e-9)
                    _dipole[(slice(None), *_where)] = np.where(_over, _out, _dipole[(slice(None), *_where)])
            _rho += _surface.per_nm2 * _surface.charge * _charge * _area.sum() / max(_charge.sum(), 1e-9) / _h      # so many for the area of the body itself
            if _surface.dipole:
                _p += _surface.per_nm2 * _surface.dipole * materials.DEBYE / _surface.thickness * _dipole
        for _axis, _q in zip((2, 1, 0), _p):    # - div of the dipoles: what leaves a cell comes into the next, so the sum is 0
            if _q.any():
                _face = (_q + np.roll(_q, 1, _axis)) / 2 / _h
                if not (_wraps and _axis):
                    _face[(slice(None),) * _axis + (0,)] = 0
                _rho += _face - np.roll(_face, -1, _axis)
        return _rho

    def solid(self, coarser=1.0):
        _all, _h = self.shares(coarser), self.cells(coarser)[0]
        _own = {_m: _m.of_holes() if self.of_holes else _m for _m in _all}
        _round = _own[self.background]
        _held = self.filling.count is None      # metals are at the level that the electrons come in at
        _mean = lambda _of: sum(_s * _of(_own[_m]) for _m, _s in _all.items())      # noqa: E731
        _bands = {_m: _round.band if _m.metal is not None else _own[_m].standing_in(_round) for _m in _all}
        _band = sum(_s * _bands[_m] for _m, _s in _all.items())
        _donors, _gates = self._surfaces(coarser) if self.coated else np.zeros(_band.shape), np.full(_band.shape, np.nan)
        _donors -= _donors.sum() * _all[self.background] / max(_all[self.background].sum(), 1e-9)      # the counterions that went away
        for _much, _body in self.doped:
            _donors += _much * (1.0 if _body is None else self.share(_body, coarser))
        if self.left_in is not None:
            _from = _all.get(self.left_in)
            if _from is None or not _from.sum() > 0:
                raise ValueError(f"the electrons are from {self.left_in.name}, and there is none of it")
            _donors += (-1 if self.of_holes else 1) * self.filling.count * _from / (_from.sum() * _h ** (2 if self.height is None else 3))
        _solid = np.zeros(_band.shape, bool)
        for _m, _s in _all.items():
            if _m.metal is not None:
                _in = _s > 0.5
                _solid |= _in
                _donors[_in] = 0.0
                if _held:                       # - U of an electron: its level is the work function below the vacuum there
                    _gates[_in] = -(self.filling.level * (-1 if self.of_holes else 1) + _m.metal)
        for _volts, _body in self.gates:
            _in = self.share(_body, coarser) > 0.5
            _gates[_in], _donors[_in] = _volts, 0.0
        if self.of_holes:
            _donors, _gates = -_donors, -_gates
        _band = np.where(_solid | np.isfinite(_gates), max(_bands.values()) + 4.0, _band)       # a wall to them
        _easy = _way = None
        if any(_m.along for _m in _own.values()):
            _easy, _way = np.zeros(_band.shape), np.zeros((3, *_band.shape))
            for _m, _body in self.parts:
                if not _own[_m].along:
                    continue
                if not hasattr(_body, "way"):
                    raise ValueError(f"{_m.name} is easier along a thread, and this body has no way that a thread goes: a pillar, a path or a rod has")
                for _where, *_at in self._where(_body, coarser):
                    _s = np.minimum(np.clip(0.5 + _body.depth(*_at) / _h, 0, 1), _all[_m][_where])
                    _more = _s * (1 / _own[_m].along - 1 / _own[_m].mass)
                    _over = _more > _easy[_where]
                    _t = _body.way(*np.broadcast_arrays(*_at))
                    _easy[_where] = np.where(_over, _more, _easy[_where])
                    _way[(slice(None), *_where)] = np.where(_over, _t, _way[(slice(None), *_where)])
        return Solid(_h, 1 / _mean(lambda _m: 1 / _m.mass), _band, sum(_s * (1e3 if _m.metal is not None and not _held else _m.permittivity) for _m, _s in _all.items()), _donors, _gates,
                     self.edges == "repeats", self.ground_at, _easy, _way)

    # ── solved ──

    def solving(self, before=None, coarser=(2.0, 1.0), cancelled=lambda: False):
        """Yields Electrons, rough ones first: on a coarser grid, then on its own; `before`: what a device much like it had."""
        _known = before is not None and before.solid.shape == self.solid().shape
        for _much in (coarser[-1:] if _known else coarser):
            if _much != coarser[-1] and min(_n for _n in self.solid(_much).shape if _n > 1) < 12:
                continue
            for before in electrons.solve(self.solid(_much), self.filling, before=before, threads=WORKERS, cancelled=cancelled,
                                          tolerance=1e-4 if _much == coarser[-1] else 3e-3):
                yield before
            if cancelled():
                return

    def solve(self):
        """The Electrons of it."""
        return electrons.finest(self.solving())

    def chances(self, found):
        """{name: how likely an electron is there}: in each material, and at each place that is watched."""
        _coarser = found.solid.step / self.cells()[0]
        return {**{_m.name: found.within(_s) for _m, _s in self.shares(_coarser).items()},
                **{_n: found.within(self.share(_b, _coarser)) for _n, _b in self.watched.items()}}


# ── the numbers that may be turned ──

@dataclass(frozen=True)
class Knob:
    default: object
    low: object = None
    high: object = None
    unit: str = ""
    label: str = ""
    step: object = None
    more: bool = False
    choices: tuple | None = None

    def param(self, name):
        _label = self.label or name.replace("_", " ").capitalize()
        _number = isinstance(self.default, (int, float)) and not isinstance(self.default, bool)
        _step = self.step if self.step is not None or not _number else 1 if isinstance(self.default, int) and isinstance(self.low, int) else 10 ** math.floor(math.log10((self.high - self.low) / 40))
        _whole = _number and isinstance(self.default, int) and _step == 1
        return param(self.default if _whole or not _number else float(self.default), low=self.low, high=self.high, step=_step, choices=self.choices,
                     label=f"{_label} ({self.unit})" if self.unit else _label, more=self.more)


def knob(default, low=None, high=None, unit="", label="", step=None, more=False, choices=None):
    """A default of a device's function that may be turned from low to high. A whole number between whole numbers goes by 1.
    more: folded away. choices: one of these."""
    if isinstance(default, (int, float)) and not isinstance(default, bool) and choices is None and (low is None or high is None):
        low, high = (0 if low is None else low), (max(4 * default, 1) if high is None else high)
    return Knob(default, low, high, unit, label, step, more, choices)


class Built:
    """A function that makes a Device, and what may be turned of it."""

    def __init__(self, make, begin=None, look="above"):
        self.make, self.begin, self.look = make, dict(begin or {}), look
        self.name, self.title = make.__name__, (inspect.getdoc(make) or make.__name__).strip().split("\n")[0].rstrip(".")
        self.knobs = {}
        for _n, _p in inspect.signature(make).parameters.items():
            if _p.default is _p.empty:
                raise TypeError(f"{self.name}: {_n} needs a default, as {_n}=knob(2, 0, 5)")
            self.knobs[_n] = _p.default if isinstance(_p.default, Knob) else knob(_p.default)

    def __call__(self, **turned):
        _made = self.make(**({_n: _k.default for _n, _k in self.knobs.items()} | turned))
        if not isinstance(_made, Device):
            raise TypeError(f"{self.name} has to return its Device")
        return _made

    def run(self, argv=None):
        """A window, or with --picture, --table or --over files and no window."""
        import sys

        from .workbench import workbench
        sys.exit(workbench(self).main(argv))


def device(make=None, *, begin=None, look="above"):
    """Says of a function that it makes a device. begin: {name: {knob: value}}, buttons that turn some knobs at once.
    look: where a window looks from at first, "above" or "side"."""
    return Built(make, begin, look) if make is not None else lambda _make: Built(_make, begin, look)


__all__ = ["Ball", "Body", "Built", "Device", "Knob", "Material", "Model", "Rod", "Swept", "Turned", "around", "box", "circle", "crescent", "device", "folded", "in_turn", "knob", "outline", "picture", "polygon", "ring", "rows"]
