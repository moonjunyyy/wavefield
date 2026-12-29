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
from dataclasses import dataclass

import numpy as np
from m00nny_utils.util.params import param

from . import electrons
from .bodies import Body, Model, Swept, Turned
from .electrons import Filling, Solid
from .shapes import WORKERS, Shape, around, box, circle, crescent, folded, in_turn, outline, picture, polygon, ring, rows


@dataclass(frozen=True)
class Material:
    """mass: of an electron in it, in its own mass. permittivity: relative. band: eV, the lowest energy an electron can have in it."""
    name: str
    mass: float = 1.0
    permittivity: float = 1.0
    band: float = 0.0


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
        self.left_in = None

    # ── what it is made of ──

    def material(self, name, mass=1.0, permittivity=1.0, band=0.0):
        if mass <= 0 or permittivity <= 0:
            raise ValueError(f"{name}: a mass and a permittivity are above 0")
        self.materials[name] = Material(name, float(mass), float(permittivity), float(band))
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

    def put(self, material, shape, at=(0, 0), height=None, base=0.0, hollow=0.0, twist=0.0, narrow=1.0, lean=(0, 0)):
        """What is put later is there in place of what was. height None: up to the top. hollow: how much lower the top is in its middle.
        twist: degrees that the top is turned against the foot; narrow: its size, the foot's being 1; lean: how far it is moved, x and y.
        shape: also a body, as sweep(), turn() and model() make them."""
        _more = {"hollow": float(hollow), "twist": float(twist), "lean": (float(lean[0]), float(lean[1]))}
        _more = {_k: _v for _k, _v in _more.items() if np.any(_v)} | ({"narrow": float(narrow)} if narrow != 1 else {})
        self.parts.append((material, self._body(shape, at, height, base, **_more)))

    def sweep(self, material, shape, path, twist=0.0, narrow=1.0, smooth=True, closed=False):
        """A shape carried along a path of (x, y, z), across it everywhere. smooth: a curve through the places, else straight from one to
        the next. closed: back to where it began. twist and narrow: over the whole way."""
        self.put(material, Swept(shape, path, twist, narrow, smooth, closed))

    def turn(self, material, shape, at=(0, 0), base=0.0, degrees=360.0, start=0.0):
        """A shape turned about an upright axis, as on a lathe: its x is how far from the axis, its y how high over the base."""
        self.put(material, Turned(shape, at, base, degrees, start))

    def model(self, material, path, width, at=(0, 0), base=0.0, turn=0.0):
        """A body from an STL or an OBJ, so many nm wide."""
        self.put(material, Model(path, width, at, base, turn))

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
        self.left_in = donors
        self.filling = Filling(None if count is None else float(count), float(level), float(temperature), bool(push), precision == "single")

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

    def share(self, body, coarser=1.0):
        """[nz][ny][nx]: how much of each cell lies in it."""
        _h, _x, _y, _z = self.cells(coarser)
        _at = np.ix_(_z if _z is not None else [0.0], _y, _x)
        _off = [(0, 0)] if self.edges == "closed" else [(_i, _j) for _i in (-1, 0, 1) for _j in (-1, 0, 1)]
        _depth = np.full(np.broadcast_shapes(*(_a.shape for _a in _at)), -np.inf)
        for _i, _j in _off:
            _depth = np.maximum(_depth, body.depth(_at[2] - _i * self.width, _at[1] - _j * self.deep, None if _z is None else _at[0]))
        return np.clip(0.5 + _depth / _h, 0.0, 1.0)

    def shares(self, coarser=1.0):
        """{material: how much of each cell it is}"""
        if self.background is None:
            raise ValueError("what the device is filled with is missing: d.fill(material)")
        _shape = tuple(1 if _a is None else len(_a) for _a in self.cells(coarser)[:0:-1])
        _all = {self.background: np.ones(_shape)}
        for _material, _body in self.parts:
            _s = self.share(_body, coarser)
            _all = {_m: _v * (1 - _s) for _m, _v in _all.items()}
            _all[_material] = _all.get(_material, 0) + _s
        return _all

    def solid(self, coarser=1.0):
        _all = self.shares(coarser)
        _mean = lambda _of: sum(_s * _of(_m) for _m, _s in _all.items())    # noqa: E731
        _band, _donors, _gates = _mean(lambda _m: _m.band), np.zeros(next(iter(_all.values())).shape), np.full(next(iter(_all.values())).shape, np.nan)
        for _much, _body in self.doped:
            _donors += _much * (1.0 if _body is None else self.share(_body, coarser))
        if self.left_in is not None:
            _from = _all.get(self.left_in)
            if _from is None or not _from.sum() > 0:
                raise ValueError(f"the electrons are from {self.left_in.name}, and there is none of it")
            _h = self.cells(coarser)[0]
            _donors += self.filling.count * _from / (_from.sum() * _h ** (2 if self.height is None else 3))
        for _volts, _body in self.gates:
            _in = self.share(_body, coarser) > 0.5
            _gates[_in], _donors[_in] = _volts, 0.0
        _band = np.where(np.isfinite(_gates), max(_m.band for _m in _all) + 4.0, _band)      # a wall to them
        return Solid(self.cells(coarser)[0], 1 / _mean(lambda _m: 1 / _m.mass), _band, _mean(lambda _m: _m.permittivity), _donors, _gates,
                     self.edges == "repeats", self.ground_at)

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


__all__ = ["Body", "Built", "Device", "Knob", "Material", "Model", "Swept", "Turned", "around", "box", "circle", "crescent", "device", "folded", "in_turn", "knob", "outline", "picture", "polygon", "ring", "rows"]
