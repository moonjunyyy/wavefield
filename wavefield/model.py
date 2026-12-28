"""What the two programs compute, from their settings: a solution at one frequency, its picture, a sweep. No window."""
import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from m00nny_utils.util.params import param

from . import arrangement, curves
from .arrangement import ArrangementWave
from .shape import WALLS, ShapeWave

# how many processors a sweep or a picture may take: WAVEFIELD_WORKERS, or a quarter of them, so the machine stays usable
POOL = ThreadPoolExecutor(int(os.environ.get("WAVEFIELD_WORKERS", 0)) or max(1, (os.cpu_count() or 1) // 4))


@dataclass(frozen=True)
class ShapeSettings:
    """One outline. The unit of length is the radius of the circle that has the same length of skin."""
    outline: str = param("circle", choices=("circle", "polygon", "folded", "crescent", "file"), label="Outline")
    file: str = param("", label="Outline file", help="A text file of x, y a line; the outline closes by itself")
    parts: int = param(4, low=2, high=12, step=1, label="Sides or arms")
    thickness: float = param(0.35, low=0.05, high=0.9, step=0.01, label="Arm thickness")
    opened: float = param(0.0, low=0.0, high=1.0, step=0.01, label="Unfolded", help="0: folded into arms, 1: a circle")
    depth: float = param(0.5, low=0.0, high=0.9, step=0.01, label="Depth of the hollow")
    wall: str = param("zero", choices=WALLS, label="At the wall", help="zero: the wave is 0. free: its slope is 0")
    frequency: float = param(0.4, low=0.02, high=2.0, step=0.001, label="Radius / wavelength")
    direction: float = param(0.0, low=-180.0, high=180.0, step=1.0, label="Wave goes toward (degrees)")
    start: float = param(0.05, low=0.01, label="Sweep from", step=0.01)
    stop: float = param(1.2, low=0.02, label="Sweep to", step=0.01)
    window: float = param(4.0, low=1.0, high=20.0, step=0.1, label="Half width of the picture")
    magnitude: bool = param(False, label="Show the size, not the phase")
    moving: bool = param(True, label="Moving")

    OUTLINE_NEEDS = {"circle": (), "polygon": ("parts",), "folded": ("parts", "thickness", "opened"),
                     "crescent": ("depth",), "file": ("file",)}
    AXIS = "Radius / wavelength"

    def relevant(self):
        """The names of the settings that count for the present choice."""
        _all = {_n for _needs in self.OUTLINE_NEEDS.values() for _n in _needs}
        return [_n for _n in self.__dataclass_fields__ if _n not in _all or _n in self.OUTLINE_NEEDS[self.outline]]

    def curve(self):
        if self.outline == "file":
            if not self.file:
                raise ValueError("name an outline file")
            _curve = curves.from_points(np.loadtxt(os.path.expanduser(self.file), delimiter=_delimiter(self.file), ndmin=2)[:, :2])
        else:
            _curve = {"circle": lambda: curves.circle(),
                      "polygon": lambda: curves.polygon(self.parts),
                      "folded": lambda: curves.folded(self.parts, self.thickness, self.opened),
                      "crescent": lambda: curves.crescent(self.depth)}[self.outline]()
        return _curve.scaled(2 * math.pi / _curve.perimeter())

    def problem(self):
        """(places, the curve of each size): what a frequency is then solved for."""
        return arrangement.from_table([[0.0, 0.0]])[0], [self.curve()]


@dataclass(frozen=True)
class ArrangementSettings(ShapeSettings):
    """Many of the outline. The unit of length is the distance between neighbours."""
    pattern: str = param("lattice", choices=("lattice", "rings", "file"), label="Arrangement")
    places_file: str = param("", label="Places file", help="A text file of x, y[, size[, angle in degrees]] a line")
    columns: int = param(6, low=1, high=20, step=1, label="Columns")
    rows: int = param(6, low=1, high=20, step=1, label="Rows")
    slant: float = param(90.0, low=30.0, high=90.0, step=1.0, label="Angle of the lattice", help="90: square, 60: triangular")
    sides: int = param(8, low=2, high=24, step=1, label="Corners of a ring")
    rings: int = param(1, low=1, high=6, step=1, label="Rings")
    twist: float = param(0.0, low=0.0, high=90.0, step=1.0, label="Each ring turned by (degrees)")
    order: str = param("1", label="Order of sizes", help="Such as 1,2 or 1,2,3,4 or 2,3,5,7: the largest has the size below")
    size: float = param(0.25, low=0.01, high=0.49, step=0.005, label="Radius / spacing")
    shift: float = param(0.0, low=0.0, high=0.2, step=0.005, label="Error of position")
    turn: float = param(0.0, low=0.0, high=180.0, step=1.0, label="Error of angle (degrees)")
    seed: int = param(0, low=0, high=999, step=1, label="Draw of the errors")
    frequency: float = param(0.65, low=0.02, high=2.0, step=0.0001, label="Spacing / wavelength")
    direction: float = param(90.0, low=-180.0, high=180.0, step=1.0, label="Wave goes toward (degrees)")
    start: float = param(0.2, low=0.01, label="Sweep from", step=0.01)
    stop: float = param(1.3, low=0.02, label="Sweep to", step=0.01)

    PATTERN_NEEDS = {"lattice": ("columns", "rows", "slant", "order"), "rings": ("sides", "rings", "twist", "order"),
                     "file": ("places_file",)}
    AXIS = "Spacing / wavelength"

    def relevant(self):
        _all = {_n for _needs in self.PATTERN_NEEDS.values() for _n in _needs}
        return [_n for _n in super().relevant() if _n not in _all or _n in self.PATTERN_NEEDS[self.pattern]]

    def problem(self):
        if self.pattern == "file":
            if not self.places_file:
                raise ValueError("name a places file")
            _places, _sizes = arrangement.from_table(
                np.loadtxt(os.path.expanduser(self.places_file), delimiter=_delimiter(self.places_file), ndmin=2))
        else:
            _order = tuple(float(_v) for _v in self.order.replace(" ", "").split(",") if _v)
            if not _order or min(_order) <= 0:
                raise ValueError("the order of sizes is positive numbers with commas between")
            _places, _sizes = (arrangement.lattice(self.columns, self.rows, _order, self.slant) if self.pattern == "lattice"
                               else arrangement.rings(self.sides, self.rings, _order, self.twist))
        _places = arrangement.disordered(_places, self.shift, self.turn, self.seed)
        _curve = self.curve()
        return _places, [_curve.scaled(self.size * _s / max(_sizes)) for _s in _sizes]


def _delimiter(path):
    return "," if path.lower().endswith(".csv") else None


def solve(settings, frequency=None, problem=None):
    _places, _curves = problem or settings.problem()
    _k = 2 * math.pi * (frequency or settings.frequency)
    return ArrangementWave(_places, [ShapeWave(_c, _k, settings.wall) for _c in _curves], math.radians(settings.direction))


def window(settings, wave):
    """The half width of the picture: as set for one shape, all of an arrangement and a margin."""
    if not isinstance(settings, ArrangementSettings):
        return settings.window
    return float(max(np.abs(wave.places.position.real).max(), np.abs(wave.places.position.imag).max())) \
        + 0.5 + settings.window / 4


def picture(settings, wave, pixels=360):
    _half = window(settings, wave)
    _x = (np.arange(pixels) + 0.5) / pixels * 2 * _half - _half
    return wave.field(_x, _x, pool=POOL)


def signals(settings, wave):
    """The numbers a sweep follows, by name."""
    if isinstance(settings, ArrangementSettings):
        _gain = wave.gain()
        return {"strongest (alone = 1)": _gain.max(), "mean": _gain.mean()}
    _shape, _met = wave._own(0, wave.met[0])
    _unit = _shape.k if settings.wall == "zero" else 1.0  # the slope or the size of the plane wave itself
    return {"hottest point of the wall": np.abs(_shape.trace @ _met).max() / _unit,
            "mean of the wall": _shape.response(_met) / _unit}


def sweep(settings, count=96, rounds=5, cancelled=lambda: False, progress=None):
    """(frequencies, {name: values}), closer together where a peak is: each round halves the steps beside the peaks."""
    if not settings.stop > settings.start:
        raise ValueError("the sweep ends before it starts")
    _problem = settings.problem()
    _known = {}

    def one(frequency):
        if not cancelled():
            _known[frequency] = signals(settings, solve(settings, frequency, _problem))

    def table():
        _f = np.array(sorted(_known))
        return _f, {_name: np.array([_known[_v][_name] for _v in _f]) for _name in _known[_f[0]]}

    _new = np.linspace(settings.start, settings.stop, count)
    for _ in range(rounds + 1):
        list(POOL.map(one, [float(_v) for _v in _new]))
        if cancelled():
            return None
        _f, _curves = table()
        if progress:
            progress(_f, _curves)
        _add = set()
        for _y in _curves.values():
            for _i in np.flatnonzero((_y[1:-1] > _y[:-2]) & (_y[1:-1] >= _y[2:])) + 1:
                _side = max(_y[_i] - _y[_i - 1], _y[_i] - _y[_i + 1])
                if _side > 0.01 * _y[_i]:
                    _add |= {(_f[_i] + _f[_i - 1]) / 2, (_f[_i] + _f[_i + 1]) / 2}
        if not _add:
            break
        _new = sorted(_add)
    return _f, _curves


def report(wave):
    """One line: what was solved, and how far it is from giving back all that came in."""
    _all, _off = wave.cross_section()
    return (f"{len(wave.places)} shape(s), {wave.shapes[0].nodes} nodes, {len(wave.m)} orders. "
            f"Scatters over a width of {_all:.4g}. Unbalanced: {max(_off, *(_s.error for _s in wave.shapes)):.1e}")
