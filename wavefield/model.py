"""What is computed, from the settings of a shape, an arrangement or pillars: a solution at one frequency, its picture, a sweep. No window."""
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import cache
from multiprocessing import get_context

import numpy as np

from m00nny_utils.util.params import param
from m00nny_utils.util.words import say

from . import arrangement, curves
from .arrangement import ArrangementWave, Places
from .pillar import RaisedOutline, RoundPillar, hollow
from .shape import WALLS, ShapeWave
from .standing import StandingWave
from .vertical import Vertical

# how many processors a sweep or a picture may take: WAVEFIELD_WORKERS, or a quarter of them, so the machine stays usable
WORKERS = int(os.environ.get("WAVEFIELD_WORKERS", 0)) or max(1, (os.cpu_count() or 1) // 4)
POOL = ThreadPoolExecutor(WORKERS)


@cache
def _sweepers():
    """A frequency is many small steps. Free threads take them side by side; under the GIL only processes do."""
    if not getattr(sys, "_is_gil_enabled", lambda: True)():
        return POOL
    return ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn"))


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
    SWEEP = (96, 5)                             # how many frequencies at first, and how often steps are halved at peaks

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
            _order = _numbers(self.order, "sizes")
            _places, _sizes = (arrangement.lattice(self.columns, self.rows, _order, self.slant) if self.pattern == "lattice"
                               else arrangement.rings(self.sides, self.rings, _order, self.twist))
        _places = arrangement.disordered(_places, self.shift, self.turn, self.seed)
        _curve = self.curve()
        return _places, [_curve.scaled(self.size * _s / max(_sizes)) for _s in _sizes]


@dataclass(frozen=True)
class PillarSettings(ArrangementSettings):
    """The outline raised to a height and stood on a ground, many times. The unit of length is the distance between neighbours."""
    height: float = param(5.0, low=0.1, high=12.0, step=0.05, label="Height / spacing", help="Of the tallest")
    heights: str = param("1", label="Order of heights", help="Such as 1,2 (low, high, low, ..) or 1,2,3,4: the largest has the height above")
    hollow: float = param(0.0, low=0.0, high=2.0, step=0.05, label="Hollow of the top / radius", help="How deep; round pillars only")
    ground: str = param("zero", choices=WALLS, label="At the ground")
    tilt: float = param(0.0, low=0.0, high=80.0, step=1.0, label="Wave falls at (degrees from straight down)")
    cut: str = param("side", choices=("side", "above"), label="Picture")
    offset: float = param(0.0, low=-10.0, high=10.0, step=0.05, label="Cut beside the middle pillar by")
    level: float = param(5.0, low=0.0, high=14.0, step=0.05, label="Cut at height")
    size: float = param(0.15, low=0.01, high=0.49, step=0.005, label="Radius / spacing")
    direction: float = param(0.0, low=-180.0, high=180.0, step=1.0, label="Tilted toward (degrees)")
    stop: float = param(1.0, low=0.02, label="Sweep to", step=0.01)

    SWEEP = (64, 4)

    def relevant(self):
        _not = {"offset"} if self.cut == "above" else {"level"}
        if self.outline != "circle":
            _not.add("hollow")
        if self.tilt == 0:
            _not.add("direction")
        return [_n for _n in super().relevant() if _n not in _not]

    def problem(self):
        """(places, [(curve, height)] of each kind)."""
        _places, _curves = super().problem()
        if self.pattern == "file":
            _table = np.loadtxt(os.path.expanduser(self.places_file), delimiter=_delimiter(self.places_file), ndmin=2)
            _tall, _which = np.unique(_table[:, 4] if _table.shape[1] > 4 else np.ones(len(_table)), return_inverse=True)
        else:
            _order = _numbers(self.heights, "heights")
            _again, _tall = (arrangement.lattice(self.columns, self.rows, _order, self.slant) if self.pattern == "lattice"
                             else arrangement.rings(self.sides, self.rings, _order, self.twist))
            _which = _again.size
        _pairs, _kind = np.unique(np.stack([_places.size, _which], axis=1), axis=0, return_inverse=True)
        return Places(_places.position, _kind.ravel(), _places.turn), \
            [(_curves[_c], float(self.height * _tall[_h] / max(_tall))) for _c, _h in _pairs]


def _numbers(text, name):
    _order = tuple(float(_v) for _v in text.replace(" ", "").split(",") if _v)
    if not _order or min(_order) <= 0:
        raise ValueError(f"the order of {name} is positive numbers with commas between")
    return _order


def _delimiter(path):
    return "," if path.lower().endswith(".csv") else None


def solve(settings, frequency=None, problem=None, above=None, degree=8, pool=None, threads=1):
    """above: how high over the ground the picture reaches (pillars only)."""
    _places, _kinds = problem or settings.problem()
    _k = 2 * math.pi * (frequency or settings.frequency)
    _angle = math.radians(settings.direction)
    if not isinstance(settings, PillarSettings):
        return ArrangementWave(_places, [ShapeWave(_c, _k, settings.wall) for _c in _kinds], _angle)
    _tilt = math.radians(settings.tilt)
    _profiles = [hollow(_c.radius(), _h, settings.hollow * _c.radius()) if _c.round() else None for _c, _h in _kinds]
    _tops = [_h for _, _h in _kinds]
    _floors = [_f for _p in _profiles if _p for _, _f in _p] + _tops
    _vertical = Vertical(_k, _floors, settings.wall, settings.ground, corners=_tops, degree=degree,
                         above=max(2 * math.pi / _k / 4, (above or 0.0) - max(_tops)))
    _radii = np.array([_c.radius() for _c, _ in _kinds])[_places.size]
    _gap = np.abs(_places.position[:, None] - _places.position[None, :]) - _radii[:, None] - _radii[None, :]
    _gap = float(_gap[~np.eye(len(_places), dtype=bool)].min()) if len(_places) > 1 else None
    if _gap is not None and _gap <= 0:
        raise ValueError("the circles around two neighbours overlap: make the pillars thinner")
    # enough for the wave that falls, and for what so near a neighbour sends back
    _reach = _radii.max() / (_gap + 2 * _radii.max()) if _gap else 0.0
    _orders = max(math.ceil(_k * _radii.max() + 2.5 * (_k * _radii.max()) ** (1 / 3) + 1), math.ceil(-8 / math.log(_reach)) if _reach else 0)
    _common = (_k * math.cos(_tilt), _k * math.sin(_tilt), _orders, _gap)
    return StandingWave(_places, [
        RoundPillar(_vertical, _p, *_common) if _p else RaisedOutline(_vertical, _c, _h, *_common, pool=pool)
        for (_c, _h), _p in zip(_kinds, _profiles)], _angle, threads=threads)


def window(settings, wave):
    """The half width of the picture: as set for one shape, all of an arrangement and a margin."""
    if not isinstance(settings, ArrangementSettings):
        return settings.window
    return _width(settings, wave.places, getattr(wave, "tall", None))


def _width(settings, places, tall=None):
    _half = float(max(np.abs(places.position.real).max(), np.abs(places.position.imag).max())) + 0.5 + settings.window / 4
    if isinstance(settings, PillarSettings) and settings.cut == "side":
        _half = max(_half, ((tall or settings.height) + 0.5 + settings.window / 4) / 2)
    return _half


def solve_for_picture(settings, problem=None):
    """As solve, with room for the picture, and with every worker."""
    _problem = problem or settings.problem()
    if not isinstance(settings, PillarSettings):
        return solve(settings, problem=_problem)
    _tall = max(_h for _, _h in _problem[1])
    _wave = solve(settings, problem=_problem, pool=POOL, threads=WORKERS,
                  above=2 * _width(settings, _problem[0], _tall) if settings.cut == "side" else settings.level * 1.01)
    _wave.tall, _wave.problem = _tall, _problem
    return _wave


def picture(settings, wave, pixels=360):
    _half = window(settings, wave)
    _x = (np.arange(pixels) + 0.5) / pixels * 2 * _half - _half
    if not isinstance(settings, PillarSettings):
        return wave.field(_x, _x, threads=WORKERS)
    if settings.cut == "above":
        return wave.field((_x[None, :] + 1j * _x[:, None]).ravel(), [settings.level], threads=WORKERS).reshape(pixels, pixels)
    _z = wave.places.position
    _row = _z[np.argmin(np.abs(_z))].imag + settings.offset
    _ground = 0.03 * _half                                  # a strip of the ground under it
    return wave.field(_x + 1j * _row, np.minimum(_x + _half - _ground, wave.vertical.end), threads=WORKERS)


def signals(settings, wave):
    """The numbers a sweep follows, by name."""
    if isinstance(settings, PillarSettings):
        # not over the lone pillar's: that one has frequencies at which its tip stands in a still place of the wave
        _tips = wave.tips()
        return {say("strongest tip", "가장 센 끝"): _tips.max(), say("mean of the tips", "끝의 평균"): _tips.mean(), say("were they alone", "혼자일 때"): wave.alone().mean()}
    if isinstance(settings, ArrangementSettings):
        _gain = wave.gain()
        return {say("strongest (alone = 1)", "가장 센 벽 (혼자 = 1)"): _gain.max(), say("mean", "평균"): _gain.mean()}
    _shape, _met = wave._own(0, wave.met[0])
    _unit = _shape.k if settings.wall == "zero" else 1.0  # the slope or the size of the plane wave itself
    return {say("hottest point of the wall", "벽에서 가장 센 곳"): np.abs(_shape.trace @ _met).max() / _unit,
            say("mean of the wall", "벽의 평균"): _shape.response(_met) / _unit}


def _one(settings, frequency, problem):
    return signals(settings, solve(settings, frequency, problem))


def sweep(settings, count=None, rounds=None, problem=None):
    """(frequencies, {name: values}), closer together where a peak is."""
    for _all in sweeping(settings, count, rounds, problem=problem):
        pass
    return _all


def sweeping(settings, count=None, rounds=None, cancelled=lambda: False, problem=None):
    """Yields (frequencies, {name: values}), each time all there are; each round halves the steps beside the peaks."""
    if not settings.stop > settings.start:
        raise ValueError("the sweep ends before it starts")
    count, rounds = count or settings.SWEEP[0], settings.SWEEP[1] if rounds is None else rounds
    _problem = problem or settings.problem()
    _known = {}

    def table():
        _f = np.array(sorted(_known))
        return _f, {_name: np.array([_known[_v][_name] for _v in _f]) for _name in _known[_f[0]]}

    # the first round is itself in parts, far apart at first: one frequency may take seconds, and a rough curve is better than none
    _all = np.linspace(settings.start, settings.stop, count)
    _parts = [_all[::8], _all[4::8], _all[2::4], _all[1::2]]
    for _round in range(rounds + len(_parts)):
        _new = _parts[_round] if _round < len(_parts) else _new
        _jobs = {_sweepers().submit(_one, settings, float(_v), _problem): float(_v) for _v in _new}
        for _job in as_completed(_jobs):
            if cancelled():
                for _other in _jobs:
                    _other.cancel()
                return
            _known[_jobs[_job]] = _job.result()
        _f, _curves = table()
        yield _f, _curves
        if _round < len(_parts) - 1:
            continue
        _add = set()
        for _y in _curves.values():
            for _i in np.flatnonzero((_y[1:-1] > _y[:-2]) & (_y[1:-1] >= _y[2:])) + 1:
                _side = max(_y[_i] - _y[_i - 1], _y[_i] - _y[_i + 1])
                if _side > 0.01 * _y[_i]:
                    _add |= {(_f[_i] + _f[_i - 1]) / 2, (_f[_i] + _f[_i + 1]) / 2}
        if not _add:
            break
        _new = sorted(_add)


def report(settings, wave):
    """One line: what was solved, and how far off it may be."""
    if isinstance(settings, PillarSettings):
        _tips = wave.tips()
        _left = wave.how.left if wave.how else 0
        _line = say(f"{len(wave.places)} pillar(s), {wave.vertical.count} nodes of height, {len(wave.m)} orders, "
                    f"{wave.kept} modes between them. Wave at the tips: {_tips.min():.3g} to {_tips.max():.3g} (it falls with 1). Left over: {_left:.0e}",
                    f"기둥 {len(wave.places)}개, 높이 마디 {wave.vertical.count}, 각도 성분 {len(wave.m)}, 오가는 모드 {wave.kept}. "
                    f"끝의 파동 {_tips.min():.3g} ~ {_tips.max():.3g} (내려오는 것이 1). 남은 것: {_left:.0e}")
        _problem = getattr(wave, "problem", None) or settings.problem()
        if all(_c.round() for _c, _ in _problem[1]):        # quick enough to do again with coarser elements
            _off = np.abs(solve(settings, problem=_problem, degree=6).tips() / _tips - 1).max()
            _line += say(f", coarser elements change the tips by {_off:.0e}", f", 요소를 성기게 하면 끝이 {_off:.0e} 달라짐")
        return _line
    _all, _off = wave.cross_section()
    _off = max(_off, *(_s.error for _s in wave.shapes))
    return say(f"{len(wave.places)} shape(s), {wave.shapes[0].nodes} nodes, {len(wave.m)} orders. Scatters over a width of {_all:.4g}. Unbalanced: {_off:.1e}",
               f"벽 {len(wave.places)}개, 마디 {wave.shapes[0].nodes}, 각도 성분 {len(wave.m)}. 산란 폭 {_all:.4g}. Unbalanced(수지 어긋남): {_off:.1e}")
