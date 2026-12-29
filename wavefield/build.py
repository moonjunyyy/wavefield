"""What a script of the interface may say (tips.py runs it). Lengths are in µm, fields in V/µm.

    field(1.0)                                              # from above downward, far away
    tip = pillar(diameter=1, height=10, hollow=0.3, rim=0.05)
    for i, (x, y) in enumerate(rows(5, 1, 5)):
        put(tip if i % 2 else tip.but(height=5), x, y)

A shape of one's own is the line that goes round the axis, from the ground up to the axis:

    turned([(0.5, 0), (0.5, 8), (0.3, 10), (0, 9.6)], rim=0.05)
"""
import dataclasses
import math

import numpy as np
from m00nny_utils.util.words import say

from .interface import arc, line, tip
from .shapes import around, in_turn, rows

MOST = 150                                      # pillars


@dataclasses.dataclass(frozen=True)
class Material:
    """permittivity: against that of what is around, complex where it loses; None: a conductor."""
    name: str
    permittivity: complex = None


conductor = Material("conductor")


def dielectric(permittivity, loss=0.0):
    """By its relative permittivity; below 0, as of a metal in light, its interface can resonate."""
    _e = complex(permittivity, loss)
    if abs(_e) <= 1 and not loss:
        raise ValueError(say("a permittivity is above 1, or below -1", "유전율은 1보다 크거나 -1보다 작아야 합니다"))
    return Material(f"{permittivity:g}", _e)


@dataclasses.dataclass(frozen=True)
class Turned:
    """A shape that goes round its axis: the pieces of its line. rim: the least radius of curvature on it."""
    pieces: tuple
    rim: float

    @property
    def height(self):
        return max(_p.at(np.linspace(0, 1, 33))[1].max() for _p in self.pieces)

    @property
    def width(self):
        return 2 * max(_p.at(np.linspace(0, 1, 33))[0].max() for _p in self.pieces)


@dataclasses.dataclass(frozen=True)
class Recipe:
    """A pillar as pillar() was told, so that it can be told a little differently: tip.but(height=5)."""
    diameter: float
    height: float
    hollow: float
    rim: float

    def but(self, **changes):
        return pillar(**(dataclasses.asdict(self) | changes))

    @property
    def shape(self):
        return Turned(tuple(tip(self.diameter / 2, self.height, self.hollow, self.rim)), self.rim)


def pillar(diameter=1.0, height=10.0, hollow=0.3, rim=0.05):
    """A round pillar. hollow: how deep its top is (0 flat; to half the diameter part of a ball; more: a tube). rim: the radius of curvature
    of its edge. pillar(..).but(height=5) is the same, 5 high."""
    if min(diameter, height) <= 0:
        raise ValueError(say("a diameter and a height are above 0", "지름과 높이는 0보다 커야 합니다"))
    if not 0 < rim < diameter / 4:
        raise ValueError(say(f"rim is above 0 and below a quarter of the diameter ({diameter / 4:g})", f"rim 은 0보다 크고 지름의 1/4({diameter / 4:g})보다 작아야 합니다"))
    if not 0 <= hollow < 0.95 * height:
        raise ValueError(say("the hollow is deeper than the pillar is high", "파인 깊이가 기둥 높이보다 깊습니다"))
    return Recipe(float(diameter), float(height), float(hollow), float(rim))


def turned(points, rim=0.05):
    """The line through points (r, z) goes round the axis. It begins on the ground (z = 0) and ends on the axis (r = 0); each corner is
    rounded by `rim`, or by a third number of its own: (r, z, rim). Where two corners are too near for that, by less."""
    _p = [tuple(map(float, _v)) for _v in points]
    if len(_p) < 2 or any(len(_v) not in (2, 3) for _v in _p):
        raise ValueError(say("points are (r, z) or (r, z, rim), two or more", "점은 (r, z) 또는 (r, z, rim) 이고 둘 이상입니다"))
    if _p[0][1] != 0 or _p[0][0] <= 0 or _p[-1][0] != 0:
        raise ValueError(say("the line begins on the ground, z = 0, and ends on the axis, r = 0", "선은 바닥 z = 0 에서 시작해 축 r = 0 에서 끝나야 합니다"))
    if any(_v[0] <= 0 or _v[1] <= 0 for _v in _p[1:-1]) or _p[-1][1] <= 0 or rim <= 0:
        raise ValueError(say("between its ends the line stays above the ground and beside the axis", "양 끝 사이의 점은 바닥보다 위, 축보다 바깥에 있어야 합니다"))
    _rims = [_v[2] if len(_v) == 3 else rim for _v in _p]
    _z = [np.array(_v[:2]) for _v in _p]
    _z.append(_z[-2] * [-1, 1])                 # over the axis the line is its own mirror image
    _pieces, _from, _least = [], _z[0], math.inf
    for _i in range(1, len(_z) - 1):
        _a, _b, _c = _z[_i - 1], _z[_i], _z[_i + 1]
        _in, _out = _b - _a, _c - _b
        _l, _m = np.hypot(*_in), np.hypot(*_out)
        if min(_l, _m) < 1e-12:
            raise ValueError(say(f"point {_i + 1} is where the one before it is", f"{_i + 1}번째 점이 앞 점과 같습니다"))
        _in, _out = _in / _l, _out / _m
        _turn = math.atan2(_in[0] * _out[1] - _in[1] * _out[0], _in @ _out)
        if abs(abs(_turn) - math.pi) < 1e-6:
            raise ValueError(say(f"the line turns back on itself at point {_i + 1}", f"{_i + 1}번째 점에서 선이 되돌아갑니다"))
        if abs(_turn) < 1e-9:
            _pieces.append(line(_from, _b))
            _from = _b
            continue
        _cut = min(_rims[_i] * abs(math.tan(_turn / 2)), 0.49 * _l, 0.49 * _m)
        _round = _cut / abs(math.tan(_turn / 2))
        _least = min(_least, _round)
        _side = math.copysign(1.0, _turn)
        _start = _b - _cut * _in
        _centre = _start + _side * _round * np.array([-_in[1], _in[0]])
        _angle = math.atan2(*(_start - _centre)[::-1])
        _pieces.append(line(_from, _start))
        if _i == len(_z) - 2:                   # on the axis: half of it
            _centre[0] = 0.0
            _pieces.append(arc(_centre, _round, _angle, _angle + _turn / 2))
        else:
            _pieces.append(arc(_centre, _round, _angle, _angle + _turn))
        _from = _b + _cut * _out
    return Turned(tuple(_q for _q in _pieces if _q.length > 1e-12), min(_least, max(_q.length for _q in _pieces)))


class Script:
    """Runs a script and keeps what it put where: pillars [(where x + i y, Turned, Material)], applied V/µm."""

    def __init__(self, text, folder="."):
        self.pillars, self.applied = [], 1.0
        _names = {"np": np, "math": math, "pi": math.pi, "sin": math.sin, "cos": math.cos, "sqrt": math.sqrt, "pillar": pillar, "turned": turned, "conductor": conductor, "dielectric": dielectric,
                  "around": around, "rows": rows, "in_turn": in_turn, "put": self.put, "field": self.field, "__name__": "__script__", "folder": folder}
        try:
            exec(compile(text, SCRIPT, "exec"), _names)     # the user's own code, as if started with python
        except SyntaxError as _error:
            raise ValueError(say(f"line {_error.lineno}: {_error.msg}", f"{_error.lineno}번째 줄: 문법 오류 ({_error.msg})")) from None
        except Exception as _error:             # noqa: BLE001  whatever the script did is told with its line
            _at, _trace = None, _error.__traceback__
            while _trace:
                if _trace.tb_frame.f_code.co_filename == SCRIPT:
                    _at = _trace.tb_lineno
                _trace = _trace.tb_next
            _what = str(_error) if isinstance(_error, ValueError) else f"{type(_error).__name__}: {_error}"
            raise ValueError(say(f"line {_at}: ", f"{_at}번째 줄: ") + _what) from None

    def field(self, strength):
        """V/µm, from above downward, where it is far from everything."""
        self.applied = float(strength)

    def put(self, shape, x=0.0, y=0.0, material=conductor):
        """A shape on the ground at x, y."""
        if isinstance(shape, Recipe):
            shape = shape.shape
        if not isinstance(shape, Turned):
            raise ValueError(say("put takes a shape: pillar(..) or turned(..)", "put 에는 형상을 줍니다: pillar(..) 또는 turned(..)"))
        if not isinstance(material, Material):
            raise ValueError(say("a material is conductor or dielectric(..)", "재료는 conductor 또는 dielectric(..) 입니다"))
        if len(self.pillars) >= MOST:
            raise ValueError(say(f"{MOST} pillars at most", f"기둥은 {MOST}개까지입니다"))
        self.pillars.append((complex(float(x), float(y)), shape, material))


SCRIPT = "<script>"
