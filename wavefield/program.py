"""The program: the wave as a simulator (m00nny_utils.simulator): its scenes, what is shown of it, the sweep under it."""
import dataclasses
import os
import re
import sys

import numpy as np
from m00nny_utils.simulator import program
from m00nny_utils.simulator.program import Example, Simulator, Tool, View, of
from m00nny_utils.util.params import param
from m00nny_utils.util.words import say

from . import glyphs, model
from .arrangement import Places
from .model import ArrangementSettings, PillarSettings, ShapeSettings
from .scene import Scene

_FLAT = "frequency 0.65\ndirection 90\n"
_HIGH = "standing yes\nsize 0.15\ncolumns 5\nrows 1\nfrequency 0.5\ndirection 0\nstop 1.0\n"
EXAMPLES = {_k: Example(_n, _t, glyphs.example(_k)) for _k, _n, _t in (
    ("circle", say("circle", "원"), "pattern none\nwall circle at 0 0 size 2\nfrequency 0.4\ndirection 0\n"),
    ("folded", say("folds", "주름"), "pattern one\noutline folded\nopened 0.1\nfrequency 0.4\ndirection 0\n"),
    ("crescent", say("hollow", "오목"), "pattern one\noutline crescent\nfrequency 0.8\ndirection 180\n"),
    ("lattice", say("lattice", "격자"), "pattern lattice\n" + _FLAT),
    ("sizes", say("sizes", "굵기 순서"), "pattern lattice\norder 1,2,3,4\nsize 0.35\n" + _FLAT),
    ("octagon", say("octagon", "팔각"), "pattern rings\nsides 8\norder 1,2,3,4\nsize 0.35\n" + _FLAT),
    ("pillars", say("pillars", "기둥"), "pattern lattice\n" + _HIGH),
    ("steps", say("low, high", "높낮이"), "pattern lattice\nheights 1,2\nhollow 0.5\n" + _HIGH),
    ("own", say("mine", "내 것"), ""))}
VIEWS = {"wave": View(say("wave", "파동"), say("The wave (what is sent in: 1)", "파동 (보낸 것이 1)"), say("trough", "골"), "", say("crest", "마루"), False, glyphs.show("wave")),
         "strength": View(say("strength", "세기"), say("Size of the wave (what is sent in: 1)", "파동의 크기 (보낸 것이 1)"), say("still", "잔잔"), "", say("strong", "셈"), True, glyphs.show("strength"))}
TOOLS = {_k: Simulator.TOOLS[_k] for _k in ("circle", "box", "line", "erase")} | {"toward": Tool(say("wave", "파동 방향"), glyphs.tool("toward"))}
TOOLS["erase"] = TOOLS.pop("erase")             # the last
_KOREAN = {"outline": "윤곽", "outline_file": "윤곽 파일", "parts": "변이나 팔의 수", "thickness": "팔 두께", "opened": "펴진 정도", "depth": "파인 깊이", "start": "훑기 시작",
           "stop": "훑기 끝", "window": "그림 여백", "moving": "움직이기", "places_file": "자리 파일", "columns": "열", "rows": "행", "slant": "격자 각도", "sides": "고리의 꼭짓점",
           "rings": "고리 수", "twist": "고리마다 비틀기 (도)", "order": "굵기 순서", "size": "반지름 / 간격", "shift": "자리 오차", "turn": "각도 오차 (도)", "seed": "오차의 난수",
           "height": "높이 / 간격", "heights": "높이 순서", "hollow": "윗면 깊이 / 반지름", "ground": "바닥에서", "tilt": "기울어 내려옴 (도)", "cut": "자른 면", "offset": "옆으로 옮겨 자르기",
           "level": "자르는 높이"}


GROUPS = {
    "begin": (say("Begin", "시작"), say("Take an example, then change it below.", "예를 하나 고른 뒤 아래 단계에서 바꿉니다.")),
    "shape": (say("1  Shape", "1  형상"), say("The outline of a wall, and its height if it stands on a ground.", "벽의 윤곽, 바닥에 세우면 높이까지.")),
    "place": (say("2  Arrangement", "2  배치"), say("What stands beside what is placed by hand. A distance of 1 is as long as is said here.", "손으로 놓은 것 말고 늘어놓을 것. 그림의 1 이 얼마인지도 여기서 정합니다.")),
    "wall": (say("3  At the wall", "3  벽 조건"), say("What the wave does at an ideal wall.", "이상적인 벽에서 파동이 어떻게 되는지.")),
    "applied": (say("4  The wave sent in", "4  보내는 파동"), say("A plane wave of size 1. No field is put on: for that, start the program of the interface (python -m wavefield).", "크기 1 인 평면파를 보냅니다. 전계를 거는 것이 아닙니다. 그것은 계면 프로그램(python -m wavefield)입니다.")),
    "result": (say("5  Result", "5  결과"), say("Which cut is seen, and over what the curve sweeps.", "어느 면을 볼지, 곡선이 어디를 훑을지.")),
    "scene": (say("Place by hand", "손으로 놓기"), say("A drag on the picture puts a wall; the text has every line of it.", "그림 위를 끌면 벽이 놓입니다. 글에는 모든 설정이 한 줄씩 있습니다."))}
_GROUP = {_n: _g for _g, _all in {
    "shape": "outline outline_file parts thickness opened depth height heights hollow order size", "place": "columns rows slant sides rings twist places_file shift turn seed",
    "wall": "ground", "applied": "tilt", "result": "cut offset level start window moving"}.items() for _n in _all.split()}


def _own(name, field=None, **more):
    """A setting of the pillars, which have all of them, folded away."""
    _p = next(_p for _p in program.describe(PillarSettings) if _p.name == (field or name))
    return of(PillarSettings, field or name, **{"group": _GROUP[name], "label": say(_p.label, _KOREAN.get(name, _p.label))} | more)


@dataclasses.dataclass
class ProgramSettings:
    example: str = program.begin_with(EXAMPLES)
    show: str = program.look_at(VIEWS)
    frequency: float = of(PillarSettings, "frequency", group="applied", glyph=glyphs.frequency, label=say("Length 1 / wavelength", "길이 1 / 파장"))
    direction: float = of(PillarSettings, "direction", group="applied", unit="°", glyph=glyphs.toward, label=say("Wave goes toward ", "파동이 가는 쪽"))
    wall: str = of(PillarSettings, "wall", tiles=True, group="wall", glyph=glyphs.wall, names=[say("held at 0", "0 으로 고정"), say("free", "자유")], label=say("At the wall", "벽에서"))
    file: bool = program.file()
    tool: str = program.draw_with(TOOLS)
    scene: str = program.scene()
    pattern: str = param("none", choices=("none", "one", "lattice", "rings", "file"), group="place", label=say("Arrangement", "배치"),
                         names=[say("only what is placed", "놓은 것만"), say("one", "하나"), say("lattice", "격자"), say("rings", "고리"), say("file", "파일")],
                         help="What stands there beside what the scene places")
    standing: bool = param(False, group="shape", label=say("Of finite height, on a ground", "높이가 있고 바닥에 섬"))
    spacing: float = param(5.0, low=0.001, high=1e6, log=True, unit="µm", group="place", label=say("A distance of 1 in the picture is", "그림의 1 (이웃 간격)"), help="The equation has no size of its own; this is what the ruler and the wavelength are told in")
    columns: int = _own("columns")
    rows: int = _own("rows")
    slant: float = _own("slant")
    sides: int = _own("sides")
    rings: int = _own("rings")
    twist: float = _own("twist")
    places_file: str = _own("places_file")
    outline: str = _own("outline")
    outline_file: str = _own("outline_file", "file")
    parts: int = _own("parts")
    thickness: float = _own("thickness")
    opened: float = _own("opened")
    depth: float = _own("depth")
    size: float = of(ArrangementSettings, "size", group="shape", label=say("Radius / spacing", "반지름 / 간격"))
    order: str = _own("order")
    height: float = _own("height")
    heights: str = _own("heights")
    hollow: float = _own("hollow")
    ground: str = _own("ground")
    tilt: float = _own("tilt")
    cut: str = _own("cut")
    offset: float = _own("offset")
    level: float = _own("level")
    shift: float = _own("shift")
    turn: float = _own("turn")
    seed: int = _own("seed")
    start: float = _own("start")
    stop: float = of(ArrangementSettings, "stop", group="result", label=say("Sweep to", "훑기 끝"))
    window: float = _own("window")
    moving: bool = _own("moving")


@dataclasses.dataclass
class Met:
    """A wave, and the settings of what it was solved for."""
    wave: object
    kind: ShapeSettings


OLD = {"shape": (ShapeSettings, ("--pattern", "one")), "arrangement": (ArrangementSettings, ()), "pillars": (PillarSettings, ("--standing",))}


class Wavefield(Simulator):
    NAME, TITLE = "wavefield", say("A wave around walls", "벽 둘레의 파동")
    DESCRIPTION = "Solves (laplacian + k^2) psi = 0 around walls. A first word shape, arrangement or pillars takes the settings such a program begins with."
    X_LABEL, Y_LABEL = say("Length 1 / wavelength", "길이 1 / 파장"), say("Wall signal", "벽의 신호")
    EXAMPLES, VIEWS, TOOLS, GROUPS, FIRST = EXAMPLES, VIEWS, TOOLS, GROUPS, "circle"
    Settings, Scene = ProgramSettings, Scene
    LOOKS = Simulator.LOOKS | {"moving", "spacing"}        # change how it is shown, not what is solved
    RESET = frozenset(ProgramSettings.__dataclass_fields__) - LOOKS - {"example", "scene", "file", "tool"}
    UNTRACED = frozenset({"frequency", "window", "cut", "offset", "level"})
    TURN = 2.0
    ERRORS = (*Simulator.ERRORS, np.linalg.LinAlgError)

    def main(self, argv=None):
        _words = list(sys.argv[1:] if argv is None else argv)
        if _words and _words[0] in OLD:         # as the three programs were called before they were one
            _class, _more = OLD[_words[0]]
            _begin = [_w for _p in program.describe(_class) if _p.name in ProgramSettings.__dataclass_fields__ and _p.type is not bool and _p.default != ""
                      for _w in ("--" + _p.name.replace("_", "-"), f"{_p.default}") if _p.name not in ("scene", "file")]
            _begin = [f"{_a}={_b}" for _a, _b in zip(_begin[::2], _begin[1::2])]
            _words = [*_begin, *_more, *("--outline-file" if _w == "--file" else _w for _w in _words[1:])]
        _words = [_n for _w in _words for _n in {"--sweep": ("--table",), "--magnitude": ("--show", "strength")}.get(_w, (_w,))]
        return super().main(_words)

    # ── what stands there ──

    @staticmethod
    def kind(settings, scene):
        """The settings of the shape, the arrangement or the pillars that these are."""
        _class = PillarSettings if settings.standing else ShapeSettings if settings.pattern == "one" and not scene.items else ArrangementSettings
        _all = {_f: getattr(settings, "outline_file" if _f == "file" else _f) for _f in _class.__dataclass_fields__ if hasattr(settings, _f)}
        if _all.get("pattern") in ("none", "one"):
            _all["pattern"] = "lattice"
        return _class(**_all)

    def problem(self, settings, scene):
        """(those settings, (places, what stands at them)): the pattern, and what the scene places beside it."""
        _kind = self.kind(settings, scene)
        _places, _kinds = None, []
        if settings.pattern == "one" and settings.standing:
            _places, _kinds = dataclasses.replace(_kind, columns=1, rows=1).problem()
        elif settings.pattern != "none":
            _places, _kinds = (_kind if settings.pattern != "one" else ShapeSettings(**{_f: getattr(_kind, _f) for _f in ShapeSettings.__dataclass_fields__})).problem()
        _walls = scene.walls()
        if _places is None and not _walls:
            raise ValueError(say("nothing stands here yet: draw on the picture, or take an example", "아직 놓인 것이 없습니다. 그림 위에 그리거나 예를 고르세요"))
        _known, _kinds, _which = {}, list(_kinds), []
        for _, _, _curve, _height in _walls:
            _key = id(_curve), _height
            if _key not in _known:
                _known[_key] = len(_kinds)
                _kinds.append((_curve, float(_height or settings.height)) if settings.standing else _curve)
            _which.append(_known[_key])
        _at, _turn = np.array([_w[0] for _w in _walls], complex), np.array([_w[1] for _w in _walls], float)
        if _places is not None:
            _at, _turn, _which = np.append(_places.position, _at), np.append(_places.turn, _turn), [*_places.size, *_which]
        return _kind, (Places(_at, np.array(_which, int), _turn), _kinds)

    # ── what is computed ──

    def play(self, settings, scene, before):
        _kind, _problem = self.problem(settings, scene)
        yield Met(model.solve_for_picture(_kind, _problem), _kind), 0.0

    def trace(self, settings, scene, cancelled):
        _kind, _problem = self.problem(settings, scene)
        for _f, _curves in model.sweeping(_kind, cancelled=cancelled, problem=_problem):
            yield [(_f, _y, _name) for _name, _y in _curves.items()]

    # ── what is shown ──

    def fineness(self, settings):
        return 120, 360                         # a rough picture at once, then the fine one

    def picture(self, state, settings, fine):
        return model.picture(state.kind, state.wave, fine)

    def span(self, state, settings):
        _half = model.window(state.kind, state.wave)
        if self._side(state):
            _ground = 0.03 * _half
            return -_half, _half, -_ground, 2 * _half - _ground
        return -_half, _half, -_half, _half

    @staticmethod
    def _side(state):
        return state is not None and isinstance(state.kind, PillarSettings) and state.kind.cut == "side"

    def unit(self, state, settings):
        return "µm", settings.spacing

    def report(self, state, settings):
        _long = settings.spacing / settings.frequency
        return say(f"Wavelength {_long:.4g} µm (light: {299.792458 / _long:.4g} THz). ", f"파장 {_long:.4g} µm (빛이면 {299.792458 / _long:.4g} THz). ") + model.report(state.kind, state.wave)

    def marker(self, settings):
        return settings.frequency

    def picked(self, x, settings):
        _low, _high = (getattr(next(_p for _p in program.describe(ProgramSettings) if _p.name == "frequency"), _n) for _n in ("low", "high"))
        return {"frequency": float(min(max(x, _low), _high))}

    def relevant(self, settings):
        _s = PillarSettings(**{_f: getattr(settings, "outline_file" if _f == "file" else _f) for _f in PillarSettings.__dataclass_fields__ if hasattr(settings, _f)}
                            | ({"pattern": "lattice"} if settings.pattern in ("none", "one") else {}))
        _high = {"height", "heights", "hollow", "ground", "tilt", "cut", "offset", "level"}
        _some = {"outline", "file", "parts", "thickness", "opened", "depth"}
        _many = {"columns", "rows", "slant", "sides", "rings", "twist", "places_file", "size", "order", "heights", "shift", "turn", "seed"}
        _not = (set() if settings.standing else _high) | (_some | _many if settings.pattern == "none" else _many if settings.pattern == "one" else set())
        _shown = {"outline_file" if _n == "file" else _n for _n in _s.relevant() if _n not in _not}
        if not settings.standing:
            _shown.add("direction")
        return [_n for _n in ProgramSettings.__dataclass_fields__ if _n in _shown or _n not in PillarSettings.__dataclass_fields__ and _n != "outline_file" or _n in ("file", "pattern")]

    # ── what is drawn ──

    def drawn(self, tool, a, b, settings):
        if tool == "toward":
            return f"direction {np.degrees(np.arctan2(*(b - a)[::-1])):.0f}" if np.hypot(*(b - a)) > 0.1 else None
        if settings.standing and settings.cut == "side":        # seen from the side: how far across, and how high
            _far = max(2 * abs(float(b[0] - a[0])), 0.2)
            return f"wall circle at {a[0]:.2f} {settings.offset:.2f} size {_far:.2f} height {max(float(a[1]), float(b[1]), 0.2):.2f}"
        return super().drawn(tool, a, b, settings)

    def erased(self, scene, state, settings, x, y):
        return scene.at(x, settings.offset if self._side(state) else y)


def main(argv=None):
    """A structure under voltage, written as a deck (structure.py); or, by the first word, round pillars solved without a grid (tips), a wave around walls (wave, or one of OLD), or a
    device and its electrons (devices/, or a .py file)."""
    _words = list(sys.argv[1:] if argv is None else argv)
    if _words and _words[0] == "wave":
        return Wavefield().main(_words[1:])
    if _words and _words[0] in OLD:
        return Wavefield().main(_words)
    if _words and _words[0] == "tips":
        from .tips import Tips
        _words = _words[1:]
        return Tips().main(["--scene", *_words] if _words and os.path.isfile(_words[0]) else _words)
    if _words and _words[0].endswith(".py") and os.path.isfile(_words[0]):
        with open(_words[0], encoding="utf-8") as f:
            _device = re.search(r"(?m)^@device\b", f.read())
        if not _device:                         # a deck
            _words = ["--scene", *_words]
    if _words and not _words[0].startswith("-"):
        from .workbench import DEVICES, found_in, workbench
        try:
            _built = found_in(_words[0])
        except (OSError, ValueError, TypeError, SyntaxError) as _error:
            print(f"wavefield: {_error}", file=sys.stderr)
            return 2
        if _built is not None:
            return workbench(_built).main(_words[1:])
        print(say(f"wavefield: '{_words[0]}' is no device; there are wave, {', '.join(DEVICES)}, or give a .py file", f"wavefield: '{_words[0]}' 은(는) 모르는 말입니다. wave 와 소자 {', '.join(DEVICES)} 이 있고, .py 파일을 줄 수도 있습니다"), file=sys.stderr)
        return 2
    from .structure import StructureProgram
    return StructureProgram().main(_words)
