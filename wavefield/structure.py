"""The program of a structure under voltage, written as a deck: how long along x and y, which material from where to where, how many volts
on what. It shows the structure, its mesh, the potential and the field, along any line and along any interface."""
import dataclasses

import numpy as np
from m00nny_utils.simulator import lines, program
from m00nny_utils.simulator.deck import Deck, DeckError, pair
from m00nny_utils.simulator.program import Example, Simulator, Tool, View
from m00nny_utils.util.params import param
from m00nny_utils.util.units import said
from m00nny_utils.util.words import say

from . import glyphs, model
from .boxes import SIDES, Box


@dataclasses.dataclass(frozen=True)
class Stuff:
    """permittivity: relative; None: a conductor."""
    name: str
    permittivity: float = None


def material(permittivity, name=""):
    """A material by its relative permittivity."""
    if not permittivity >= 1:
        raise DeckError(say("a relative permittivity is 1 or more", "비유전율은 1 이상입니다"))
    return Stuff(name or f"{permittivity:g}", float(permittivity))


# the same numbers as materials.py where it has them (its sources are there); the others are of the usual size
STUFF = {_n: Stuff(_n, _e) for _n, _e in {
    "air": 1.0, "vacuum": 1.0, "oxide": 3.9, "silica": 3.9, "nitride": 7.5, "alumina": 9.0, "hafnia": 22.0, "silicon": 11.7, "gaas": 12.9, "cdse": 9.29, "cds": 8.28, "zns": 8.9, "cspbbr3": 7.3,
    "polymer": 3.0, "cmc": 5.0, "pvp": 4.0, "water": 78.4, "metal": None, "gold": None, "silver": None, "copper": None, "aluminium": None, "tungsten": None, "cnt": None}.items()}

_TOP = say("# µm, V. Ctrl+Enter runs it.\n", "# 단위 µm, V. Ctrl+Enter 로 실행\n")
EXAMPLES = {_k: Example(_n, _TOP + _t, glyphs.tips(_g)) for _k, _g, _n, _t in (
    ("post", "one", say("one post", "기둥 하나"), """size(x=20, y=30)
mesh(0.5, cylindrical=True)     """ + say("# turned about x = 0", "# x = 0 을 축으로 돌린 구조") + """

region("post", gold, x=(0, 0.5), y=(0, 10), round=0.05)
region("cup",  air,  x=(0, 0.35), y=(9.7, 10.2), round=0.1)

contact("bottom", 0)
contact("post", 0)
contact("top", 30)
"""),
    ("gate", "added", say("gate stack", "게이트 적층"), """size(x=2, y=1.2)

region("substrate", silicon, y=(0, 0.5))
region("oxide",     oxide,   y=(0.5, 0.6))
region("gate",      gold,    x=(0.7, 1.3), y=(0.6, 0.8), round=0.02)
region("nitride",   nitride, x=(0.5, 0.7), y=(0.6, 0.8))
region("nitride",   nitride, x=(1.3, 1.5), y=(0.6, 0.8))

contact("bottom", 0)
contact("gate", 5)
side(left="mirror", right="mirror")
"""),
    ("row", "steps", say("row of posts (3D)", "기둥 줄 (3차원)"), """size(x=(-12.5, 12.5), y=20, z=(-3, 3))

for i in range(5):
    high = 10 if i % 2 else 5
    cylinder(f"post{i+1}", gold, at=(5*i - 10, 0), diameter=1, y=(0, high))
    contact(f"post{i+1}", 0)

contact("bottom", 0)
contact("top", 20)
"""),
    ("tips", "mutual", say("two electrodes", "마주 본 두 전극"), """size(x=12, y=8)

region("film",  polymer, y=(0, 1))
region("cathode", gold, x=(2, 5.5), y=(1, 1.5), round=0.1)
region("anode", gold, x=(6.5, 10), y=(1, 1.5), round=0.1)
circle("dot",   cdse, at=(6, 1.25), diameter=0.4)

contact("cathode", 0)
contact("anode", 10)
"""),
    ("own", "own", say("mine", "내 것"), ""))}
VIEWS = {
    "strength": View(say("field", "전계"), say("Strength of the field", "전계의 세기"), "", "", "", True, glyphs.show("strength"), "V/µm"),
    "potential": View(say("potential", "전위"), say("Potential", "전위"), "", "", "", False, glyphs.show("potential"), "V"),
    "structure": View(say("structure", "구조"), say("Relative permittivity; dark: conductors", "비유전율. 검은 곳은 도체"), "", "", "", True, glyphs.tips("whole"))}
TOOLS = {"zoom": Tool(say("zoom in", "확대"), glyphs.tips("tip")), **{_k: Simulator.TOOLS[_k] for _k in ("box", "circle", "line", "erase")}, "circle": Tool(say("circle", "원"), glyphs.standard("circle"))}
TOOLS["erase"] = TOOLS.pop("erase")             # the last
GROUPS = {
    "script": (say("Script", "스크립트"), ""),
    "result": (say("Result", "결과"), say("What is drawn over the picture, and the curve under it. A click on the picture puts the cut line there.", "그림 위에 겹칠 것과 아래 곡선. 그림을 누르면 자르는 선이 그리로 갑니다.")),
    "words": (say("Words", "쓰는 말"), "\n\n".join((
        "size(x=20, y=15)\nsize(x=(-5, 5), y=20, z=(-3, 3))\n" + say("The box, µm. With z it is three-dimensional; without, everything goes on along z.", "계산할 크기, µm. z 를 주면 3차원, 없으면 z 로 끝없이 긴 구조."),
        'region("gate", gold, x=(1, 2), y=(0, 5), round=0.05)\n' + say("From where to where; what is left out is all of it. The later over the earlier.", "어디부터 어디까지. 빼면 끝까지. 나중에 쓴 것이 앞의 것을 덮습니다."),
        'circle("dot", cdse, at=(3, 2), diameter=0.4)\ncylinder("post", gold, at=(x, z), diameter=1, y=(0, 10))\npolygon("tip", gold, [(0,0), (2,0), (1,3)], round=0.05)\ndrawing("mark", gold, "a.svg", x=(2, 6), y=1)\n' + say("Other shapes; cylinder needs z in size.", "다른 모양. cylinder 는 size 에 z 가 있어야 합니다."),
        'contact("gate", 5)\ncontact("bottom", 0)\n' + say("Volts on a region, or on a side: left, right, bottom, top, front, back. A conductor without one floats.", "영역이나 변(left, right, bottom, top, front, back)에 거는 전압. 접점이 없는 도체는 떠 있습니다."),
        'side(left="mirror", right="repeat")\n' + say("A side without a contact is open. Or: mirror, repeat (both sides).", "접점이 없는 변은 열려 있습니다. mirror 는 거울, repeat 는 되풀이(양쪽 함께)."),
        "mesh(0.2)\nmesh(0.2, cylindrical=True)\nrefine(x=(1, 2), y=(4, 5), step=0.01)\n" + say("The largest cell; edges are finer by themselves. cylindrical: x is the radius.", "가장 큰 칸. 모서리는 알아서 촘촘해집니다. cylindrical 이면 x 가 반지름."),
        "ambient(water)\n" + say("What is where nothing stands: air.", "아무것도 없는 곳의 재료. 처음은 air."),
        say("Materials: ", "재료: ") + ", ".join(STUFF) + ", material(3.4)",
        say("The rest is Python: for, if, def, np, math.", "나머지는 파이썬 그대로: for, if, def, np, math."))))}


@dataclasses.dataclass
class Settings:
    example: str = param("own", choices=tuple(EXAMPLES), names=[_e.name for _e in EXAMPLES.values()], group="script", label=say("Begin with", "예"), help="A script to begin with")
    file: bool = param(False, button=True, group="script", label=say("Open ..", "열기 .."), help="A .py file; the window follows it when it is saved in another editor")
    save: bool = param(False, button=True, group="script", label=say("Save", "저장"), help="Beside where the program was started, under a name that is not taken")
    scene: str = program.script()
    show: str = program.look_at(VIEWS)
    whole: bool = param(False, button=True, group="bar", label=say("Whole", "전체 보기"))
    tool: str = param("zoom", choices=tuple(TOOLS), names=[_t.name for _t in TOOLS.values()], tiles=True, glyph=lambda _c: TOOLS[_c].glyph or glyphs.standard(_c), group="bar", label=say("A drag", "끌면"),
                      help="What a drag on the picture does; a box, a circle or a line becomes a line of the script")
    seen: str = param("", group="result", more=True, label=say("Part that is seen: x0, x1, y0, y1", "보이는 부분: x0, x1, y0, y1"), help="Empty: all of the box")
    mesh: bool = param(False, group="result", label=say("Mesh", "메시"))
    levels: bool = param(True, group="result", label=say("Lines of equal potential", "등전위선"))
    names: bool = param(True, group="result", label=say("Names and voltages", "이름과 전압"))
    graph: str = param("interface", choices=("across", "up", "interface"), names=[say("along x, at a height", "x 를 따라 (가로로 자름)"), say("along y, at an x", "y 를 따라 (세로로 자름)"), say("along an interface", "계면을 따라")], group="result", label=say("Curve", "아래 곡선"))
    cut: float = param(0.0, group="result", unit="µm", step=0.001, label=say("Cut at", "자르는 자리"), help="Or click the picture")
    surface: str = param("", group="result", label=say("Interface of the region", "계면을 볼 영역"), help="Its name; empty: the last conductor of the script")
    depth: float = param(0.0, group="result", unit="µm", step=0.01, label=say("Cut at z", "자르는 z"), help="Of a box in three dimensions")


class Structure(Deck):
    WORDS = (*Deck.WORDS, "contact", "side", "mesh", "refine", "ambient")
    NAMES = {**STUFF, "material": material}
    LOW, SIDE = 0.0, 1.0

    def __init__(self, *_, **__):
        self.volts, self.sides, self.most, self.cylindrical, self.finer, self.air = {}, {}, None, False, [], STUFF["air"]
        super().__init__(*_, **__)

    def made_of(self, material):
        if isinstance(material, str):
            if material.lower() not in STUFF:
                raise DeckError(say(f"'{material}' is no material here; there are ", f"'{material}' 은(는) 모르는 재료입니다. 있는 것: ") + ", ".join(STUFF) + ", material(3.4)")
            return STUFF[material.lower()]
        if not isinstance(material, Stuff):
            raise DeckError(say("the second is a material: gold, oxide, material(3.4)", "두 번째는 재료입니다: gold, oxide, material(3.4)"))
        return material

    def _add(self, name, *_, **__):
        if name in SIDES:
            raise DeckError(say(f"'{name}' is the name of a side of the box; give the region another", f"'{name}' 은(는) 상자의 변 이름입니다. 영역에는 다른 이름을 주십시오"))
        super()._add(name, *_, **__)

    def contact(self, name, volts=0.0):
        """Volts on a region, or on a side of the box."""
        if name in SIDES:
            self.sides[name] = float(volts)
        else:
            self.named(name)
            self.volts[name] = float(volts)

    def side(self, **how):
        for _name, _how in how.items():
            if _name not in SIDES or _how not in ("open", "mirror", "repeat"):
                raise DeckError(say('as in: side(left="mirror", right="mirror"); a side is open, mirror or repeat', '이렇게 씁니다: side(left="mirror", right="mirror"). open, mirror, repeat 중 하나'))
            self.sides[_name] = _how

    def mesh(self, step=None, cylindrical=False):
        if step is not None and not step > 0:
            raise DeckError(say("a step is above 0", "칸의 크기는 0보다 커야 합니다"))
        self.most, self.cylindrical = step, bool(cylindrical)

    def refine(self, step, x=None, y=None, z=None):
        """No cell larger than step from where to where."""
        if not step > 0:
            raise DeckError(say("a step is above 0", "칸의 크기는 0보다 커야 합니다"))
        self.finer += [(_a, *pair(_v, _a), float(step)) for _a, _v in (("x", x), ("y", y), ("z", z)) if _v is not None]

    def ambient(self, material):
        self.air = self.made_of(material)

    def done(self):
        if not self.text.strip():
            return
        if not self.sizes:
            raise DeckError(say("the size is missing: size(x=20, y=15)", "크기가 없습니다: size(x=20, y=15)"))
        if self.cylindrical and ("z" in self.sizes or self.sizes["x"][0] != 0):
            raise DeckError(say("cylindrical: x begins at 0, and there is no z", "cylindrical 이면 x 는 0 에서 시작하고 z 는 없습니다"))
        if "z" not in self.sizes and any(_r.stands or _r.along for _r in self.regions):
            raise DeckError(say("a cylinder, or a region with z, needs z in size(..)", "cylinder 나 z 가 있는 영역에는 size(..) 에도 z 가 있어야 합니다"))
        for _a, _b in (("left", "right"), ("bottom", "top"), ("front", "back")):
            if (self.sides.get(_a) == "repeat") != (self.sides.get(_b) == "repeat"):
                raise DeckError(say(f"repeat is of both sides: {_a} and {_b}", f"repeat 은 양쪽 함께입니다: {_a}, {_b}"))

    def box(self):
        _parts = [(_r, _r.material.permittivity, self.volts.get(_r.name)) for _r in self.regions]
        _sides = {**self.sides, **({"left": "mirror"} if self.cylindrical else {})}
        return Box(self.sizes, _parts, _sides, self.air.permittivity or 1.0, self.most, self.finer, self.cylindrical, model.WORKERS)


@dataclasses.dataclass
class Met:
    deck: Structure
    box: Box
    seen: dict


class StructureProgram(Simulator):
    NAME, TITLE = "wavefield", say("Fields of a structure under voltage", "전압을 건 구조의 전계")
    DESCRIPTION = "A structure written as a deck (size, region, contact): its potential and field between contacts."
    X_LABEL, Y_LABEL = "x (µm)", ""
    EXAMPLES, VIEWS, TOOLS, GROUPS, FIRST, SCRIPT, PANEL = EXAMPLES, VIEWS, TOOLS, GROUPS, "post", ".py", 520
    Settings, Scene = Settings, Structure
    LOOKS = Simulator.LOOKS | {"seen", "mesh", "levels", "names", "graph", "cut", "surface", "depth"}
    ERRORS = (*Simulator.ERRORS, np.linalg.LinAlgError, MemoryError)
    SIZE = 1480, 960

    # ── what is computed ──

    def play(self, settings, scene, before):
        if not scene.sizes:
            raise DeckError(say('nothing is written yet: size(x=.., y=..), region(..), contact(..)', '아직 적힌 것이 없습니다: size(x=.., y=..), region(..), contact(..)'))
        yield Met(scene, scene.box().solve(), {}), 0.0

    # ── what is shown ──

    def fineness(self, settings):
        return 480,

    def unit(self, state, settings):
        return "µm", 1.0

    def span(self, state, settings):
        if state is None:
            return 0.0, 1.0, 0.0, 1.0
        _all = (*state.deck.sizes["x"], *state.deck.sizes["y"])
        try:
            _s = tuple(float(_v) for _v in settings.seen.split(","))
        except ValueError:
            return _all
        return _s if len(_s) == 4 and _s[1] > _s[0] and _s[3] > _s[2] else _all

    def _z(self, state, settings):
        if "z" not in state.deck.sizes:
            return None
        return min(max(settings.depth, state.deck.sizes["z"][0]), state.deck.sizes["z"][1])

    def _over(self, state, settings, x, y):
        """(what the view shows at places, whether a conductor is there)."""
        _b, _z = state.box, self._z(state, settings)
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        _e = np.full(x.shape, state.deck.air.permittivity or 1.0)
        for _r in state.deck.regions:
            _in = _r.depth(x, y, None if _z is None else np.full(x.shape, _z)) > 0
            _e[_in] = np.inf if _r.material.permittivity is None or _r.name in state.deck.volts else _r.material.permittivity
        _metal = np.isinf(_e)
        _zs = None if _z is None else np.full(x.shape, _z)
        if settings.show == "structure":
            _v = _e
        elif settings.show == "potential":
            _v = _b.at(_b.volts, x, y, _zs)
        else:
            _v = _b.at(np.sqrt((_b.strength()[0] ** 2).sum(0)), x, y, _zs, _b._metal)
        return _v, _metal

    def _places(self, state, settings, fine):
        _x0, _x1, _y0, _y1 = self.span(state, settings)
        _long = max(_x1 - _x0, _y1 - _y0)
        _nx, _ny = (max(8, round(fine * _l / _long)) for _l in (_x1 - _x0, _y1 - _y0))
        return np.meshgrid(_x0 + (np.arange(_nx) + 0.5) / _nx * (_x1 - _x0), _y0 + (np.arange(_ny) + 0.5) / _ny * (_y1 - _y0))

    def picture(self, state, settings, fine):
        _v, _metal = self._over(state, settings, *self._places(state, settings, fine))
        return np.where(_metal, np.nan, _v)

    def view(self, state, settings):
        _v = self.VIEWS[settings.show]
        if settings.show == "potential" and (state.box.volts.min() >= -1e-9 * np.ptp(state.box.volts)):
            _v = _v._replace(size=True)
        return _v, float(np.abs(state.box.volts).max()) or 1.0 if settings.show == "potential" else None

    def outlines(self, state, settings):
        _span, _all = self.span(state, settings), []
        _z = self._z(state, settings)
        if settings.mesh:
            _x0, _x1, _y0, _y1 = _span
            for _f, _way in ((state.box.faces["x"], 0), (state.box.faces["y"], 1)):
                _in = _f[(_f >= _span[2 * _way]) & (_f <= _span[2 * _way + 1])]
                if len(_in) < 2000:
                    _one, _low, _high = np.ones(len(_in)), _span[2 - 2 * _way], _span[3 - 2 * _way]
                    _all.append(np.stack([_in, _low * _one, _in, _high * _one, 0.2 * _one] if not _way else [_low * _one, _in, _high * _one, _in, 0.2 * _one], -1))
        if settings.levels:
            _x, _y = self._places(state, settings, 240)
            _v, _metal = self._over(state, dataclasses.replace(settings, show="potential"), _x, _y)
            _v = np.where(_metal, np.nan, _v)
            _there = _v[np.isfinite(_v)]
            if _there.size:
                _all.append(lines.contours(_v, lines.steps(float(_there.min()), float(_there.max()), 16), _span, 0.4))
        for _r in state.deck.regions:
            for _p in _r.lines(_z):
                _all.append(lines.along(np.concatenate([_p, _p[:1]])))
        if settings.graph != "interface":
            _c, (_x0, _x1, _y0, _y1) = settings.cut, _span
            _all.append(np.array([[_x0, _c, _x1, _c, 0.9]] if settings.graph == "across" else [[_c, _y0, _c, _y1, 0.9]]))
        return np.concatenate(_all) if _all else None

    def labels(self, state, settings):
        if state is None or not settings.names:
            return []
        _x0, _x1, _y0, _y1 = self.span(state, settings)
        _volt = lambda _n, _v: f"{_n}  {_v:g} V"        # noqa: E731
        _all, _z = [], self._z(state, settings)
        _seen = {}
        for _r in state.deck.regions:
            if _r.material == state.deck.air and _r.name not in state.deck.volts:
                continue                        # a hole
            for _p in _r.lines(_z)[:1]:
                _in = np.clip([_p[:, 0].min(), _p[:, 0].max()], _x0, _x1), np.clip([_p[:, 1].min(), _p[:, 1].max()], _y0, _y1)
                if np.ptp(_in[0]) > 0 and np.ptp(_in[1]) > 0:
                    _v = state.deck.volts.get(_r.name)
                    _seen[_r.name] = float(_in[0].mean()), float(_in[1].mean()), _r.name if _v is None else _volt(_r.name, _v)
        _all += _seen.values()
        _sx, _sy = 0.03 * (_x1 - _x0), 0.03 * (_y1 - _y0)
        _where = {"left": (_x0 + 4 * _sx, (_y0 + _y1) / 2), "right": (_x1 - 4 * _sx, (_y0 + _y1) / 2), "bottom": (_x0 + 0.3 * (_x1 - _x0), _y0 + 3 * _sy), "top": ((_x0 + _x1) / 2, _y1 - _sy)}
        _edge = {"left": _x0 <= state.deck.sizes["x"][0], "right": _x1 >= state.deck.sizes["x"][1], "bottom": _y0 <= state.deck.sizes["y"][0], "top": _y1 >= state.deck.sizes["y"][1]}
        for _n, _at in _where.items():
            _v = state.deck.sides.get(_n)
            if _edge[_n] and isinstance(_v, float):
                _all.append((*_at, _volt(_n, _v)))
        return _all

    # ── the curve ──

    def axes(self, settings):
        _y = {"strength": say("Field (V/µm)", "전계 (V/µm)"), "potential": say("Potential (V)", "전위 (V)"), "structure": say("Relative permittivity", "비유전율")}[settings.show]
        if settings.graph == "interface":
            return say("Along the interface (µm)", "계면을 따라 (µm)"), say("Field beside it (V/µm)", "계면 바로 바깥 전계 (V/µm)")
        return ("x (µm)" if settings.graph == "across" else "y (µm)"), _y

    def curves(self, state, settings):
        _x0, _x1, _y0, _y1 = self.span(state, settings)
        if settings.graph == "interface":
            return self._beside(state, settings)
        _t = np.linspace(_x0, _x1, 1200) if settings.graph == "across" else np.linspace(_y0, _y1, 1200)
        _at = (_t, np.full(1200, settings.cut)) if settings.graph == "across" else (np.full(1200, settings.cut), _t)
        _v, _metal = self._over(state, settings, *_at)
        _v = np.where(_metal & (settings.show != "potential"), 0.0, _v)
        return [(_t, np.nan_to_num(_v), f"{'y' if settings.graph == 'across' else 'x'} = {settings.cut:g} µm")]

    def _beside(self, state, settings):
        """The field just outside the outline of a region, from its lowest left corner round against the clock."""
        _d = state.deck
        _metals = [_r for _r in _d.regions if _r.material.permittivity is None or _r.name in _d.volts]
        _all = [_r for _r in _d.regions if _r.name == settings.surface] if settings.surface else (_metals or _d.regions)[-1:]
        if not _all:
            _d.named(settings.surface)
        _drawn = []
        for _r in _all[:6]:
            for _p in _r.lines(self._z(state, settings))[:1]:
                _p = np.concatenate([_p, _p[:1]])
                if ((_p[:-1, 0] * _p[1:, 1] - _p[1:, 0] * _p[:-1, 1]).sum()) < 0:
                    _p = _p[::-1]
                _s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(_p, axis=0).T))])
                _t = np.unique(np.concatenate([_s, np.linspace(0, _s[-1], 1500)]))
                _t = (_t[1:] + _t[:-1]) / 2
                _k = np.clip(np.searchsorted(_s, _t) - 1, 0, len(_p) - 2)
                _way = (_p[_k + 1] - _p[_k]) / (_s[_k + 1] - _s[_k])[:, None]
                _x, _y = (np.interp(_t, _s, _p[:, _i]) for _i in (0, 1))
                _out = min(np.diff(state.box.faces[_a]).min() for _a in "xy") * 1.0
                _v, _metal = self._over(state, dataclasses.replace(settings, show="strength"), _x + _out * _way[:, 1], _y - _out * _way[:, 0])
                _in = (_x > _d.sizes["x"][0] + _out) & (_y > _d.sizes["y"][0] + _out) & ~_metal
                _drawn.append((_t[_in], np.nan_to_num(_v[_in]), _r.name))
        return _drawn

    def report(self, state, settings):
        _b = state.box
        _most = _b.strength()[1]
        _k = np.unravel_index(int(np.argmax(np.where(_b.within, _most, 0))), _most.shape)
        _where = ", ".join(f"{_a} {_b.middles[_a][_k[2 - 'xyz'.index(_a)]]:.4g}" for _a in _b.axes)
        _per = "C" if "z" in _b.axes or _b.round else say("C per µm of depth", "C (깊이 1 µm 마다)")
        _kind = say("turned about x = 0", "x = 0 둘레로 돌린 구조") if _b.round else say("three-dimensional", "3차원") if "z" in _b.axes else say("the same all along z", "z 로 끝없이 긴 구조")
        _q = ", ".join(f"{_n} {said(_v, _per)}" for _n, _v in _b.charge().items())
        return say(f"Strongest field {_most[_k]:.4g} V/µm at {_where} µm. Charge: {_q}. {_kind}, {_most.size} cells", f"가장 센 전계 {_most[_k]:.4g} V/µm ({_where} µm). 전하: {_q}. {_kind}, 칸 {_most.size}개") + (
            say(f", {_b.coarser:.2g} times coarser than asked", f", 너무 많아 {_b.coarser:.2g}배 성기게") if _b.coarser > 1.01 else "")

    def relevant(self, settings):
        _hidden = {"surface"} if settings.graph != "interface" else {"cut"}
        return [_n for _n in Settings.__dataclass_fields__ if _n not in _hidden and (_n != "depth" or "z=" in settings.scene.replace(" ", ""))]

    def summary(self, group, infos, settings):
        return super().summary(group, infos, settings) if group == "result" else ""

    # ── what the mouse does ──

    def clicked(self, state, settings, x, y):
        if state is None or settings.tool == "erase":
            return {}
        return {"cut": round(float(y if settings.graph == "across" else x), 6)} if settings.graph != "interface" else {}

    def dragged(self, tool, a, b, settings):
        if tool != "zoom":
            return {}
        _v = [*sorted((float(a[0]), float(b[0]))), *sorted((float(a[1]), float(b[1])))]
        return {"seen": ", ".join(f"{_x:.6g}" for _x in _v)} if _v[1] > _v[0] and _v[3] > _v[2] else {}

    def sketched(self, tool, a, b):
        return super().sketched("box" if tool == "zoom" else tool, a, b)

    def pressed(self, name):
        """The settings that a button of the program's own means."""
        return {"seen": ""} if name == "whole" else {}

    def code(self, tool, a, b, scene):
        return scene.code(tool, a, b, "gold") if scene.sizes else None

    def erased(self, scene, state, settings, x, y):
        return scene.at(x, y)

    def line_for(self, path):
        return None
