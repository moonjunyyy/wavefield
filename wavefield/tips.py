"""The program of the interface: pillars on a ground, a field put on from above, and what their tips and their neighbours make of it."""
import dataclasses

import numpy as np
from m00nny_utils.simulator import lines, program
from m00nny_utils.simulator.program import Example, Simulator, View
from m00nny_utils.util.params import param
from m00nny_utils.util.words import say

from . import glyphs, model
from .build import Script
from .interface import Interfaces, Pillar

_ALL = say("""# Lengths in µm, the field in V/µm. Ctrl+Enter runs it.
""", """# 길이는 µm, 전계는 V/µm. Ctrl+Enter 로 실행.
""")
_FIELD = say("field(1.0)    # from above; the ground is 0 V\n", "field(1.0)    # 위에서 아래로. 바닥은 0 V\n")
EXAMPLES = {_k: Example(_n, _t, glyphs.tips(_k)) for _k, _n, _t in (
    ("one", say("one", "하나"), _ALL + _FIELD + """
put(pillar(diameter=1, height=10, hollow=0.3, rim=0.05))
"""),
    ("steps", say("low, high", "높낮이"), _ALL + _FIELD + """
high = pillar(diameter=1, height=10, hollow=0.3, rim=0.05)
low = high.but(height=5)

for i, (x, y) in enumerate(rows(5, 1, 5)):
    put(high if i % 2 else low, x, y)
"""),
    ("octagon", say("octagon", "팔각 1234"), _ALL + _FIELD + """
tip = pillar(diameter=1, height=10, hollow=0.3, rim=0.05)
heights = [2.5, 5, 7.5, 10] * 2

for h, (x, y) in zip(heights, around(8, 5.2)):
    put(tip.but(height=h), x, y)
"""),
    ("printed", say("as printed", "인쇄 치수"), _ALL + _FIELD + """
high = pillar(diameter=1, height=100, hollow=0.3, rim=0.05)

for i, (x, y) in enumerate(rows(5, 1, 20)):
    put(high if i % 2 else high.but(height=50), x, y)
"""),
    ("shape", say("my own line", "내 윤곽"), _ALL + _FIELD + say("""
# The line goes round the axis: (r, z) from the ground up to the axis.
# A third number is how round that corner is; else rim.
""", """
# 선을 축 둘레로 돌립니다: 바닥에서 시작해 축까지 (r, z).
# 세 번째 수는 그 모서리의 둥근 반지름, 없으면 rim.
""") + """neck = [(0.5 - 0.12 * sin(pi * t / 10) ** 2, 8 * t / 10) for t in range(11)]
cup = [(0.55, 9), (0.55, 10), (0.4, 10), (0.3, 9.4, 0.2), (0, 9.4)]

put(turned(neck + cup, rim=0.04))
"""),
    ("resonant", say("resonance", "계면 공명"), _ALL + _FIELD + say("""
# Below 0, as of a metal in light: the interface resonates by its shape.
""", """
# 유전율이 0보다 작으면(빛을 받는 금속) 형상에 따라 계면이 공명합니다.
""") + """metal = dielectric(-15.3, loss=0.3)
put(pillar(diameter=1, height=2, hollow=0.3, rim=0.1), 0, 0, metal)
"""),
    ("own", say("mine", "내 것"), ""))}
VIEWS = {
    "strength": View(say("field", "전계"), say("Strength of the field", "전계의 세기"), "", "", "", True, glyphs.show("strength"), "V/µm"),
    "potential": View(say("potential", "전위"), say("Potential against the ground", "바닥에서 잰 전위"), "", "", "", False, glyphs.show("potential"), "V"),
    "added": View(say("made by them", "구조가 만든 것"), say("What the charge on the interfaces adds to the potential", "계면 전하가 전위에 보탠 것"), "", "", "", False, glyphs.tips("added"), "V"),
    "mutual": View(say("between them", "서로의 몫"), say("Field stronger (+) or weaker (-) than were each alone", "저마다 혼자일 때보다 세진(+) · 약해진(-) 전계"), "", "", "", False, glyphs.tips("mutual"), "V/µm")}
GROUPS = {
    "script": (say("Script", "스크립트"), ""),
    "result": (say("Result", "결과"), say("What is drawn over the picture, and the curve under it.", "그림 위에 겹칠 것과 아래 곡선.")),
    "words": (say("Words", "쓰는 말"), "\n\n".join((
        "field(1.0)\n" + say("Field from above, V/µm.", "위에서 거는 전계, V/µm."),
        "pillar(diameter, height, hollow, rim)\n" + say("A pillar, µm. hollow: depth of its top, rim: radius of curvature of its edge.", "기둥, µm. hollow 는 윗면이 파인 깊이, rim 은 테두리의 곡률 반지름."),
        ".but(height=5)\n" + say("The same, a little different.", "몇 가지만 바꾼 같은 기둥."),
        "turned([(r, z), .., (0, z)], rim)\n" + say("Any line round the axis.", "아무 윤곽이나 축 둘레로 돌린 것."),
        "put(shape, x, y, material)\n" + say("Puts it on the ground. Without a material: a conductor.", "바닥에 세운다. 재료를 빼면 도체."),
        "dielectric(3.4, loss=0)\n" + say("Material by its relative permittivity.", "비유전율로 정한 재료."),
        "rows(5, 2, 5, slant=60)\naround(8, 5.2, turn=0)\nin_turn(\"1,2,3,4\", 8)\n" + say("Places in rows, on a ring; numbers again and again.", "줄과 고리의 자리, 되풀이하는 수."),
        say("The rest is Python: for, def, import, np, math.", "나머지는 파이썬 그대로다: for, def, import, np, math.")))) }
REGIONS = {"tip": say("the tip", "팁 가까이"), "whole": say("whole", "전체"), "top": say("from the top", "위에서")}


@dataclasses.dataclass
class Settings:
    example: str = param("own", choices=tuple(EXAMPLES), names=[_e.name for _e in EXAMPLES.values()], group="script", label=say("Begin with", "예"), help="A script to begin with")
    file: bool = param(False, button=True, group="script", label=say("Open ..", "열기 .."), help="A .py file; the window follows it when it is saved in another editor")
    save: bool = param(False, button=True, group="script", label=say("Save", "저장"), help="Beside where the program was started, under a name that is not taken")
    scene: str = program.script()
    show: str = program.look_at(VIEWS)
    region: str = param("tip", choices=tuple(REGIONS), names=list(REGIONS.values()), tiles=True, glyph=lambda _c: glyphs.tips(_c), group="bar", label=say("Where", "어디를"),
                        help="tip: about one tip; whole: all from the side; top: a cut at that height, from above. A click on a pillar goes to its tip")
    chosen: int = param(0, low=0, high=200, step=1, group="result", label=say("Pillar looked at (0: a tall one in the middle)", "들여다볼 기둥 (0: 가운데의 높은 것)"), help="In the order they were put; or click it, seen whole or from the top")
    width: float = param(3.0, low=0.1, high=30.0, log=True, unit=say("diameters", "지름"), group="result", label=say("Width about the tip", "팁 둘레로 볼 폭"))
    over: float = param(0.2, low=-20.0, high=20.0, step=0.05, unit=say("diameters", "지름"), group="result", label=say("Cut above the tip, from the top", "위에서 볼 때 팁 위로 자를 높이"))
    levels: bool = param(True, group="result", label=say("Lines of equal potential", "등전위선"))
    bristles: bool = param(True, group="result", label=say("Field on the interface, as bristles", "계면 전계를 털로"))
    graph: str = param("interface", choices=("interface", "resonance"), names=[say("field along the interface", "계면을 따라 본 전계"), say("resonance of the shape", "형상의 공명 (유전율 훑기)")], group="result", label=say("Curve", "아래 곡선"))
    fine: int = param(1, low=1, high=3, step=1, group="result", label=say("Finer interface", "계면을 더 잘게"))


class Scene(Script):
    """The script, as the frame of the simulator asks for a scene."""
    LOW, SIDE = -10.0, 20.0

    def __init__(self, text="", folder=".", known=()):
        super().__init__(text, folder)
        self.settings, self.formulas, self.items = {}, {}, []


@dataclasses.dataclass
class Met:
    charged: object
    looked: int                                 # the pillar that is looked at
    seen: dict                                  # pictures that were reckoned already
    applied: float                              # V/µm


class Tips(Simulator):
    NAME, TITLE = "wavefield", say("What an interface makes of a field", "구조가 계면에 만드는 전계")
    DESCRIPTION = "Pillars on a ground at 0 V, in open space, with a field put on from above: the charge on their interfaces, the potential and the field."
    EXAMPLES, VIEWS, GROUPS, FIRST, SCRIPT, PANEL = EXAMPLES, VIEWS, GROUPS, "steps", ".py", 520
    Settings, Scene = Settings, Scene
    LOOKS = Simulator.LOOKS | {"region", "width", "over", "levels", "bristles"}
    UNTRACED = frozenset({"region", "width", "over"})
    ERRORS = (*Simulator.ERRORS, np.linalg.LinAlgError)
    SWEEP = 80
    SIZE = 1480, 960

    def __init__(self):
        self._stand = None, None

    # ── what stands there ──

    def stand(self, settings, scene):
        """(the Interfaces, the material of each kind)."""
        if not scene.pillars:
            raise ValueError(say("nothing stands here yet: put(pillar())", "아직 세운 것이 없습니다: put(pillar())"))
        _finer = settings.graph == "resonance" or any(_m.permittivity is not None and _m.permittivity.real < 0 for _, _, _m in scene.pillars)
        _key = tuple(scene.pillars), settings.fine, _finer
        if self._stand[0] != _key:
            _kinds, _which, _at = {}, [], np.array([_p[0] for _p in scene.pillars])
            _far = np.abs(_at[:, None] - _at[None, :]) + np.where(np.eye(len(_at)), np.inf, 0)
            _gap = float(_far.min()) - max(_s.width for _, _s, _ in scene.pillars) if len(_at) > 1 else np.inf
            for _, _shape, _material in scene.pillars:
                if (_shape, _material) not in _kinds:
                    _most = min((1 if _finer else 2) * _shape.width, 0.7 * _gap if _gap > 0 else _shape.width) / settings.fine
                    _begin, _sharp = 0.0, []
                    for _p in _shape.pieces:
                        if _p.radius:
                            _sharp.append((_begin + _p.length / 2, _p.radius / settings.fine))
                        _begin += _p.length
                    _kinds[_shape, _material] = Pillar(_shape.pieces, _most, _sharp, model.WORKERS)
                _which.append(list(_kinds).index((_shape, _material)))
            self._stand = _key, (Interfaces(_at, _which, _kinds.values(), model.WORKERS), [_m.permittivity for _, _m in _kinds])
        return self._stand[1]

    @staticmethod
    def looked(settings, stand):
        if 0 < settings.chosen <= len(stand.places):
            return settings.chosen - 1
        _tall = np.array([_k.z.max() for _k in stand.kinds])[stand.which]
        _far = np.abs(stand.places - stand.places.mean())
        return int(np.lexsort((np.round(_far, 9), -np.round(_tall, 9)))[0])

    # ── what is computed ──

    def play(self, settings, scene, before):
        _stand, _materials = self.stand(settings, scene)
        yield Met(_stand.solve(_materials), self.looked(settings, _stand), {}, scene.applied), 0.0

    def trace(self, settings, scene, cancelled):
        """What the strongest field is as the permittivity goes down from -1.2: of all that is no conductor, or, where all are, of all."""
        if settings.graph != "resonance":
            return
        _stand, _materials = self.stand(settings, scene)
        _i = self.looked(settings, _stand)
        _mine = _materials[_stand.which[_i]]
        _loss, _e, _many, _one = max(_mine.imag if _mine else 0.0, 0.1), -np.geomspace(1.2, 60, self.SWEEP), [], []
        _alone = Interfaces([0], [0], [_stand.kinds[_stand.which[_i]]], _stand.threads)
        _none = all(_m is None for _m in _materials)
        for _n, _v in enumerate(_e):
            if cancelled():
                return
            _now = complex(_v, _loss)
            _one.append(_alone.solve(_now).strongest()[0])
            if len(_stand.places) > 1:
                _many.append(_stand.solve([_now if _none or _m is not None else None for _m in _materials]).strongest()[_i])
            if _n % 8 == 7 or _n == len(_e) - 1:
                yield [(_e[:_n + 1], np.array(_y) * scene.applied, _name) for _y, _name in ((_many, say("in the arrangement", "배치 안에서")), (_one, say("alone", "혼자일 때"))) if _y]

    # ── what is shown ──

    def fineness(self, settings):
        return 80, 240

    def view(self, state, settings):
        _view = self.VIEWS[settings.show]
        if settings.show == "potential" and all(_e is None for _e in state.charged.permittivity):
            _view = _view._replace(size=True)       # between the ground and what is above it nothing is below 0
        return _view, None

    def unit(self, state, settings):
        return "µm", 1.0

    def axes(self, settings):
        if settings.graph == "resonance":
            return say("Relative permittivity", "비유전율"), say("Strongest (V/µm)", "가장 센 계면 전계 (V/µm)")
        return say("Along the interface from the middle of the tip (µm)", "팁 가운데에서 계면을 따라 (µm)"), say("Field on it (V/µm)", "계면 전계 (V/µm)")

    def span(self, state, settings):
        if state is None:
            return super().span(state, settings)
        _s, _i = state.charged.stand, state.looked
        _k, _at = _s.kinds[_s.which[_i]], _s.places[_i]
        _wide = 2 * _k.r.max()
        if settings.region == "tip":
            _half = settings.width * _wide / 2
            _middle = float(_k.z.max()) + 0.15 * _half
            return _at.real - _half, _at.real + _half, _middle - _half, _middle + _half
        _x, _y, _edge = _s.places.real, _s.places.imag, max(_wide, 0.08 * _s.tallest)
        if settings.region == "top":
            _half = max(np.ptp(_x), np.ptp(_y)) / 2 + 2 * _wide
            _mx, _my = (_x.min() + _x.max()) / 2, (_y.min() + _y.max()) / 2
            return _mx - _half, _mx + _half, _my - _half, _my + _half
        _side = max(np.ptp(_x) + 4 * _edge, 1.25 * _s.tallest)
        _m = (_x.min() + _x.max()) / 2
        return _m - _side / 2, _m + _side / 2, 0.0, _side

    def _level(self, state, settings):
        _k = state.charged.stand.kinds[state.charged.stand.which[state.looked]]
        return max(float(_k.z.max()) + settings.over * 2 * float(_k.r.max()), 1e-3)

    def _met(self, state, settings, fine, mutual=True):
        """[fine][fine][4] of potential and field for 1 V/µm, and whether in a pillar."""
        _span = self.span(state, settings)
        _key = _span, self._level(state, settings) if settings.region == "top" else None, fine, mutual
        if _key not in state.seen:
            _s, _t = state.charged.stand, (np.arange(fine) + 0.5) / fine
            _x, _v = np.meshgrid(_span[0] + _t * (_span[1] - _span[0]), _span[2] + _t * (_span[3] - _span[2]))
            _top = settings.region == "top"
            _p = np.stack([_x, _v if _top else np.full_like(_x, _s.places[state.looked].imag), np.full_like(_x, _key[1]) if _top else np.maximum(_v, 0)], -1).reshape(-1, 3)
            _solid = np.zeros(len(_p), bool)
            for _at, _w in zip(_s.places, _s.which):
                if state.charged.permittivity[_w] is None:
                    _solid |= _s.kinds[_w].inside(np.hypot(_p[:, 0] - _at.real, _p[:, 1] - _at.imag), _p[:, 2])
            _out = np.full((len(_p), 4), np.nan + 0j)
            _out[~_solid] = state.charged.field(_p[~_solid], mutual)
            state.seen[_key] = _out.reshape(fine, fine, 4), _p[:, 2].reshape(fine, fine)
        return state.seen[_key]

    def picture(self, state, settings, fine):
        _f, _z = self._met(state, settings, fine)
        _size = lambda _v: np.sqrt((np.abs(_v[..., 1:]) ** 2).sum(-1))      # noqa: E731
        if settings.show == "strength":
            _p = _size(_f)
        elif settings.show == "mutual":
            _p = _size(_f) - _size(self._met(state, settings, fine, False)[0])
        else:
            _p = _f[..., 0].real - (_z if settings.show == "added" else 0)
        return _p * state.applied

    def outlines(self, state, settings):
        _s, _span, _all = state.charged.stand, self.span(state, settings), []
        _wide = _span[1] - _span[0]
        if settings.levels:
            _f = self._met(state, settings, self.fineness(settings)[-1])[0][..., 0].real * state.applied
            _there = _f[np.isfinite(_f)]
            _all.append(lines.contours(_f, lines.steps(float(_there.min()), float(_there.max()), 16), _span, 0.4))
        _y = _s.places[state.looked].imag
        for _i, (_at, _w) in enumerate(zip(_s.places, _s.which)):
            _k = _s.kinds[_w]
            if settings.region == "top":
                _t = np.linspace(0, 2 * np.pi, 49)
                _all.append(lines.along(np.stack([_at.real + _k.r.max() * np.cos(_t), _at.imag + _k.r.max() * np.sin(_t)], -1), 1.0 if _i == state.looked else 0.6))
                continue
            if abs(_at.imag - _y) >= _k.r.max():
                continue
            _l = _k.outline()
            for _side in (1, -1):
                _p = np.stack([_at.real + _side * _l[:, 0], _l[:, 1]], -1)
                _all.append(lines.along(_p))
            if settings.bristles and settings.region == "tip" and _i == state.looked:
                _all.append(self._bristles(state, _k, _at, _i, _wide))
        return np.concatenate(_all) if _all else None

    @staticmethod
    def _bristles(state, k, at, i, wide):
        """Out of the interface, as long as the field there is strong."""
        _step = wide / 120
        _s = np.arange(k.length - _step / 2, max(k.length - 0.9 * wide, 0), -_step)
        _all = []
        _most = state.charged.strongest()[i]
        for _side, _angle in ((1, 0.0), (-1, np.pi)):
            _e = np.interp(_s, k.along, np.abs(state.charged.outside(i, _angle))) / _most * 0.14 * wide
            _r, _z, _nr, _nz = (np.interp(_s, k.along, _v) for _v in (k.r, k.z, k.nr, k.nz))
            _all.append(np.stack([at.real + _side * _r, _z, at.real + _side * (_r + _e * _nr), _z + _e * _nz, np.full(len(_s), 0.75)], -1))
        return np.concatenate(_all)

    def curves(self, state, settings):
        if settings.graph == "resonance":
            return None
        _c, _i = state.charged, state.looked
        _s = _c.stand
        _k = _s.kinds[_s.which[_i]]
        _all = [(_i, True, say(f"pillar {_i + 1} ({_k.z.max():.3g} µm)", f"{_i + 1}번 기둥 ({_k.z.max():.3g} µm)"))]
        if len(_s.places) > 1:
            _all.append((_i, False, say("were it alone", "혼자라면")))
            _near = [_j for _j in np.argsort(np.abs(_s.places - _s.places[_i]), kind="stable") if _s.which[_j] != _s.which[_i]]
            if _near:
                _all.append((int(_near[0]), True, say(f"its neighbour {_near[0] + 1} ({_s.kinds[_s.which[_near[0]]].z.max():.3g} µm)", f"이웃 {_near[0] + 1}번 ({_s.kinds[_s.which[_near[0]]].z.max():.3g} µm)")))
        _drawn = []
        for _j, _mutual, _name in _all:
            _k = _s.kinds[_s.which[_j]]
            _from = _k.length - _k.along
            _near = _from < 3.2 * _k.r.max() + (_k.z.max() - _k.z[-1])
            _right, _left = (np.abs(_c.outside(_j, _a, _mutual))[_near] * state.applied for _a in (0.0, np.pi))
            _drawn.append((np.concatenate([-_from[_near], _from[_near][::-1]]), np.concatenate([_left, _right[::-1]]), _name))
        return _drawn

    def report(self, state, settings):
        _c, _i = state.charged, state.looked
        _k = _c.stand.kinds[_c.stand.which[_i]]
        _here, _alone = _c.strongest()[_i], np.abs(_c.outside(_i, 0.0, False)).max()
        _dish = np.abs(_c.outside(_i))[-1]
        _line = say(f"Pillar {_i + 1} of {len(_c.charge)}: strongest on the interface {_here * state.applied:.4g} V/µm ({_here:.3g} times what is put on), in the middle of the hollow {_dish * state.applied:.3g} V/µm.",
                    f"기둥 {len(_c.charge)}개 중 {_i + 1}번: 계면에서 가장 센 곳 {_here * state.applied:.4g} V/µm (건 전계의 {_here:.3g}배), 오목한 가운데 {_dish * state.applied:.3g} V/µm.")
        if len(_c.charge) > 1:
            _line += say(f" The arrangement changes the strongest by {100 * (_here / _alone - 1):+.1f} %.", f" 배치 때문에 가장 센 곳이 {100 * (_here / _alone - 1):+.1f} % 달라짐.")
        _off = _c.astray()
        if _off is not None:
            _line += say(f" Check: potential on the conductors is 0 to {_off:.0e}.", f" 검산: 도체 위 전위가 0 에서 벗어난 정도 {_off:.0e}.")
        _wave = 2 * _k.z.max()
        if any(_e is not None and _e.real < 0 for _e in _c.permittivity):
            _line += say(f" Holds for light much longer than {_wave:.3g} µm.", f" 파장이 {_wave:.3g} µm 보다 훨씬 긴 빛에서만 맞습니다.")
        return _line

    def marker(self, settings):
        return None

    def relevant(self, settings):
        _hidden = {"width", "bristles"} if settings.region != "tip" else set()
        _hidden |= {"over"} if settings.region != "top" else set()
        return [_n for _n in Settings.__dataclass_fields__ if _n not in _hidden]

    def summary(self, group, infos, settings):
        return "" if group in ("words", "script") else super().summary(group, infos, settings)

    def clicked(self, state, settings, x, y):
        if state is None or settings.region == "tip":
            return {}
        _s = state.charged.stand
        _far = np.abs(_s.places - complex(x, y)) if settings.region == "top" else np.hypot(_s.places.real - x, 0.01 * (_s.places.imag - _s.places[state.looked].imag))
        return {"chosen": int(np.argmin(_far)) + 1, "region": "tip"}

    def line_for(self, path):
        return None

    def table(self, state, settings, scene):
        _curves = self.curves(state, settings)
        if _curves is None:
            for _curves in self.trace(settings, scene, lambda: False):
                pass
        _x = _curves[0][0]
        return [self.axes(settings)[0], *(_c[2] for _c in _curves)], list(zip(_x, *(np.interp(_x, _c[0], _c[1]) for _c in _curves)))
