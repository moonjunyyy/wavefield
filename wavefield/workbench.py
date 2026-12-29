"""The window and the command line of a device (device.py): its knobs are the sliders, the rest is the simulator of m00nny_utils."""
import argparse
import csv
import dataclasses
import importlib.util
import os
import sys
from functools import cache

import numpy as np
from m00nny_utils.simulator import files, program
from m00nny_utils.simulator import scene as scenes
from m00nny_utils.simulator.program import Example, Simulator, View
from m00nny_utils.util.params import add_arguments, describe, from_namespace, param
from m00nny_utils.util.words import say
from scipy.ndimage import map_coordinates

from . import glyphs
from .bodies import Grown
from .device import Built, Device, circle, polygon
from .electrons import Electrons

VIEWS = {"chance": View(say("chance", "확률"), say("How likely an electron is there", "전자가 있을 확률"), say("never", "없음"), "", say("likely", "높음"), True, glyphs.show("chance"), "nm⁻³"),
         "energy": View(say("one energy", "한 에너지"), say("How likely an electron of this energy is there", "이 에너지의 전자가 있을 확률"), say("never", "없음"), "", say("likely", "높음"), True, glyphs.show("energy"), "nm⁻³"),
         "wave": View(say("wave", "파동"), say("The wave of one level", "한 준위의 파동"), say("trough", "골"), "", say("crest", "마루"), False, glyphs.show("wave")),
         "potential": View(say("potential", "퍼텐셜"), say("Energy of an electron at rest there", "거기 멈춘 전자의 에너지"), say("low", "낮음"), "0", say("high", "높음"), False, glyphs.show("potential"), "eV")}
LEVELS = 0.006                                  # eV that a level is drawn wide


class Scene(scenes.Scene):
    """What is put by hand beside what the code puts: put circle at 3 0 size 2 height 5."""
    SHAPED = ("put",)
    WORDS = {"height": 1, "base": 1}

    def given(self, item):
        if item.outside:
            raise scenes.SceneError(say("`outside` is not for what is put here", "여기서는 outside 를 쓸 수 없습니다"))
        if item.given.get("height", 1) <= 0:
            raise scenes.SceneError(say("a height is above 0", "높이는 0보다 커야 합니다"))

    def put_in(self, device):
        for _item in self.items:
            _g = _item.given
            _material = device.drawn_in or (device.parts[-1][0] if device.parts else None)
            if _material is None:
                raise ValueError(say("the device puts nothing yet, so it is not known of what this is: set d.drawn_in to a material",
                                     "소자에 놓인 재료가 없어 무엇으로 놓을지 모릅니다. d.drawn_in 에 재료를 정하세요"))
            _round = _item.shape in ("circle", "ball") and len(_g["size"]) == 1
            _high = {} if device.height is None else {"height": _g.get("height"), "base": _g.get("base", 0.0)}
            device.put(_material, circle(_g["size"][0] / 2) if _round else polygon(self.outline(_item)), at=self.middle(_item)[:2], **_high)


@dataclasses.dataclass
class Met:
    device: Device
    found: Electrons
    lines: dict = dataclasses.field(default_factory=dict)


def _glyph(device, look):
    """The device as a small picture: each part seen from where the window looks."""
    _t = (np.arange(48) + 0.5) / 48
    _side = look == "side" and device.height
    _size = max(device.width, device.height if _side else device.deep)
    _x, _strokes = (_t - 0.5) * _size, []
    for _body in [_b for _, _b in device.parts] + [_b for *_, _b in device.gates]:
        _in = _body.depth(_x[None, :], _body.at[1], _t[:, None] * _size) if _side else _body.seen(_x[None, :], _x[:, None])
        if (_in > 0).any() and not (_in > 0).all():
            _strokes.append((np.clip(files.outline(np.ascontiguousarray(_in > 0, np.uint8)) / 48, 0, 1), 1, True, None))
    return _strokes or glyphs.pen()


def contour(values, x, y):
    """[n][4] x0, y0, x1, y1: where values [rows][columns] at the places y, x are 0. Each square is two triangles."""
    _x, _y = np.meshgrid(x, y)
    _at = np.stack([_x, _y, values], -1)
    _a, _b, _c, _d = _at[:-1, :-1], _at[:-1, 1:], _at[1:, 1:], _at[1:, :-1]
    _t = np.concatenate([np.stack(_v, -2).reshape(-1, 3, 3) for _v in ((_a, _b, _c), (_a, _c, _d))])
    _t = _t[(_t[..., 2] > 0).any(1) & (_t[..., 2] <= 0).any(1)]
    if not len(_t):
        return np.zeros((0, 4))
    _in = _t[..., 2] > 0
    _lone = np.where(_in.sum(1) == 1, _in.argmax(1), (~_in).argmax(1))      # the corner that is alone on its side
    _p, _q, _r = (_t[np.arange(len(_t)), (_lone + _i) % 3] for _i in range(3))
    _cut = lambda _v: _p[:, :2] + (_p[:, 2] / (_p[:, 2] - _v[:, 2]))[:, None] * (_v[:, :2] - _p[:, :2])     # noqa: E731
    return np.concatenate([_cut(_q), _cut(_r)], 1)


@cache
def workbench(built: Built):
    """The Simulator of a device."""
    _own = {"example", "show", "energy", "seen", "cut_height", "cut_across", "file", "tool", "scene", "precision", "moving"}
    _clash = _own & set(built.knobs)
    if _clash:
        raise TypeError(f"{built.name}: the window has a {', '.join(sorted(_clash))} of its own; give the knob another name")
    _first = built()
    _side = max(_first.width, _first.deep, _first.height or 0)
    _begin = built.begin or {say("as written", "적힌 대로"): {}}
    _examples = {f"{_i + 1}": Example(_name, "".join(f"{_k} {_v}\n" for _k, _v in _turned.items()), _glyph(built(**_turned), built.look)) for _i, (_name, _turned) in enumerate(_begin.items())}
    _examples["own"] = Example(say("mine", "내 것"), "")
    _tools = {_k: Simulator.TOOLS[_k] for _k in ("circle", "box", "line", "erase")}
    _top = max(_first.height or 1.0, 1.0)

    _fields = [("example", program.begin_with(_examples)), ("show", program.look_at(VIEWS)),
               *((_n, _k.param(_n)) for _n, _k in built.knobs.items() if not _k.more),
               ("energy", param(0.0, low=0.0, high=3.0, step=0.001, unit="eV", group="result", label=say("Energy above the lowest level", "바닥 준위에서 잰 에너지")))]
    if _first.height:
        _fields += [("seen", param(built.look, choices=("above", "side"), names=[say("from above", "위에서"), say("from the side", "옆에서")], group="result", label=say("Cut seen", "자른 면"))),
                    ("cut_height", param(round(_top * 0.3, 1), low=0.0, high=float(2 * _top), step=0.1, unit="nm", group="result", label=say("Cut at height", "자르는 높이"))),
                    ("cut_across", param(0.0, low=-float(_side), high=float(_side), step=0.1, unit="nm", group="result", label=say("Cut beside the middle by", "가운데서 옆으로 옮겨 자르기")))]
    _fields += [("file", program.file()), ("tool", program.draw_with(_tools)), ("scene", program.scene()), *((_n, _k.param(_n)) for _n, _k in built.knobs.items() if _k.more),
                ("precision", param("double", choices=("double", "single"), names=[say("double (64 bits)", "배정밀도 (64비트)"), say("single (32 bits)", "단정밀도 (32비트)")], group="solve",
                                    label=say("Precision of the levels", "준위 셈의 정밀도"), help="single: the levels are filtered in 32 bits and measured in 64")),
                ("moving", param(True, group="result", label=say("Moving", "움직이기")))]
    _Settings = dataclasses.make_dataclass("Settings", [(_n, type(_f.default), _f) for _n, _f in _fields])

    class Place(Scene):
        LOW, SIDE = -_side / 2, _side

    class Workbench(Simulator):
        NAME, TITLE = built.name, built.title
        DESCRIPTION = f"{built.title}. Where its electrons can be, how much energy they have, and how they push each other."
        X_LABEL, Y_LABEL = say("Energy above the lowest level (eV)", "바닥 준위에서 잰 에너지 (eV)"), say("Levels per eV", "eV 마다 준위 수")
        FIRST = "1"
        LOOKS = Simulator.LOOKS | {"energy", "seen", "cut_height", "cut_across", "moving"}
        RESET = frozenset(built.knobs)
        TURN = 2.0
        ERRORS = (*Simulator.ERRORS, TypeError, ArithmeticError, np.linalg.LinAlgError)
        EXAMPLES, VIEWS, TOOLS, Settings, Scene = _examples, VIEWS, _tools, _Settings, Place
        GROUPS = {"begin": (say("Begin", "시작"), built.title), "device": (say("1  Device", "1  소자"), say("Shapes, materials and voltages, as the code of the device gives them.", "형상, 재료, 전압. 소자 코드의 손잡이 그대로입니다.")),
                  "scene": (say("2  Place by hand", "2  손으로 더 놓기"), say("A drag on the picture puts more of the material that was put last.", "그림 위를 끌면 마지막 재료로 더 놓입니다.")),
                  "solve": (say("3  Solution", "3  풀이"), say("Schrödinger and Poisson, until they agree.", "슈뢰딩거와 푸아송을 서로 맞을 때까지 풉니다.")),
                  "result": (say("4  Result", "4  결과"), say("Which energy, and which cut.", "어느 에너지를, 어느 면에서 볼지."))}

        def unit(self, state, settings):
            return "nm", 1.0

        def made(self, settings, scene):
            _device = built(**{_n: getattr(settings, _n) for _n in built.knobs})
            scene.put_in(_device)
            if settings.precision == "single":
                _device.filling.single = True
            return _device

        def play(self, settings, scene, before):
            _device = self.made(settings, scene)
            for _found in _device.solving(before and before.found):
                yield Met(_device, _found), 0.0

        # ── what is shown ──

        def fineness(self, settings):
            return (360,)

        def _above(self, state, settings):
            return state.device.height is None or settings.seen == "above"

        def span(self, state, settings):
            if state is None:
                return super().span(state, settings)
            _d = state.device
            if self._above(state, settings):
                _half = max(_d.width, _d.deep) / 2
                return -_half, _half, -_half, _half
            _s = max(_d.width, _d.height)
            return -_s / 2, _s / 2, 0.0, _s

        def _slice(self, state, settings, values, pixels, order=3):
            """values [nz][ny][nx] on the cut, [pixels][pixels]; no number outside the box."""
            _d, _h = state.device, state.found.solid.step
            _nz, _ny, _nx = values.shape
            _x0, _x1, _y0, _y1 = self.span(state, settings)
            _t = (np.arange(pixels) + 0.5) / pixels
            _x, _y = _x0 + _t * (_x1 - _x0), _y0 + _t * (_y1 - _y0)
            if self._above(state, settings):
                _at = 0.0 if _nz == 1 else np.clip(settings.cut_height / _h - 0.5, 0, _nz - 1)
                _low = min(int(_at), max(_nz - 2, 0))
                _flat = values[_low] if _nz == 1 else (1 - _at + _low) * values[_low] + (_at - _low) * values[_low + 1]
                _down, _in = _y / _h + _ny / 2 - 0.5, np.abs(_y) <= _ny * _h / 2
            else:
                _at = np.clip(settings.cut_across / _h + _ny / 2 - 0.5, 0, _ny - 1)
                _low = min(int(_at), max(_ny - 2, 0))
                _flat = (1 - _at + _low) * values[:, _low] + (_at - _low) * values[:, min(_low + 1, _ny - 1)]
                _down, _in = _y / _h - 0.5, _y <= _nz * _h
            _over = _x / _h + _nx / 2 - 0.5
            _all = map_coordinates(_flat, np.meshgrid(_down, _over, indexing="ij"), order=order, mode="nearest")
            _all[~_in] = np.nan
            _all[:, np.abs(_x) > _nx * _h / 2] = np.nan
            return _all

        @staticmethod
        def _potential(state):
            """Against the energy up to where the levels are filled; the wall in a metal is no energy of its own."""
            _s, _f = state.found.solid, state.found
            _metal = _s.band > max(_m.band for _m in state.device.stuff()) + 3.9
            return np.where(_metal, np.nan, _s.band + _f.field - _f.fermi)

        def level(self, state, settings):
            """Which of the levels the energy means."""
            _l = state.found.levels
            return int(np.argmin(np.abs(_l - _l[0] - settings.energy)))

        def picture(self, state, settings, fine):
            _f = state.found
            if settings.show == "chance":
                return np.maximum(self._slice(state, settings, _f.chance, fine), 0)
            if settings.show == "energy":
                return np.maximum(self._slice(state, settings, _f.at(_f.levels[0] + settings.energy, LEVELS), fine), 0)
            if settings.show == "potential":
                return self._slice(state, settings, self._potential(state), fine, 1)     # a step stays one
            return self._slice(state, settings, _f.waves[self.level(state, settings)], fine).astype(complex)

        def view(self, state, settings):
            _v, _f = self.VIEWS[settings.show], state.found
            if state.device.height is None:
                _v = _v._replace(unit=_v.unit.replace("nm⁻³", "nm⁻²"))
            if settings.show == "potential":
                return _v._replace(title=_v.title + f" ({_f.fermi:.2f} eV = 0)"), float(np.nanmax(np.abs(self._potential(state)))) or 1.0
            if settings.show in ("wave", "energy"):
                _e = _f.levels[self.level(state, settings)] if settings.show == "wave" else _f.levels[0] + settings.energy
                return _v._replace(title=f"{_v.title}: {_e:.3f} eV"), (float(np.abs(_f.waves[self.level(state, settings)]).max()) if settings.show == "wave" else None)
            return _v, None

        def outlines(self, state, settings):
            _key = (self._above(state, settings), getattr(settings, "cut_height", 0), getattr(settings, "cut_across", 0))
            if _key not in state.lines:
                _d = state.device
                _x0, _x1, _y0, _y1 = self.span(state, settings)
                _x, _y = np.linspace(_x0, _x1, 241), np.linspace(_y0, _y1, 241)
                _all = [np.zeros((0, 5))]
                _off = [(0, 0)] if _d.edges == "closed" else [(_i * _d.width, _j * _d.deep) for _i in (-1, 0, 1) for _j in (-1, 0, 1)]
                for _body, _dark in [(_b, 0.2 if isinstance(_b, Grown) else 0.45) for _, _b in _d.parts] + [(_b, 0.25) for *_, _b in _d.gates]:
                    for _i, _j in _off:         # a device that repeats has each of them beside itself too
                        _u = _x[None, :] - _i
                        if _key[0] and _dark == 0.25:       # a gate is over what it acts on: seen through
                            _in = _body.seen(_u, _y[:, None] - _j)
                        elif _key[0]:
                            _in = _body.depth(_u, _y[:, None] - _j, None if _d.height is None else settings.cut_height)
                        else:
                            _in = _body.depth(_u, settings.cut_across - _j, _y[:, None])
                        if (_in > 0).any():
                            _c = contour(np.where(_in == 0, 1e-9, _in), _x, _y)
                            _all.append(np.column_stack([_c, np.full(len(_c), _dark)]))
                state.lines[_key] = np.concatenate(_all)
            return state.lines[_key]

        def curves(self, state, settings):
            _f = state.found
            _e = _f.levels - _f.levels[0]
            _x = np.linspace(-3 * LEVELS, _e[-1] + LEVELS, 500)
            _peaks = np.exp(-0.5 * ((_x[:, None] - _e) / LEVELS) ** 2) / LEVELS / np.sqrt(2 * np.pi)
            _full = _f.held / 2 if not _f.solid.flat else _f.held / max(_f.held.max(), 1e-300)
            return [(_x, _peaks.sum(1), say("levels", "준위")), (_x, _peaks @ _full, say("with electrons in them", "전자가 든 준위"))]

        def marker(self, settings):
            return settings.energy

        def picked(self, x, settings):
            _new = {"energy": round(float(np.clip(x, 0, 3)), 4)}
            return _new | ({"show": "energy"} if settings.show in ("chance", "potential") else {})

        def relevant(self, settings):
            _not = {"cut_across" if getattr(settings, "seen", "above") == "above" else "cut_height"}
            if settings.show in ("chance", "potential"):
                _not.add("energy")
            return [_n for _n in _Settings.__dataclass_fields__ if _n not in _not]

        def report(self, state, settings):
            _f = state.found
            _in = ", ".join(f"{_n} {100 * _p:.1f}%" for _n, _p in state.device.chances(_f).items() if _n not in state.device.watched)
            _what = ("holes", "정공") if state.device.of_holes else ("electrons", "전자")
            _line = say(f"{_f.count:.3g} {_what[0]}{' in a nm' if _f.solid.flat else ''}, {len(_f.levels)} levels from {_f.levels[0]:.3f} eV, filled up to {_f.fermi:.3f} eV. One of them is in: {_in}. ",
                        f"{_what[1]} {'1 nm 마다 ' if _f.solid.flat else ''}{_f.count:.3g}개, 준위 {len(_f.levels)}개, 바닥 {_f.levels[0]:.3f} eV, {_f.fermi:.3f} eV 까지 참. 그 하나가 있을 확률: {_in}. ")
            if state.device.watched:
                _line += " · ".join(f"{_n}: {100 * _f.within(state.device.share(_b, _f.solid.step / state.device.cells()[0])):.1f}%" for _n, _b in state.device.watched.items()) + ". "
            _line += say(f"Field and electrons agree to {_f.off:.0e} eV", f"장과 전자의 어긋남 {_f.off:.0e} eV")
            if "levels" in _f.notes:
                _line += say(". Levels are missing that would hold electrons: fewer electrons, or colder", ". 전자가 들 준위를 다 찾지 못했습니다. 전자 수나 온도를 낮추세요")
            return _line

        # ── what is drawn ──

        def drawn(self, tool, a, b, settings):
            _d = built(**{_n: getattr(settings, _n) for _n in built.knobs})
            if _d.height and settings.seen == "side":
                _far = max(2 * abs(float(b[0] - a[0])), 2 * _d.step)
                return f"put circle at {a[0]:.2f} {settings.cut_across:.2f} size {_far:.2f} height {max(float(a[1]), float(b[1]), 2 * _d.step):.2f}"
            _line = super().drawn(tool, a, b, settings)
            if _line and _d.height:
                _line += f" height {max((_b.base + _b.height for _, _b in _d.parts if np.isfinite(_b.height)), default=_d.height):.2f}"
            return _line and _line.replace("wall", "put", 1)

        def erased(self, scene, state, settings, x, y):
            return scene.at(x, y if self._above(state, settings) else settings.cut_across)

        def line_for(self, path):
            _line = super().line_for(path)
            return _line and _line.replace("wall", "put", 1)

        # ── without a window ──

        def main(self, argv=None):
            _words = list(sys.argv[1:] if argv is None else argv)
            return self.over(_words) if any(_w.split("=")[0] == "--over" for _w in _words) else super().main(_words)

        def over(self, words):
            """--over radius=1,1.5,2 [--table a.csv]: a row for each value: how far the levels are filled, the lowest, and how likely an electron is where."""
            _parser = argparse.ArgumentParser(prog=self.NAME, description=self.over.__doc__)
            _parser.add_argument("--over", required=True, metavar="KNOB=1,2,3")
            _parser.add_argument("--table", metavar="CSV")
            add_arguments(_parser, _Settings)
            _a = _parser.parse_args(words)
            try:
                _name, _, _values = _a.over.partition("=")
                if _name not in built.knobs or not _values:
                    raise ValueError(say(f"--over takes a knob and its values, as {next(iter(built.knobs), 'radius')}=1,2,3",
                                         f"--over 에는 손잡이와 값을 줍니다: {next(iter(built.knobs), 'radius')}=1,2,3"))
                _settings, _info = from_namespace(_Settings, _a), next(_p for _p in describe(_Settings) if _p.name == _name)
                _to = open(_a.table, "w", newline="") if _a.table else sys.stdout
                _out, _begun, _before = csv.writer(_to), False, None
                for _v in _values.split(";" if _info.type is str else ","):
                    _s, _scene = self.scene_of(dataclasses.replace(_settings, **{_name: _info.check(_v)}))
                    _s = dataclasses.replace(_s, **{_name: _info.check(_v)})
                    for _before, _ in self.play(_s, _scene, _before):
                        pass
                    _f, _chances = _before.found, _before.device.chances(_before.found)
                    if not _begun:
                        _out.writerow([_name, "electrons", "filled_to_eV", *(f"level_{_i + 1}_eV" for _i in range(6)), *(f"in_{_n}" for _n in _chances)])
                        _begun = True
                    _out.writerow([_v, *(f"{_n:.6g}" for _n in (_f.count, _f.fermi, *np.append(_f.levels[:6], [np.nan] * 6)[:6], *_chances.values()))])
                    _to.flush()
                if _a.table:
                    _to.close()
            except (*self.ERRORS, OSError) as _error:
                print(f"{self.NAME}: {_error}", file=sys.stderr)
                return 2
            return 0

    return Workbench()


def found_in(word):
    """The device that a word of the command line means: the name of one in devices/, or a .py file with one in it. None: neither."""
    if word.endswith(".py"):
        _spec = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(word))[0], word)
        _module = importlib.util.module_from_spec(_spec)
        _spec.loader.exec_module(_module)
    elif word in DEVICES:
        _module = importlib.import_module(f".devices.{word}", __package__)
    else:
        return None
    _all = [_v for _v in vars(_module).values() if isinstance(_v, Built)]
    if not _all:
        raise ValueError(say(f"{word}: no function in it is marked with @device", f"{word}: @device 를 붙인 함수가 없습니다"))
    return _all[-1]


DEVICES = tuple(sorted(_f[:-3] for _f in os.listdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "devices")) if _f.endswith(".py") and not _f.startswith(("_", "."))))

__all__ = ["DEVICES", "Scene", "contour", "found_in", "workbench"]
