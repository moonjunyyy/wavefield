"""A structure as a tree: the steps of setting it up (box, materials, voltages, waves, light, mesh), what each word of the script has for settings, and what follows from them."""
import math
import re

from m00nny_utils.simulator.model import COMPUTE, FROM_TO, XY, Branch, Field, compute
from m00nny_utils.util.words import say

NAME = Field("name", say("Name", "이름"), "text", quoted=True)
ROUND = Field("round", say("Round corners", "모서리 둥글기"), unit="length", usual=0)
SIDES = {"left": say("Left", "왼쪽"), "right": say("Right", "오른쪽"), "bottom": say("Bottom", "아래"), "top": say("Top", "위"), "front": say("Front", "앞"), "back": say("Back", "뒤")}
KINDS = {"open": say("open", "열림"), "mirror": say("mirror", "거울"), "repeat": say("repeats", "되풀이")}
HBAR2_2M = 0.0380998                            # eV nm^2, of a free electron


class WaveTree:
    TREE = True
    WORD_NAMES = {"compute": say("Computing", "계산"), "unit": say("Unit of length", "길이 단위"), "size": say("Box", "상자"), "ambient": say("Surroundings", "주변 재료"), "region": say("Box", "사각형"), "circle": say("Circle", "원"), "polygon": say("Polygon", "다각형"),
                  "cylinder": say("Post", "기둥"), "drawing": say("From a file", "그림 파일에서"), "tilt": say("Tilt", "기울임"), "place": say("Another script", "다른 스크립트"), "contact": say("Voltage", "전압"), "side": say("Sides of the box", "경계"),
                  "wave": say("Wave of an electron", "전자의 파동"), "electron": say("Electron that comes in", "들어오는 전자"), "light": say("Light", "빛"), "mesh": say("Mesh", "메시"), "refine": say("Finer cells", "더 촘촘한 곳"), "measure": say("Measured", "잴 값")}
    NAMED = frozenset({"region", "circle", "polygon", "cylinder", "drawing", "tilt", "contact"})
    KEYED, NEEDED = frozenset({"size", "side", "compute"}), frozenset({"size"})

    def tree(self, scene):
        _solid = "z" in scene.sizes
        _none = say("none", "없음")
        return [
            Branch("unit", self.WORD_NAMES["unit"], ("unit",), True, note=lambda _s: _s.length,
                   text=say("What the lengths of the script are in. A change here does not convert the numbers that are written.", "스크립트에 적힌 길이의 단위. 바꿔도 이미 적힌 숫자는 환산하지 않습니다.")),
            Branch("size", self.WORD_NAMES["size"], ("size",), True, note=lambda _s: " × ".join(f"{_b - _a:g}" for _a, _b in _s.sizes.values()) + f" {_s.length}"),
            Branch("ambient", self.WORD_NAMES["ambient"], ("ambient",), True, note=lambda _s: _s.air.name),
            Branch("shapes", say("Geometry and materials", "형상과 재료"), ("region", "circle", "polygon", *(("cylinder",) if _solid else ()), "drawing", "tilt", "place"), things=True, note=lambda _s: say(f"{len(_s.regions)}", f"{len(_s.regions)}개"),
                   text=say("The later lies over the earlier. A shape can be moved and stretched on the picture too.", "나중 것이 앞의 것을 덮습니다. 그림에서 끌어 옮기고 늘려도 됩니다.")),
            Branch("contacts", say("Voltages", "전압"), ("contact",), text=say("Volts on a region or on a side of the box. A conductor without any floats.", "영역이나 상자의 변에 거는 전압. 걸지 않은 도체는 떠 있습니다.")),
            Branch("side", self.WORD_NAMES["side"], ("side",), True, note=lambda _s: ", ".join(f"{SIDES[_k]} {KINDS[_v]}" for _k, _v in _s.sides.items() if _v in ("mirror", "repeat")) or KINDS["open"]),
            Branch("wave", self.WORD_NAMES["wave"], ("wave",), True, note=lambda _s: _none if not _s.waves else say(f"{_s.waves['states']} states", f"상태 {_s.waves['states']}개"), told=self._bound),
            Branch("electron", self.WORD_NAMES["electron"], ("electron",), True, note=lambda _s: _none if not _s.comes else f"{_s.comes['energy']:g} eV, {SIDES[_s.comes['side']]}", told=self._motion),
            Branch("light", self.WORD_NAMES["light"], ("light",), True, note=lambda _s: _none if not _s.beam else f"{_s.beam['wavelength']:g} {_s.length}, {_s.beam['polarization']}", told=self._optics),
            Branch("mesh", self.WORD_NAMES["mesh"], ("mesh",), True, note=lambda _s: (say("by itself", "자동") if _s.most is None else f"{_s.most:g} {_s.length}") + (say(", cylindrical", ", 축 대칭") if _s.cylindrical else "")),
            COMPUTE,
            Branch("finer", say("Finer cells", "더 촘촘한 곳"), ("refine",)),
            Branch("measured", self.WORD_NAMES["measure"], ("measure",), text=say("What is drawn against a sweep: h = sweep(\"height\", 2, 14, 13) in the script.", "sweep 에 대해 그릴 값. 훑을 수는 스크립트에 h = sweep(\"높이\", 2, 14, 13) 처럼 적습니다.")),
            Branch("result", say("Results", "결과"), params=("show", "colors", "most", "state", "above", "height", "depth", "graph", "cut", "surface", "levels", "mesh", "names", "seen")),
            Branch("help", say("Words of the script", "스크립트에 쓰는 말"), text=self.GROUPS["words"][1])]

    def fields(self, word, scene):
        _solid = "z" in scene.sizes
        _x, _y, _depth = (Field(_a, say(f"Along {_a}", f"{_a} 범위"), "pair", "length", words=FROM_TO) for _a in "xyz")
        _z = (_depth,) if _solid else ()
        _at, _wide = Field("at", say("Middle", "가운데"), "pair", "length", words=XY), Field("diameter", say("Diameter", "지름"), unit="length")
        _material = Field("material", say("Material", "재료"), "choice", choices=[_n for _n in self.Scene.NAMES if _n != "material"], help=self.Scene.HELP["material"].text)
        _names = list(dict.fromkeys(_r.name for _r in scene.regions))
        _sides = list(SIDES)[:6 if _solid else 4]
        _of = {
            "compute": compute,
            "unit": lambda: [Field("length", say("Length", "길이"), "choice", usual="µm", choices=["µm", "nm"], quoted=True)],
            "size": lambda: [_x, _y, _depth._replace(help=say("Empty: goes on without end along z", "비우면 z 로 끝없이 긴 구조"))],
            "ambient": lambda: [_material._replace(usual="air")],
            "region": lambda: [NAME, _material, _x, _y, *_z, ROUND],
            "circle": lambda: [NAME, _material, _at, _wide, *_z],
            "polygon": lambda: [NAME, _material, Field("points", say("Points", "꼭짓점"), "text", "length", help="[(x, y), ..]"), *_z, ROUND],
            "cylinder": lambda: [NAME, _material, _at._replace(words=("x", "z")), _wide, _y],
            "drawing": lambda: [NAME, _material, Field("file", say("File", "파일"), "text", quoted=True, help="PNG, SVG"), _x, Field("y", say("Lowest at y", "아래 끝 y"), "text", "length")],
            "tilt": lambda: [Field("name", say("Which", "무엇을"), "choice", choices=_names, quoted=True), Field("degrees", say("Angle", "각도"), unit="°")],
            "place": lambda: [Field("file", say("File", "파일"), "text", quoted=True), _at._replace(label=say("Moved by", "옮길 만큼"), usual="0\n0")],
            "contact": lambda: [Field("name", say("On", "어디에"), "choice", choices=[*_names, *_sides], names=(*_names, *(SIDES[_s] for _s in _sides)), quoted=True), Field("volts", say("Voltage", "전압"), unit="V", usual=0)],
            "side": lambda: [Field(_s, SIDES[_s], "choice", usual="open", choices=list(KINDS), names=tuple(KINDS.values()), quoted=True) for _s in _sides],
            "wave": lambda: [Field("inside", say("Held in", "가두는 영역"), "text", quoted=True, help=say("A region, or [\"a\", \"b\"]; needed with a wall", "영역 이름, 또는 [\"a\", \"b\"]. 벽을 줄 때 필요")),
                             Field("mass", say("Mass", "유효질량"), unit="m₀", help=say("Empty: that of the materials", "비우면 재료의 값")), Field("wall", say("Wall", "벽 높이"), "text", "eV", help=say("eV or \"ideal\"; empty: the affinities of the materials", "eV 또는 \"ideal\". 비우면 재료의 전자친화도")),
                             Field("states", say("States", "상태 수"), usual=8), Field("about", say("Round the point", "고리가 둘러싼 점"), "pair", "length", words=XY), Field("floor", say("Floor of a region", "영역의 바닥"), "text", "eV", help='{"a": -0.1}')],
            "electron": lambda: [Field("energy", say("Energy of motion", "운동에너지"), unit="eV"), Field("side", say("Comes from", "들어오는 변"), "choice", usual="top", choices=list(SIDES)[:4], names=tuple(SIDES.values())[:4], quoted=True), Field("angle", say("Angle", "입사각"), unit="°", usual=0),
                                 Field("energies", say("Spectrum", "스펙트럼"), "text", "eV", help=say("(from, to, how many)", "(어디부터, 어디까지, 몇 개)")), Field("channel", say("Channel", "통로"), usual=1, help=say("In a way with walls: which wave of its cross-section", "옆이 막힌 길에서 단면의 몇 번째 파동인지")),
                                 Field("mass", say("Mass", "유효질량"), unit="m₀", help=say("Empty: that of the materials", "비우면 재료의 값")), Field("inside", say("Held in", "있을 수 있는 영역"), "text", quoted=True, help=say("A region, or [\"a\", \"b\"]; needed with a wall", "영역 이름, 또는 [\"a\", \"b\"]. 벽을 줄 때 필요")),
                                 Field("wall", say("Wall", "벽 높이"), "text", "eV", help=say("eV or \"ideal\"; empty: the affinities of the materials", "eV 또는 \"ideal\". 비우면 재료의 전자친화도")), Field("floor", say("Floor of a region", "영역의 바닥"), "text", "eV", help='{"a": -0.1}'),
                                 Field("about", say("Round the point", "고리가 둘러싼 점"), "pair", "length", words=XY), Field("flux", say("Flux there", "그곳의 자속"), unit="h/e", usual=0)],
            "light": lambda: [Field("wavelength", say("Wavelength", "파장"), unit="length"), Field("angle", say("Angle", "입사각"), unit="°", usual=0),
                              Field("polarization", say("Polarization", "편광"), "choice", usual="p", choices=["p", "s"], names=(say("p: E in the picture", "p: E 가 그림 안"), say("s: E across it", "s: E 가 그림에 수직")), quoted=True),
                              Field("spectrum", say("Spectrum", "스펙트럼"), "text", "length", help=say("(from, to, how many)", "(어디부터, 어디까지, 몇 개)"))],
            "mesh": lambda: [Field("step", say("Largest cell", "가장 큰 칸"), unit="length", help=say("Empty: by itself", "비우면 자동")), Field("cylindrical", say("Turned about x = 0", "x = 0 둘레로 돌린 구조"), "switch", usual=False)],
            "refine": lambda: [Field("step", say("Largest cell there", "거기서 가장 큰 칸"), unit="length"), _x, _y, *_z],
            "measure": lambda: [Field("what", say("What", "무엇을"), "choice", choices=list(self.MEASURES), names=tuple(self.MEASURES.values()), quoted=True), Field("unit", say("Unit", "단위"), "text", quoted=True)]}
        return _of[word]() if word in _of else []

    def positions(self, word, call):
        if word == "side":
            return list(SIDES)
        return super().positions(word, call)

    def needs(self, word, scene):
        return {"wave": {}, "electron": {"energy": "0.3"}, "light": {"wavelength": f"{self._middling(scene) / 2:.3g}"}}.get(word, {})

    def unit_of(self, unit, scene):
        return scene.length if unit == "length" else unit

    @staticmethod
    def _middling(scene):
        return min(_b - _a for _a, _b in scene.sizes.values())

    def fresh(self, word, scene, name):
        """In the middle, of a size that is seen."""
        (_x0, _x1), (_y0, _y1) = scene.sizes["x"], scene.sizes["y"]
        _s = 10.0 ** math.floor(math.log10(self._middling(scene) / 5))
        _s *= max(_k for _k in (1, 2, 5) if _k * _s <= self._middling(scene) / 5)
        _x, _y, _n = round((_x0 + _x1) / 2 / _s) * _s, round((_y0 + _y1) / 2 / _s) * _s, lambda _v: f"{_v:.6g}"
        if scene.cylindrical:                   # there x is the radius
            _x = _s / 2
        _box = f"x=({_n(_x - _s / 2)}, {_n(_x + _s / 2)}), y=({_n(_y - _s / 2)}, {_n(_y + _s / 2)})"
        _bare = [_r.name for _r in scene.regions if _r.name not in scene.volts]
        if word == "tilt" and not scene.regions:
            raise ValueError(say("Put something there first (Geometry)", "먼저 형상에 물체를 하나 놓아야 합니다"))
        _on = next((_r.name for _r in scene.regions if _r.material.permittivity is None and _r.name in _bare), None) or next((_k for _k in ("bottom", "top", "left", "right") if _k not in scene.sides), "top")
        return {"region": f'region("{name}", gold, {_box})', "circle": f'circle("{name}", gold, at=({_n(_x)}, {_n(_y)}), diameter={_n(_s)})',
                "polygon": f'polygon("{name}", gold, [({_n(_x - _s / 2)}, {_n(_y - _s / 2)}), ({_n(_x + _s / 2)}, {_n(_y - _s / 2)}), ({_n(_x)}, {_n(_y + _s / 2)})])',
                "cylinder": f'cylinder("{name}", gold, at=({_n(_x)}, {_n(round(sum(scene.sizes.get("z", (0, 0))) / 2 / _s) * _s)}), diameter={_n(_s)}, y=({_n(_y0)}, {_n(_y0 + 2 * _s)}))',
                "tilt": f'tilt("{scene.regions[-1].name if scene.regions else ""}", 10)', "contact": f'contact("{_on}", {0 if not scene.powered else 1})', "refine": f"refine(step={_n(_s / 20)}, {_box})",
                "wave": "wave()", "electron": "electron(0.3)", "measure": f'measure("{self.usual(scene)[0]}")'}.get(word) or re.sub("[‹›]", "", self.Scene.HELP[word].line)

    # ── what follows from it ──

    def _bound(self, scene):
        """How long the wave of an electron is that has the heat of a room, and how far its first level lies up in the narrowest region that holds it."""
        if not scene.waves:
            return []
        _nm = 1.0 if scene.length == "nm" else 1e3
        _mass = scene.waves["mass"] or next((_r.material.of.mass for _r in scene.regions if _r.material.of is not None and _r.material.permittivity is not None), 1.0)
        _wide = min((min(_r.bounds()[1] - _r.bounds()[0], _r.bounds()[3] - _r.bounds()[2]) for _r in scene.regions if _r.material.permittivity is not None and (not scene.waves["inside"] or _r.name in scene.waves["inside"])), default=None)
        _all = [(say("Mass reckoned with", "쓰는 질량"), f"{_mass:.3g}", "m₀"), (say("Wavelength at 25 meV", "25 meV 전자의 파장"), f"{2 * math.pi * math.sqrt(HBAR2_2M / _mass / 0.025) / _nm:.3g}", scene.length)]
        return _all + ([] if _wide is None else [(say(f"Level of a slit {_wide:g} wide", f"폭 {_wide:g} 우물의 바닥 준위"), f"{HBAR2_2M / _mass * (math.pi / (_wide * _nm)) ** 2:.3g}", "eV")])

    def _motion(self, scene):
        """How long its wave is where it comes in, and in each material it meets."""
        if not scene.comes:
            return []
        _c, _nm, _all = scene.comes, 1.0 if scene.length == "nm" else 1e3, []
        _by_hand = _c["wall"] is not None
        _first = scene.air.of.band if not _by_hand and scene.air.of is not None else 0.0
        for _name, _m, _more in {(_r.material.name, _r.material, _c["floor"].get(_r.name, 0.0)) for _r in scene.regions if _r.material.permittivity is not None and _r.name not in scene.volts and (not _by_hand or _r.name in _c["inside"])} | (set() if _by_hand else {(scene.air.name, scene.air, 0.0)}):
            if _m.of is None and not _by_hand:
                continue
            _mass = _c["mass"] or (_m.of.mass if _m.of is not None else 1.0)
            _e = _c["energy"] + _first - (0.0 if _by_hand else _m.of.band) - _more
            _all.append((_name, say("cannot move there", "움직일 수 없음"), "") if _e <= 0 else (_name + say(": wavelength", ": 파장"), f"{2 * math.pi * math.sqrt(HBAR2_2M / _mass / _e) / _nm:.3g}", scene.length))
        return sorted(set(_all))[:8]

    def _optics(self, scene):
        if not scene.beam:
            return []
        _um, _l = scene.beam["wavelength"] * (1e-3 if scene.length == "nm" else 1.0), scene.beam["wavelength"]
        _all = [(say("Energy of a photon", "광자의 에너지"), f"{1.239842 / _um:.4g}", "eV"), (say("Frequency", "진동수"), f"{299.792458 / _um:.4g}", "THz")]
        for _m in {_r.material.name: _r.material for _r in scene.regions}.values():
            _i = _m.light(_um) ** 0.5
            _all.append((_m.name, f"n {_i.real:.3g}, k {abs(_i.imag):.3g}", ""))
            if abs(_i.imag) > 1e-3:
                _all.append((say(f"Goes into {_m.name}", f"{_m.name} 속으로 드는 깊이"), f"{_l / (4 * math.pi * abs(_i.imag)):.3g}", scene.length))
        return _all

    def remarks(self, settings, scene):
        """What the script means in numbers, and what may be wrong with it."""
        _all, _dark = [], [_r.name for _r in scene.regions if _r.material.permittivity is None and _r.name not in scene.volts] if scene.powered else []
        if _dark:
            _all.append((say("No voltage, so it floats: ", "전압이 없어 떠 있는 도체: ") + ", ".join(dict.fromkeys(_dark)), False))
        if scene.beam and scene.most is not None:
            _um = scene.beam["wavelength"] * (1e-3 if scene.length == "nm" else 1.0)
            _n = max((abs((_r.material.light(_um) ** 0.5).real) for _r in scene.regions), default=1.0)
            if scene.most > scene.beam["wavelength"] / _n / 10:
                _all.append((say(f"The mesh is coarse for this light: a tenth of its wavelength inside is {scene.beam['wavelength'] / _n / 10:.3g} {scene.length}", f"이 빛에는 메시가 성깁니다: 물질 안 파장의 1/10 은 {scene.beam['wavelength'] / _n / 10:.3g} {scene.length} 입니다"), True))
        if not (scene.powered or scene.quantum or scene.beam):
            _all.append((say("Nothing is put on yet: a voltage, a wave or light", "아직 건 것이 없습니다: 전압, 파동, 빛 가운데 하나"), False))
        return _all
