"""The program of a structure under voltage, written as a deck: how long along x and y, which material from where to where, how many volts
on what. It shows the structure, its mesh, the potential and the field, along any line and along any interface."""
import dataclasses
import re

import numpy as np
from m00nny_utils.simulator import lines, program
from m00nny_utils.simulator.deck import Deck, DeckError, pair
from m00nny_utils.simulator.help import Help
from m00nny_utils.simulator.program import Example, Simulator, Tool, View
from m00nny_utils.simulator.sweep import Measure
from m00nny_utils.util.params import param
from m00nny_utils.util.units import prefixed, said
from m00nny_utils.util.words import say

from . import glyphs, materials, model
from .boxes import SIDES, Box
from .light import Plane, Space, index
from .materials import Material
from .passage import FINE, Passage, step_of
from .states import ELECTRON, States, going_round, inside_of, winding
from .tree import WaveTree


@dataclasses.dataclass(frozen=True)
class Stuff:
    """permittivity: relative, at rest; None: a conductor. of: what an electron finds there (materials.py), None where that is not known.
    optical: a table of light.py, or n + i k."""
    name: str
    permittivity: float = None
    of: Material = None
    optical: object = None

    def light(self, wavelength):
        """The permittivity at a wavelength in µm."""
        if self.optical is None:
            raise DeckError(say(f"{self.name}: no optical constants are known here; give them: material(.., n=.., k=..)", f"{self.name}: 광학 상수가 없습니다. material(.., n=.., k=..) 로 주십시오"))
        return (index(self.optical, wavelength) if isinstance(self.optical, str) else self.optical) ** 2


def material(permittivity=None, name="", affinity=None, mass=1.0, work=None, n=None, k=0.0):
    """One of one's own. permittivity: relative, at rest; none: a conductor. affinity: eV from the vacuum down to where an electron may be, mass:
    of it there, in its own; work: of a metal, eV. n, k: for light, at the wavelength that is asked."""
    if permittivity is not None and not permittivity >= 1:
        raise DeckError(say("a relative permittivity is 1 or more", "비유전율은 1 이상입니다"))
    _name = name or (f"{permittivity:g}" if permittivity is not None else "metal")
    _of = Material(_name, metal=work) if work is not None else Material(_name, mass=float(mass), band=-float(affinity)) if affinity is not None else None
    return Stuff(_name, None if permittivity is None else float(permittivity), _of, None if n is None else complex(n, k))


def _known():
    """{name: Stuff}: the numbers of materials.py and of the tables of light.py where they have them; the others are of the usual size."""
    _usual = lambda _n, _affinity, _mass: Material(_n, mass=_mass, band=-_affinity, source="usual")       # noqa: E731
    _all = {"air": (1.0, Material("air"), 1 + 0j), "vacuum": (1.0, Material("vacuum"), 1 + 0j), "oxide": (3.9, materials.silica, "silica"), "silica": (3.9, materials.silica, "silica"),
            "nitride": (7.5, _usual("nitride", 2.1, 0.4), "nitride"), "alumina": (9.0, _usual("alumina", 1.35, 0.4), "alumina"), "hafnia": (22.0, _usual("hafnia", 2.4, 0.2), "hafnia"),
            "silicon": (11.7, _usual("silicon", 4.05, 0.26), "silicon"), "gaas": (12.9, _usual("gaas", 4.07, 0.067), "gaas"),
            "cdse": (9.29, materials.cadmium_selenide, "cdse"), "cds": (8.28, materials.cadmium_sulfide, "cds"), "zns": (8.9, materials.zinc_sulfide, "zns"), "cspbbr3": (7.3, materials.cesium_lead_bromide, None),
            "polymer": (3.0, materials.polymer(), None), "pmma": (3.0, materials.polymer(name="pmma"), "pmma"), "cmc": (5.0, materials.cmc(), None), "pvp": (4.0, materials.pvp(), "pvp"), "water": (78.4, None, "water"),
            "metal": (None, None, None), "gold": (None, materials.gold, "gold"), "silver": (None, Material("silver", metal=4.3, source="usual"), "silver"), "copper": (None, Material("copper", metal=4.65, source="usual"), "copper"),
            "aluminium": (None, Material("aluminium", metal=4.2, source="usual"), "aluminium"), "tungsten": (None, Material("tungsten", metal=4.55, source="usual"), "tungsten"), "cnt": (None, Material("cnt", metal=4.66, source="Shan and Cho 2005"), None)}
    return {_n: Stuff(_n, *_v) for _n, _v in _all.items()}


STUFF = _known()

_TOP = say("# µm, V. Ctrl+Enter runs it.\n", "# 단위 µm, V. Ctrl+Enter 로 실행\n")
EXAMPLES = {_k: Example(_n, (_TOP if not _t.startswith("unit") else say("# Ctrl+Enter runs it.\n", "# Ctrl+Enter 로 실행\n")) + _t, glyphs.tips(_g)) for _k, _g, _n, _t in (
    ("post", "one", say("one post", "기둥 하나"), """size(x=20, y=30)
mesh(0.5, cylindrical=True)     """ + say("# turned about x = 0", "# x = 0 을 축으로 돌린 구조") + """

region("post", gold, x=(0, 0.5), y=(0, 10), round=0.05)
region("cup",  air,  x=(0, 0.35), y=(9.7, 10.2), round=0.1)

contact("bottom", 0)
contact("post", 0)
contact("top", 30)
"""),
    ("heights", "steps", say("a post, higher and higher", "기둥 높이 바꿔 보기"), """size(x=20, y=30)
mesh(0.8, cylindrical=True)

h = sweep(""" + say('"height"', '"높이"') + """, 2, 14, 13, unit="µm")      """ + say("# the graph below; click it", "# 아래 그래프. 눌러 보기") + """
region("post", gold, x=(0, 0.5), y=(0, h), round=0.1)

contact("bottom", 0)
contact("post", 0)
contact("top", 30)

measure(""" + say('"above the tip"', '"끝 바로 위"') + """, lambda s: s.field(0, h + 0.1), unit="V/µm")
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
    ("ring", "octagon", say("wave in a ring", "고리 안의 파동"), """unit("nm")
size(x=(-9, 9), y=(-9, 9))

circle("ring", cdse, diameter=14)
circle("hole", air, diameter=8)
# region("cut", air, x=(3, 8), y=(-0.5, 0.5))      """ + say("# take the # away: the ring is cut", "# 앞의 # 을 지우면 고리가 끊긴다") + """

wave("ring", about=(0, 0))      """ + say("# mass and wall as the materials have them", "# 질량과 벽은 재료의 값") + """
"""),
    ("barrier", "tip", say("electron through two barriers", "전자가 장벽 둘을 지난다"), """unit("nm")
size(x=(0, 8), y=(0, 16))
ambient(cdse)
side(left="repeat", right="repeat")      """ + say("# the layers go on without end", "# 층이 옆으로 끝없이 이어진다") + """

region("one", cds, y=(6, 7))
region("two", cds, y=(10, 11))

""" + say("# from above, with 0.1 eV of motion", "# 위에서, 운동에너지 0.1 eV") + """
electron(0.1, energies=(0.01, 0.4, 80))
view("chance", graph="spectrum")
"""),
    ("detour", "octagon", say("electron through a ring", "전자가 고리를 지난다"), """unit("nm")
size(x=(-18, 18), y=(-12.5, 12.5))

region("way", cdse, y=(-1.5, 1.5))
circle("ring", cdse, diameter=22)
circle("hole", air, diameter=15)

electron(0.5, side="left", inside=["way", "ring"], wall="ideal", about=(0, 0), energies=(0.38, 0.9, 80))
view("chance", graph="flux")
"""),
    ("posts", "octagon", say("electron on eight posts", "기둥 여덟에 부딪히는 전자"), """unit("nm")
size(x=(-9, 9), y=(-9, 9))

order = [1, 2, 3, 4, 1, 2, 3, 4]
for i in range(8):
    a = 2*pi * i / 8
    circle(f"p{i}", cdse, at=(5*cos(a), 5*sin(a)), diameter=2.4)

electron(0.5, mass=1, floor={f"p{i}": 3.8 - 0.1*n for i, n in enumerate(order)})      """ + say("# a higher post pulls more", "# 높은 기둥일수록 더 끌어당긴다") + """
view("beam", graph="angle")
"""),
    ("eight", "octagon", say("eight posts, 1234 1234", "기둥 여덟, 1234 1234"), """unit("nm")
size(x=(-8, 8), y=(-8, 8))

order = [1, 2, 3, 4, 1, 2, 3, 4]
for i in range(8):
    a = 2*pi * i / 8
    circle(f"p{i}", cdse, at=(5*cos(a), 5*sin(a)), diameter=3.7)

""" + say("# a higher post holds its wave lower: eV", "# 높은 기둥일수록 파동의 바닥이 낮다: eV") + """
wave([f"p{i}" for i in range(8)], about=(0, 0),
     floor={f"p{i}": -0.02 * n for i, n in enumerate(order)})
"""),
    ("light", "mutual", say("light on two bars", "금 막대 둘에 빛"), """size(x=(-6, 6), y=(-3, 5))

region("base", silicon, y=(-3, 0))
region("left_bar", gold, x=(-1.7, -0.1), y=(0, 0.3), round=0.05)
region("right_bar", gold, x=(0.1, 1.7), y=(0, 0.3), round=0.05)

light(10, polarization="p", spectrum=(8, 14, 25))      """ + say("# from above, µm", "# 위에서, µm") + """
"""),
    ("octet", "octagon", say("light on eight posts (3D)", "기둥 여덟에 빛 (3차원)"), """size(x=(-5, 5), y=(0, 9), z=(-5, 5))

region("ground", gold, y=(0, 1))
order = [1, 2, 3, 4, 1, 2, 3, 4]
for i in range(8):
    a = 2*pi * i / 8
    cylinder(f"p{i}", gold, at=(3*cos(a), 3*sin(a)), diameter=1, y=(1, 1 + 1.25*order[i]))

light(10, polarization="p")
"""),
    ("own", "own", say("mine", "내 것"), ""))}
VIEWS = {
    "strength": View(say("field", "전계"), say("Strength of the field", "전계의 세기"), "", "", "", True, glyphs.show("strength"), "V/µm"),
    "potential": View(say("potential", "전위"), say("Potential", "전위"), "", "", "", False, glyphs.show("potential"), "V"),
    "structure": View(say("structure", "구조"), say("Relative permittivity; dark: conductors", "비유전율. 검은 곳은 도체"), "", "", "", True, glyphs.tips("whole"))}
VIEWS |= {
    "chance": View(say("chance", "확률"), say("How likely the particle is there", "그 자리에 있을 확률"), say("none", "없음"), "", say("most", "가장 큼"), True, glyphs.show("chance")),
    "phase": View(say("phase", "위상"), say("Phase of the wave or of the light", "파동이나 빛의 위상"), "", "", "", False, glyphs.show("wave"), "π")}
VIEWS |= {
    "glow": View(say("light", "빛"), say("|E|² against the light that comes in", "빛의 세기 |E|² (들어온 빛 = 1)"), "", "", "", True, glyphs.show("energy")),
    "beam": View(say("moving", "움직임"), say("The field of the light, as it moves", "빛의 장, 움직이는 그대로"), "", "", "", False, glyphs.show("wave"))}
NO_LIGHT = say("no light is written: light(10, polarization=\"p\")", "빛을 적지 않았습니다: light(10, polarization=\"p\")")
NOTHING_ON = say("no voltage is put on: contact(\"top\", 10)", "건 전압이 없습니다: contact(\"top\", 10)")
NO_WAVE = say("no electron is written: wave() that stays, electron(0.3) that comes in", "전자를 적지 않았습니다: 머무는 wave(), 들어오는 electron(0.3)")
COMES = {"chance": say("|ψ|² against the wave that comes in", "|ψ|² (들어온 파동 = 1)"), "beam": say("The wave of the electron, as it moves", "전자의 파동, 움직이는 그대로"), "phase": say("Phase of the wave", "파동의 위상")}
ALL_BACK = say("At this energy no way in is open: all of it is thrown back", "이 에너지로는 들어갈 수 있는 길이 없어 모두 되돌아갑니다")
TOOLS = {"select": Tool(say("select", "선택"), glyphs.standard("select")), "zoom": Tool(say("zoom in", "확대"), glyphs.tips("tip")), **{_k: Simulator.TOOLS[_k] for _k in ("box", "circle", "line", "erase")}, "circle": Tool(say("circle", "원"), glyphs.standard("circle"))}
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
        'unit("nm")\n' + say("What the lengths are in; µm where nothing is said.", "길이의 단위. 적지 않으면 µm."),
        'wave("ring", about=(0, 0))\nwave("ring", mass=0.13, wall=3)\nwave(["a", "b"], floor={"a": 0, "b": -0.1})\n' + say(
            "The waves of an electron. Its mass and how high the wall is are those of the materials (mass, affinity), and levels are counted from the vacuum; metals are closed to it. With wall, eV or \"ideal\", it is held in the regions that are named, by such a wall. floor: eV more, of a region; states: how many. The voltages push on it. about: the point that a ring is closed round.",
            "전자의 파동. 질량과 벽의 높이는 재료의 값(유효질량, 전자친화도)이고 준위는 진공에서 잽니다. 금속에는 들어가지 않습니다. wall 에 eV 나 \"ideal\" 을 주면 이름을 댄 영역 안에 그 벽으로 가둡니다. floor 는 영역에 더하는 eV, states 는 몇 개. 건 전압도 작용합니다. about 은 고리가 둘러싼 점."),
        'electron(0.3, side="top", energies=(0.1, 0.5, 60))\nelectron(0.3, side="left", inside="way", wall="ideal", about=(0, 0))\n' + say(
            "An electron that comes in from a side with so much energy of motion. Where it cannot be at the sides beside its way, that is a guide, and channel says which wave of the cross-section comes; with side(left=\"repeat\", right=\"repeat\") a lattice; else what stands there scatters it. mass, wall, floor and the voltages are as for wave. energies: from, to, how many. about, flux: through a ring in a guide, in h/e.",
            "한 변에서 그만한 운동에너지로 들어오는 전자. 길의 옆변에 전자가 있을 수 없으면 통로로 보고, channel 이 단면의 몇 번째 파동인지 고릅니다. side(left=\"repeat\", right=\"repeat\") 면 격자, 그 밖에는 서 있는 것이 전자를 흩뜨립니다. mass, wall, floor 와 건 전압은 wave 와 같습니다. energies 는 어디부터, 어디까지, 몇 개. about 과 flux 는 통로 안 고리를 지나는 자속(h/e)."),
        'light(10, angle=0, polarization="p", spectrum=(8, 14, 25))\n' + say(
            "Light from above: wavelength, degrees, and which way E is: p in the picture, s across it. Permittivity and loss are those of the materials at that wavelength. spectrum: from, to, how many. side(left=\"repeat\", right=\"repeat\") makes a lattice. With z it is solved in three dimensions, straight from above.",
            "위에서 오는 빛: 파장, 각도, E 의 방향(p 는 그림 안, s 는 그림에 수직). 유전율과 손실은 그 파장에서 재료의 값입니다. spectrum 은 어디부터, 어디까지, 몇 개. side(left=\"repeat\", right=\"repeat\") 면 격자. z 가 있으면 3차원으로 풀고, 이때는 바로 위에서만 옵니다."),
        'material(3.4, affinity=2, mass=0.5, n=1.5, k=0.01)\nmaterial(work=5.1, n=12, k=60)\n' + say(
            "One of your own: permittivity at rest, electron affinity (eV) and mass, n and k of light; with work alone a metal.",
            "직접 만드는 재료: 정지 유전율, 전자친화도(eV)와 질량, 빛의 n 과 k. work 만 주면 금속."),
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
    tool: str = param("select", choices=tuple(TOOLS), names=[_t.name for _t in TOOLS.values()], tiles=True, glyph=lambda _c: TOOLS[_c].glyph or glyphs.standard(_c), group="bar", label=say("A drag", "끌면"),
                      help="What a drag on the picture does; a box, a circle or a line becomes a line of the script")
    colors: str = program.colors()
    most: float = program.most()
    seen: str = param("", group="result", more=True, label=say("Part that is seen: x0, x1, y0, y1", "보이는 부분: x0, x1, y0, y1"), help="Empty: all of the box")
    mesh: bool = param(False, group="result", label=say("Mesh", "메시"))
    levels: bool = param(True, group="result", label=say("Lines of equal potential", "등전위선"))
    names: bool = param(True, group="result", label=say("Names and voltages", "이름과 전압"))
    graph: str = param("interface", choices=("across", "up", "interface", "flux", "spectrum", "angle", "sweep"), names=[say("along x, at a height", "x 를 따라 (가로로 자름)"), say("along y, at an x", "y 를 따라 (세로로 자름)"), say("along an interface", "계면을 따라"), say("against a flux through the ring", "고리를 지나는 자속에 따라"), say("spectrum: by wavelength, or by the energy of the electron", "스펙트럼: 빛의 파장, 전자의 에너지"), say("where the electron goes, by angle", "전자가 흩어지는 방향"), say("against the sweep of the script", "sweep 에 따른 값")], group="result", label=say("Curve", "아래 곡선"))
    state: int = param(1, low=1, high=24, group="result", label=say("State", "몇 번째 상태"), help="Of the wave, from the lowest")
    cut: float = param(0.0, group="result", step=0.001, label=say("Cut at", "자르는 자리"), help="Or click the picture")
    surface: str = param("", group="result", label=say("Interface of the region", "계면을 볼 영역"), help="Its name; empty: the last conductor of the script")
    depth: float = param(0.0, group="result", step=0.01, label=say("Cut at z", "자르는 z"), help="Of a box in three dimensions")
    above: bool = param(False, group="result", label=say("Seen from above", "위에서 보기"), help="Of a box in three dimensions: x and z, cut at a height")
    height: float = param(0.0, group="result", step=0.01, label=say("Cut at the height y", "자르는 높이 y"), help="Of what is seen from above")


class Structure(Deck):
    WORDS = (*Deck.WORDS, "contact", "side", "mesh", "refine", "ambient", "unit", "wave", "electron", "light")
    NAMES = {**STUFF, "material": material}
    LOW, SIDE, SIDES = 0.0, 1.0, SIDES
    ALSO = {"contact": "voltage electrode potential ground bias 전압 전극 전위 접지 바이어스", "side": "boundary edge open mirror repeat periodic 경계 경계조건 주기 거울 변", "mesh": "grid resolution fine 격자 해상도 메시",
            "refine": "grid finer resolution local 격자 촘촘 세밀", "ambient": "air vacuum water around 주변 공기 진공 매질", "unit": "nm um length 단위 길이 나노", "light": "optics wavelength laser plasmon infrared 빛 광학 파장 레이저 플라즈몬 적외선",
            "electron": "transmission tunneling scattering reflection barrier beam incident conductance resonance 전자 투과 산란 반사 터널 터널링 장벽 입사 공명 전도 파동함수 슈뢰딩거",
            "wave": "electron schrodinger wavefunction quantum state level tunnel orbital 전자 파동 파동함수 슈뢰딩거 양자 준위 상태 확률"}
    HELP = {
        "measure": Help('measure("‹charge›")', say("What is drawn against the sweep: \"field\", \"charge\", \"levels\", \"light\", \"passage\", or your own: measure(\"tip\", lambda s: s.field(3, 10), unit=\"V/µm\")",
                                                   "sweep 에 대해 그릴 값: \"field\"(가장 센 전계), \"charge\"(전하), \"levels\"(준위), \"light\"(빛), \"passage\"(전자의 투과). 내 것은 measure(\"끝\", lambda s: s.field(3, 10), unit=\"V/µm\")"),
                        what=say("s has field(x, y), volts(x, y), charge(\"name\"), levels, light, electron.passed", "s 에는 field(x, y), volts(x, y), charge(\"이름\"), levels, light, electron.passed 가 있습니다"), unit=say("of what is measured", "잰 값의 단위")),
        "contact": Help('contact("‹name›", ‹0›)', say("Volts on a region or on a side of the box.", "영역이나 상자의 변에 전압을 겁니다."), name=say("a region, or a side: left, right, bottom, top, front, back", "영역, 또는 변: left, right, bottom, top, front, back"), volts="V"),
        "side": Help('side(left="‹mirror›", right="‹mirror›")', say("What a side without a contact is.", "접점이 없는 변을 어떻게 볼지."), **dict.fromkeys(SIDES, say('"open", "mirror" or "repeat"', '"open"(열림), "mirror"(거울), "repeat"(되풀이)'))),
        "mesh": Help("mesh(‹0.2›)", say("The largest cell; edges are finer by themselves.", "가장 큰 칸. 모서리는 알아서 촘촘해집니다."), step=say("in the unit of the lengths", "길이의 단위로"), cylindrical=say("True: turned about x = 0", "True 면 x = 0 둘레로 돌린 구조")),
        "refine": Help("refine(step=‹0.01›, x=(‹1›, ‹2›), y=(‹4›, ‹5›))", say("Finer cells from where to where.", "어디부터 어디까지 칸을 더 잘게."), step=say("the largest cell there", "거기서 가장 큰 칸"), x=say("(from, to)", "(어디부터, 어디까지)"), y=say("(from, to)", "(어디부터, 어디까지)"), z=say("(from, to)", "(어디부터, 어디까지)")),
        "ambient": Help("ambient(‹water›)", say("What is where nothing stands.", "아무것도 없는 곳의 재료."), material=say("air where nothing is said", "적지 않으면 air")),
        "unit": Help('unit("‹nm›")', say("What the lengths are in.", "길이의 단위."), length=say('"nm" or "µm"', '"nm" 또는 "µm"')),
        "wave": Help('wave("‹ring›", about=(‹0›, ‹0›))', say("The waves of an electron in the structure.", "구조 안에 서는 전자의 파동."), inside=say("the regions that hold it, where a wall is given", "wall 을 줄 때, 가두는 영역"), mass=say("against a free electron's; left out: the material's", "자유 전자에 대한 질량. 빼면 재료의 값"),
                     wall=say('eV, or "ideal"; left out: the affinities of the materials', 'eV 또는 "ideal". 빼면 재료의 전자친화도'), floor=say('{"region": eV more}', '{"영역": 더할 eV}'), states=say("how many, 1 to 24", "몇 개, 1 ~ 24"), about=say("(x, y) that the ring goes round", "고리가 둘러싼 점 (x, y)")),
        "electron": Help('electron(‹0.3›, side="‹top›")', say("An electron that comes in from a side: what passes, what is thrown back, where it is scattered.", "한 변에서 들어오는 전자. 얼마나 투과하고 되돌아가고 흩어지는지."), energy=say("of its motion where it comes in, eV", "들어오는 곳에서의 운동에너지, eV"),
                         side=say('"top", "left", "right" or "bottom"', '"top"(위), "left"(왼쪽), "right"(오른쪽), "bottom"(아래)'), angle=say("degrees from straight in; not in a guide with walls", "수직에서 기운 도. 옆이 막힌 길에서는 0"), channel=say("in a guide: which wave of its cross-section, from the lowest", "옆이 막힌 길에서: 단면의 몇 번째 파동으로 들어오는지"),
                         energies=say("(from, to, how many): the spectrum", "(어디부터, 어디까지, 몇 개): 스펙트럼"), inside=say("the regions that it may be in, where a wall is given", "wall 을 줄 때, 전자가 있을 수 있는 영역"), mass=say("against a free electron's; left out: the material's", "자유 전자에 대한 질량. 빼면 재료의 값"),
                         wall=say('eV, or "ideal"; left out: the affinities of the materials', 'eV 또는 "ideal". 빼면 재료의 전자친화도'), floor=say('{"region": eV more}', '{"영역": 더할 eV}'), about=say("(x, y) that a ring goes round: a flux is put there", "고리가 둘러싼 점 (x, y). 자속을 넣는 곳"), flux=say("through that point, in quanta h/e", "그 점을 지나는 자속, h/e 단위")),
        "light": Help('light(‹10›, polarization="‹p›")', say("Light from above, on the materials as they are at that wavelength.", "위에서 오는 빛. 재료의 그 파장에서의 값으로 풉니다."), wavelength=say("in the unit of the lengths", "길이의 단위로"), angle=say("degrees from straight down", "수직에서 기운 도"),
                      polarization=say('"p": E in the picture, "s": across it', '"p": E 가 그림 안, "s": 그림에 수직'), spectrum=say("(from, to, how many)", "(어디부터, 어디까지, 몇 개)")),
        "material": Help("material(‹3.4›)", say("A material of your own.", "직접 만드는 재료."), permittivity=say("at rest", "정지 유전율"), name=say("what it is called", "이름"), affinity=say("electron affinity, eV", "전자친화도, eV"), mass=say("of an electron in it, against a free one's", "전자의 유효질량"), work=say("work function, eV: a metal", "일함수, eV. 주면 금속"),
                         n=say("refractive index", "굴절률"), k=say("extinction", "소멸계수")),
    }

    @classmethod
    def tell(cls, name):
        _s = STUFF.get(name)
        if _s is None:
            return say("one of your own", "직접 만드는 재료") if name == "material" else ""
        _all = [say("a conductor", "도체") if _s.permittivity is None else f"ε {_s.permittivity:.3g}"]
        if _s.of is not None and _s.permittivity is not None:
            _all.append(say(f"affinity {abs(_s.of.band):.3g} eV, mass {_s.of.mass:.3g}", f"전자친화도 {abs(_s.of.band):.3g} eV, 질량 {_s.of.mass:.3g}"))
        if isinstance(_s.optical, str):
            _all.append(say("light: measured n, k", "빛: 측정값 있음"))
        return ", ".join(_all)

    def __init__(self, *_, **__):
        self.volts, self.sides, self.most, self.cylindrical, self.finer, self.air = {}, {}, None, False, [], STUFF["air"]
        self.length, self.waves, self.beam, self.comes = "µm", None, None, None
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

    def unit(self, length):
        """What the lengths are in."""
        if length not in ("µm", "um", "nm"):
            raise DeckError(say('unit("nm") or unit("µm")', 'unit("nm") 또는 unit("µm")'))
        self.length = "nm" if length == "nm" else "µm"

    def wave(self, inside=(), mass=None, wall=None, floor=None, states=8, about=None):
        """The waves of an electron: among the materials as they are, or held in regions by a wall of one's own."""
        _names = [inside] if isinstance(inside, str) else list(inside)
        for _n in (*_names, *(floor or {})):
            self.named(_n)
        if (mass is not None and not mass > 0) or not (wall is None or wall == "ideal" or wall > 0) or not 1 <= states <= 24:
            raise DeckError(say('a mass is above 0, a wall is eV above 0 or "ideal", and there are 1 to 24 states', '질량은 0보다 크고, 벽은 0보다 큰 eV 나 "ideal", 상태는 1 ~ 24개입니다'))
        if wall is not None and not _names:
            raise DeckError(say('with a wall, say in which regions: wave("ring", wall=3)', '벽을 줄 때는 어느 영역인지도 적습니다: wave("ring", wall=3)'))
        self.waves = {"inside": set(_names), "mass": mass, "wall": wall, "floor": dict(floor or {}), "states": int(states), "about": about and tuple(map(float, about))}

    def electron(self, energy, side="top", angle=0.0, channel=1, energies=None, inside=(), mass=None, wall=None, floor=None, about=None, flux=0.0):
        """One that comes in from a side with so much energy of motion, eV: among the materials as they are, or in regions with a wall of one's own."""
        _names = [inside] if isinstance(inside, str) else list(inside)
        for _n in (*_names, *(floor or {})):
            self.named(_n)
        if not energy > 0 or side not in ("top", "left", "right", "bottom") or not -85 <= angle <= 85 or not channel >= 1:
            raise DeckError(say('as in: electron(0.3, side="top", angle=0): eV above 0, from top, left, right or bottom', '이렇게 씁니다: electron(0.3, side="top", angle=0). 에너지는 0보다 큰 eV, 변은 top, left, right, bottom'))
        if (mass is not None and not mass > 0) or not (wall is None or wall == "ideal" or wall > 0):
            raise DeckError(say('a mass is above 0, a wall is eV above 0 or "ideal"', '질량은 0보다 크고, 벽은 0보다 큰 eV 나 "ideal" 입니다'))
        if wall is not None and not _names:
            raise DeckError(say('with a wall, say in which regions: electron(0.3, inside="way", wall="ideal")', '벽을 줄 때는 어느 영역인지도 적습니다: electron(0.3, inside="way", wall="ideal")'))
        if flux and about is None:
            raise DeckError(say("a flux goes through a point: about=(0, 0)", "자속은 지나는 점을 함께 적습니다: about=(0, 0)"))
        _all = None
        if energies is not None:
            _a, _b = pair(tuple(energies)[:2], "energies")
            if not _a > 0:
                raise DeckError(say("energies are above 0", "에너지는 0보다 커야 합니다"))
            _all = np.linspace(_a, _b, int(energies[2]) if len(energies) > 2 else 60)
        self.comes = {"energy": float(energy), "side": side, "angle": float(angle), "channel": int(channel), "energies": _all, "inside": set(_names), "mass": mass, "wall": wall, "floor": dict(floor or {}),
                      "about": about and tuple(map(float, about)), "flux": float(flux)}

    @property
    def quantum(self):
        """What is said of an electron: one that stays or one that comes."""
        return self.comes or self.waves

    def light(self, wavelength, angle=0.0, polarization="p", spectrum=None):
        """From above: a wavelength in the unit of the lengths, degrees, "p" (E in the picture) or "s" (across it)."""
        if not wavelength > 0 or polarization not in ("p", "s") or not -89 <= angle <= 89:
            raise DeckError(say('as in: light(10, angle=0, polarization="p"); p has E in the picture, s across it', '이렇게 씁니다: light(10, angle=0, polarization="p"). p 는 E 가 그림 안, s 는 그림에 수직'))
        _all = None
        if spectrum is not None:
            _a, _b = pair(tuple(spectrum)[:2], "spectrum")
            _all = np.linspace(_a, _b, int(spectrum[2]) if len(spectrum) > 2 else 25)
        self.beam = {"wavelength": float(wavelength), "angle": float(angle), "polarization": polarization, "spectrum": _all}

    def done(self):
        if not self.text.strip():
            return
        if not self.sizes:
            raise DeckError(say("the size is missing: size(x=20, y=15)", "크기가 없습니다: size(x=20, y=15)"))
        if self.cylindrical and ("z" in self.sizes or self.sizes["x"][0] != 0):
            raise DeckError(say("cylindrical: x begins at 0, and there is no z", "cylindrical 이면 x 는 0 에서 시작하고 z 는 없습니다"))
        if "z" not in self.sizes and any(_r.stands or _r.along for _r in self.regions):
            raise DeckError(say("a cylinder, or a region with z, needs z in size(..)", "cylinder 나 z 가 있는 영역에는 size(..) 에도 z 가 있어야 합니다"))
        if self.waves and self.comes:
            raise DeckError(say("an electron that stays (wave) or one that comes (electron): one of the two in a script", "머무는 전자(wave)와 들어오는 전자(electron)는 한 스크립트에 하나만 적습니다"))
        if self.quantum and ("z" in self.sizes or self.cylindrical):
            raise DeckError(say("a wave is solved in the plane: no z, not cylindrical", "파동은 평면에서만 풉니다: z 와 cylindrical 없이"))
        if self.waves and self.waves["about"] and any(_r.depth(*map(np.asarray, self.waves["about"])) > 0 for _r in self._open()):
            raise DeckError(say("about is a point that the wave cannot be at, such as the middle of a hole", "about 은 구멍 가운데처럼 파동이 있을 수 없는 점이어야 합니다"))
        if self.comes and any(_v == "mirror" for _v in self.sides.values()):
            raise DeckError(say("for an electron that comes in, the sides beside its way are open or repeat", "들어오는 전자에는 옆변이 열려 있거나 repeat 이어야 합니다"))
        if self.quantum and self.quantum["wall"] is None:
            for _s in (self.air, *(_r.material for _r in self.regions if _r.name not in self.volts)):
                if _s.of is None:
                    raise DeckError(say(f"{_s.name}: what an electron finds in it is not known here; give material(.., affinity=.., mass=..), or a wall: wall=3",
                                        f"{_s.name}: 전자에 대한 물성이 없습니다. material(.., affinity=.., mass=..) 로 주거나 벽을 적으십시오: wall=3"))
        if self.beam:
            if self.cylindrical:
                raise DeckError(say("light is solved in the plane or with z, not cylindrical", "빛은 평면이나 3차원으로 풉니다. cylindrical 은 안 됩니다"))
            if any(_v == "mirror" for _v in self.sides.values()) or any(self.sides.get(_s) == "repeat" for _s in ("bottom", "top")):
                raise DeckError(say("for light a side is open, or left and right (front and back) repeat", "빛에는 열린 변이거나, 왼쪽 · 오른쪽(앞 · 뒤)의 repeat 만 됩니다"))
            if "z" in self.sizes and self.beam["angle"]:
                raise DeckError(say("in three dimensions light comes straight down: angle=0", "3차원에서 빛은 바로 위에서만 옵니다: angle=0"))
            self.lit_by(self.beam["wavelength"])
        for _a, _b in (("left", "right"), ("bottom", "top"), ("front", "back")):
            if (self.sides.get(_a) == "repeat") != (self.sides.get(_b) == "repeat"):
                raise DeckError(say(f"repeat is of both sides: {_a} and {_b}", f"repeat 은 양쪽 함께입니다: {_a}, {_b}"))

    def _open(self):
        """The regions of the wave that are uppermost at the point it goes round."""
        _at = [np.asarray(_v) for _v in self.waves["about"]]
        _there = [_r for _r in self.regions if _r.depth(*_at) > 0][-1:]
        return [_r for _r in _there if _r.name in self.waves["inside"]]

    @property
    def powered(self):
        """Whether any voltage is said."""
        return bool(self.volts) or any(isinstance(_v, float) for _v in self.sides.values())

    def lit_by(self, wavelength):
        """[(region, its permittivity)] and that of what is round them, at a wavelength."""
        _um = wavelength * (1e-3 if self.length == "nm" else 1.0)
        return [(_r, _r.material.light(_um)) for _r in self.regions], self.air.light(_um)

    def lit(self, wavelength):
        """The Plane or the Space of the light at a wavelength."""
        _parts, _ground = self.lit_by(wavelength)
        _around, _into = self.sides.get("left") == "repeat", self.sides.get("front") == "repeat"
        if "z" in self.sizes:
            return Space(self.sizes, _parts, _ground, wavelength, self.beam["polarization"], (_around, _into), self.most, threads=model.WORKERS)
        return Plane(self.sizes, _parts, _ground, wavelength, self.beam["angle"], self.beam["polarization"], _around, self.most, self.finer)

    def standing(self, box):
        """The States of the wave, on the potential that the box has (None: no voltage)."""
        _faces, _open, _u, _mass = self._ground(self.waves, box, self.most or max(_b - _a for _a, _b in self.sizes.values()) / 300)
        return States(_faces, lambda x, y: _open, None if self.waves["wall"] in (None, "ideal") else self.waves["wall"], lambda x, y: _u, self._scale, lambda x, y: _mass)

    def coming(self, box):
        """The Passage of the electron that comes in, with cells as small as its shortest wave asks for."""
        _w, _side = self.comes, max(_b - _a for _a, _b in self.sizes.values())
        _most, _from = max([_w["energy"], *(_w["energies"] if _w["energies"] is not None else ())]), _w["side"]
        _, _open, _u, _mass = self._ground(_w, box, _side / 80)
        _edge = {"left": (slice(None), 0), "right": (slice(None), -1), "bottom": (0, slice(None)), "top": (-1, slice(None))}[_from]
        _can = _open[_edge] > 0
        _low = _u[_edge][_can].min() if _can.any() else 0.0
        _short = 2 * np.pi / np.sqrt(max(float((_mass * (_low + _most - _u))[_open > 0].max(initial=0)), 1e-12) / self._scale)
        _step = self.most or min(_side / 160, _short / FINE)
        while True:
            _faces, _open, _u, _mass = self._ground(_w, box, _step)
            if self.most or _open.size < 260_000:
                break
            _step *= 1.2
        if _step > _short / 4:
            _n = f"{_short:.2g} {self.length}"
            raise DeckError(say(f"its shortest wave is {_n}, too short for a box of {_side:g} {self.length}: a smaller box, or finer cells with mesh(..)", f"전자의 가장 짧은 파장이 {_n} 라서 {_side:g} {self.length} 상자로는 풀 수 없습니다. 상자를 줄이거나 mesh(..) 로 칸을 줄이십시오"))
        if _w["wall"] not in (None, "ideal"):
            _u, _open = _u + step_of(_faces, _open, _w["wall"]), np.ones(_open.shape)
        _around = self.sides.get("bottom" if _from in ("left", "right") else "left") == "repeat"
        _way = Passage(_faces, _open, _u, _mass, self._scale, _from, "repeat" if _around else None, _w["energy"], _w["angle"], _w["flux"], _w["about"])
        _way.short, _way.step = _short, _step
        return _way

    @property
    def _scale(self):
        return ELECTRON / (1 if self.length == "nm" else 1e6)

    def _ground(self, _w, box, step):
        """What an electron finds: (faces, how deep in the open part, U in eV, mass), [y][x]."""
        _side = max(_b - _a for _a, _b in self.sizes.values())
        _mesh = Box(self.sizes, [(_r, _r.material.permittivity, self.volts.get(_r.name)) for _r in self.regions], dict.fromkeys(("left", "right", "bottom", "top"), 0.0), 1.0, step, self.finer)
        _faces = _mesh.faces["x"], _mesh.faces["y"]
        _wide, _high = np.diff(_faces[0])[None, :], np.diff(_faces[1])[:, None]
        _x, _y = _mesh.middles["x"][None, :], _mesh.middles["y"][:, None]
        _by_hand = _w["wall"] is not None
        _metal = lambda _r: _r.name in self.volts or _r.material.permittivity is None       # noqa: E731
        _u = np.zeros((_y.size, _x.size)) if box is None else -box.at(box.volts, *np.broadcast_arrays(_x, _y))
        _mass = np.ones(_u.shape)
        if not _by_hand:
            _u, _mass = _u + self.air.of.band, _mass * self.air.of.mass
        _open = np.full(_u.shape, 1e3 * _side)
        _band = np.full(_u.shape, 0.0 if _by_hand else self.air.of.band)
        for _r in self.regions:
            _d = np.broadcast_to(_r.depth(_x, _y), _u.shape)
            if _metal(_r) and not _by_hand:
                _open = np.minimum(_open, -_d)
                continue
            _open = np.maximum(_open, _d)
            _ry, _rx = np.gradient(_d, _y[:, 0], _x[0])
            _part = np.clip(0.5 + _d / np.maximum(np.abs(_rx) * _wide + np.abs(_ry) * _high, 1e-9 * _wide.min()), 0, 1)
            _to = (0.0 if _by_hand else _r.material.of.band) + _w["floor"].get(_r.name, 0.0)
            _u += _part * (_to - _band)
            _band += _part * (_to - _band)
            if not _by_hand:
                _mass += _part * (_r.material.of.mass - _mass)
        if _w["mass"] is not None:
            _mass[:] = _w["mass"]
        elif _by_hand:                          # that of what it is held in
            _mass[:] = next((_r.material.of.mass for _r in self.regions if _r.name in _w["inside"] and _r.material.of is not None and _r.material.permittivity is not None), 1.0)
        if _by_hand:
            _parts = [(_r, _r.name in _w["inside"]) for _r in self.regions]
            _open = inside_of(_parts, _x, _y)
        return _faces, _open, _u, _mass

    def box(self):
        _parts = [(_r, _r.material.permittivity, self.volts.get(_r.name)) for _r in self.regions]
        _sides = {**self.sides, **({"left": "mirror"} if self.cylindrical else {})}
        return Box(self.sizes, _parts, _sides, self.air.permittivity or 1.0, self.most, self.finer, self.cylindrical, model.WORKERS)


@dataclasses.dataclass
class Met:
    deck: Structure
    box: Box
    states: States = None
    energies: np.ndarray = None                 # eV
    waves: np.ndarray = None
    light: object = None                        # the Lit at the wavelength that is asked
    solved: object = None                       # its Plane or Space
    spectrum: list = None                       # [(wavelength, Lit)]
    turned: tuple = None                        # (fluxes in quanta, energies [flux][level]), or what passes at each
    way: Passage = None                         # of an electron that comes in
    gone: object = None                         # its Passed
    passages: list = None                       # [(eV, Passed)]


class Probe:
    """What a script measures with: s.field(x, y), s.volts(x, y), s.charge("gate"), s.levels[0], s.light.absorbed, s.electron.passed."""

    def __init__(self, met):
        self.met, self.levels, self.light, self.electron = met, met.energies, met.light, met.gone

    def _box(self):
        if self.met.box is None:
            raise DeckError(NOTHING_ON)
        return self.met.box

    def field(self, x, y, z=None):
        _b = self._box()
        return float(_b.at(np.sqrt((_b.strength()[0] ** 2).sum(0)), *(None if _v is None else np.array([float(_v)]) for _v in (x, y, z)), _b._metal)[0])

    def volts(self, x, y, z=None):
        _b = self._box()
        return float(_b.at(_b.volts, *(None if _v is None else np.array([float(_v)]) for _v in (x, y, z)))[0])

    def charge(self, name):
        """C, or C for each µm of depth."""
        _all = charges(self.met)[0]
        if name not in _all:
            raise DeckError(say(f"there is no conductor '{name}'; there are ", f"'{name}' 이라는 도체가 없습니다. 있는 것: ") + ", ".join(_all))
        return _all[name]


def charges(met):
    """({name: C}, the unit)."""
    _b, _whole = met.box, "z" in met.box.axes or met.box.round
    _one = 1e-3 if met.deck.length == "nm" and _whole else 1.0
    return {_n: _v * _one for _n, _v in _b.charge().items()}, "C" if _whole else "C/µm"


class StructureProgram(WaveTree, Simulator):
    MEASURES = {"field": say("the strongest field", "가장 센 전계"), "charge": say("the charge on each conductor", "도체마다의 전하"), "levels": say("the lowest levels of the wave", "파동의 낮은 준위"), "passage": say("what passes of the electron", "전자가 투과하는 몫"), "light": say("shares of the light, or widths", "빛의 몫, 또는 폭")}
    NAME, TITLE = "wavefield", say("Fields and waves in a structure", "구조 안의 전계와 파동")
    DESCRIPTION = "A structure written as a deck (size, region, contact): its potential and field, the waves of an electron in it, light on it."
    X_LABEL, Y_LABEL = "x (µm)", ""
    EXAMPLES, VIEWS, TOOLS, GROUPS, FIRST, SCRIPT, PANEL = EXAMPLES, VIEWS, TOOLS, GROUPS, "post", ".py", 520
    Settings, Scene = Settings, Structure
    LOOKS = Simulator.LOOKS | {"seen", "mesh", "levels", "names", "graph", "cut", "surface", "depth", "state", "above", "height", "colors", "most"}
    ERRORS = (*Simulator.ERRORS, np.linalg.LinAlgError, MemoryError)
    SIZE = 1480, 960

    # ── what is computed ──

    def play(self, settings, scene, before):
        if not scene.sizes:
            raise DeckError(say('nothing is written yet: size(x=.., y=..), region(..), contact(..)', '아직 적힌 것이 없습니다: size(x=.., y=..), region(..), contact(..)'))
        _met = Met(scene, scene.box().solve() if scene.powered or not (scene.quantum or scene.beam) else None)
        yield _met, 0.0
        if scene.beam:
            _solved = scene.lit(scene.beam["wavelength"])
            _met = dataclasses.replace(_met, light=_solved.solve(), solved=_solved)
            yield _met, 0.0
        if scene.waves:
            _s = scene.standing(_met.box)
            _e, _w = _s.solve(scene.waves["states"])
            _met = dataclasses.replace(_met, states=_s, energies=_e, waves=_w)
            yield _met, 0.0
            if scene.waves["about"]:
                _half = np.linspace(0, 0.5, 6)
                _of = np.array([_e[:6], *(_s.solve(len(_e[:6]), _f, scene.waves["about"])[0] for _f in _half[1:])])       # one quantum on, all is as it was
                _met = dataclasses.replace(_met, turned=(np.concatenate([_half, 1 - _half[-2::-1]]), np.concatenate([_of, _of[-2::-1]])))
                yield _met, 0.0
        if scene.comes:
            _c, _way = scene.comes, scene.coming(_met.box)
            _met = dataclasses.replace(_met, way=_way, gone=_way.solve(_c["energy"], _c["channel"]))
            yield _met, 0.0
            if _c["energies"] is not None:
                _all = []
                for _e in _c["energies"]:
                    _all.append((_e, dataclasses.replace(_way.solve(_e, _c["channel"]), wave=None)))
                    _met = dataclasses.replace(_met, passages=list(_all))
                    yield _met, 0.0
            if _c["about"] and _way.beside == "closed":
                _half = np.linspace(0, 0.5, 21)
                _of = []
                for _f in _half:                # at one quantum all is as it was, and at one less it is the mirror of it
                    _way.flux = _f
                    _g = _way.solve(_c["energy"], _c["channel"])
                    _of.append((_g.passed, _g.whole))
                _way.flux = _c["flux"]
                _of = np.array(_of)
                _met = dataclasses.replace(_met, turned=(np.concatenate([_half, 1 - _half[-2::-1]]), np.concatenate([_of, _of[-2::-1]])))
                yield _met, 0.0
        if scene.beam and scene.beam["spectrum"] is not None:
            _all = []
            for _l in scene.beam["spectrum"]:
                _all.append((_l, scene.lit(_l).solve()))
                yield dataclasses.replace(_met, spectrum=list(_all)), 0.0

    # ── what a sweep draws ──

    def usual(self, scene):
        return ("light",) if scene.beam else ("levels",) if scene.waves else ("passage",) if scene.comes else ("field",)

    def settled(self, settings, scene, cancelled):
        for _met, _ in self.play(settings, scene, None):        # what comes after these, a spectrum or a flux, is not measured
            if cancelled() or ((_met.light is not None or not scene.beam) and (_met.energies is not None or not scene.waves) and (_met.gone is not None or not scene.comes)):
                return _met

    def measures(self, state, settings, names):
        _all, _u = {}, state.deck.length
        if state.box is not None:
            _b = state.box
            if "field" in names:
                _all["field"] = Measure(say("Strongest field", "가장 센 전계"), f"V/{_u}", {say("strongest field", "가장 센 전계"): float(np.where(_b.within, _b.strength()[1], 0).max())})
            if "charge" in names:
                _q, _unit = charges(state)
                _all["charge"] = Measure(say("Charge", "전하"), _unit, _q, True)
        if state.energies is not None:
            _all["levels"] = Measure(say("Level", "준위"), "eV", {str(_i + 1): _e for _i, _e in enumerate(state.energies[:6])})
        if state.gone is not None:
            _g = state.gone
            _all["passage"] = Measure(say("Share of the electron", "전자의 몫"), "", {say("passed", "투과"): _g.passed, say("reflected", "반사"): _g.reflected}) if _g.width is None else Measure(say("Width", "폭"), _u, {say("scattered", "산란"): _g.width} | ({} if _g.slit is None else {say("passed", "투과"): _g.slit}))
        if state.light is not None:
            _said = {"reflected": say("reflected", "반사"), "passed": say("passed", "투과"), "scattered": say("scattered", "산란"), "absorbed": say("absorbed", "흡수")}
            _all["light"] = Measure(say("Of the light", "빛의 몫") if state.light.reflected is not None else say("Width or area", "폭 또는 넓이"), "" if state.light.reflected is not None else _u if "z" not in state.deck.sizes else f"{_u}²",
                                    {_n: getattr(state.light, _k) for _k, _n in _said.items() if getattr(state.light, _k) is not None})
        return {_k: _m for _k, _m in _all.items() if _k in names}

    def probe(self, state):
        return Probe(state)

    # ── what is shown ──

    def fineness(self, settings):
        return 480,

    def unit(self, state, settings):
        return state.deck.length if state else "µm", 1.0

    @staticmethod
    def _above(deck, settings):
        return settings.above and "z" in deck.sizes

    def level(self, scene, settings):
        return self._z(scene, settings)

    def above(self, scene, settings):
        return settings.height if self._above(scene, settings) else None

    def editable(self, scene, settings):
        return not self._above(scene, settings) or settings.tool == "select"

    @staticmethod
    def _shown(state, settings):
        """What is looked at; without a voltage the field and the potential give way to what there is."""
        if settings.show in ("strength", "potential") and state.box is None:
            return "glow" if state.deck.beam else "chance"
        return settings.show

    def span(self, state, settings):
        if state is None:
            return 0.0, 1.0, 0.0, 1.0
        _all = (*state.deck.sizes["x"], *state.deck.sizes["z" if self._above(state.deck, settings) else "y"])
        try:
            _s = tuple(float(_v) for _v in settings.seen.split(","))
        except ValueError:
            return _all
        return _s if len(_s) == 4 and _s[1] > _s[0] and _s[3] > _s[2] else _all

    @staticmethod
    def _z(deck, settings):
        if "z" not in deck.sizes:
            return None
        return min(max(settings.depth, deck.sizes["z"][0]), deck.sizes["z"][1])

    def _over(self, state, settings, x, y):
        """(what the view shows at places, whether a conductor is there)."""
        _b, _z = state.box, self._z(state.deck, settings)
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        _zs = None if _z is None else np.full(x.shape, _z)
        if self._above(state.deck, settings):
            y, _zs = np.full(x.shape, settings.height), y
        _show = self._shown(state, settings)
        _e = np.full(x.shape, state.deck.air.permittivity or 1.0)
        for _r in state.deck.regions:
            _in = _r.depth(x, y, _zs) > 0
            _e[_in] = np.inf if _r.material.permittivity is None or _r.name in state.deck.volts else _r.material.permittivity
        _metal = np.isinf(_e)
        if _show == "glow" or (_show == "beam" and not state.deck.comes) or (_show == "phase" and state.deck.beam and not state.deck.quantum):
            if state.solved is None or state.light is None:
                return np.zeros(x.shape), _metal
            _metal = _metal if _z is not None else np.zeros(x.shape, bool)          # in the plane the light in a metal is reckoned too
            _v = state.light.at("power" if _show == "glow" else "field", x, y, _zs)
            if _show == "phase":
                _v = np.angle(_v) / np.pi
        elif state.deck.comes and _show in ("chance", "phase", "beam"):
            _v, _shut = self._comes(state, _show, x, y)
            _metal &= _shut
        elif _show in ("chance", "phase"):
            _v, _metal = self._wave(state, settings, x, y), np.zeros(x.shape, bool)
        elif _show == "structure":
            _v = _e
        elif state.box is None:
            _v = np.zeros(x.shape)
        elif _show == "potential":
            _v = _b.at(_b.volts, x, y, _zs)
        else:
            _v = _b.at(np.sqrt((_b.strength()[0] ** 2).sum(0)), x, y, _zs, _b._metal)
        return _v, _metal

    @staticmethod
    def _comes(state, show, x, y):
        """Of the electron that comes in, against the wave it comes with: (what is asked at places, whether it cannot be there)."""
        _g, _way = state.gone, state.way
        if _g is None or _g.wave is None:
            return np.zeros(np.shape(x)), np.ones(np.shape(x), bool)
        (_fx, _fy), _v = _way.faces, _g.wave
        _near = [(np.clip(np.searchsorted((_f[1:] + _f[:-1]) / 2, _p) - 1, 0, len(_f) - 3), (_f[1:] + _f[:-1]) / 2, _p) for _f, _p in ((_fx, x), (_fy, y))]
        (_i, _mx, _), (_j, _my, _) = _near
        _tx, _ty = np.clip((x - _mx[_i]) / (_mx[_i + 1] - _mx[_i]), 0, 1), np.clip((y - _my[_j]) / (_my[_j + 1] - _my[_j]), 0, 1)
        _all = sum(_wx * _wy * _v[_j + _dj, _i + _di] for _dj, _wy in ((0, 1 - _ty), (1, _ty)) for _di, _wx in ((0, 1 - _tx), (1, _tx)))
        _shut = np.abs(_all) == 0
        if show == "chance":
            return np.abs(_all) ** 2, _shut
        return (np.where(np.abs(_all) > 0.03, np.angle(_all) / np.pi, 0.0) if show == "phase" else _all), _shut

    @staticmethod
    def _wave(state, settings, x, y):
        """Of the state that is looked at: its chance against the most, or its phase in halves of a turn."""
        if state.waves is None:
            return np.zeros(np.shape(x))
        _psi, _s = going_round(state.energies, state.waves, min(settings.state, len(state.energies)) - 1), state.states
        _i, _j = (np.clip(np.searchsorted(_f, _p) - 1, 0, len(_f) - 2) for _f, _p in zip(_s.faces, (x, y)))
        _most = np.abs(_psi).max()
        if settings.show == "phase":
            _v = _psi[_j, _i]
            return np.where(np.abs(_v) > 0.03 * _most, np.angle(_v) / np.pi, 0.0)
        _all = 0.0
        _near = [(np.clip(np.searchsorted(_m, _p) - 1, 0, len(_m) - 2), _m, _p) for _m, _p in ((_s.x, x), (_s.y, y))]
        (_i, _mx, _), (_j, _my, _) = _near
        _fx, _fy = np.clip((x - _mx[_i]) / (_mx[_i + 1] - _mx[_i]), 0, 1), np.clip((y - _my[_j]) / (_my[_j + 1] - _my[_j]), 0, 1)
        for _dj, _wy in ((0, 1 - _fy), (1, _fy)):
            for _di, _wx in ((0, 1 - _fx), (1, _fx)):
                _all = _all + _wx * _wy * _psi[_j + _dj, _i + _di]
        return np.abs(_all / _most) ** 2

    def _places(self, state, settings, fine):
        _x0, _x1, _y0, _y1 = self.span(state, settings)
        _long = max(_x1 - _x0, _y1 - _y0)
        _nx, _ny = (max(8, round(fine * _l / _long)) for _l in (_x1 - _x0, _y1 - _y0))
        return np.meshgrid(_x0 + (np.arange(_nx) + 0.5) / _nx * (_x1 - _x0), _y0 + (np.arange(_ny) + 0.5) / _ny * (_y1 - _y0))

    def picture(self, state, settings, fine):
        _v, _metal = self._over(state, settings, *self._places(state, settings, fine))
        return np.where(_metal, np.nan, _v)

    def lacking(self, settings, scene):
        if settings.show == "chance" and not scene.quantum or settings.show == "phase" and not scene.quantum and not scene.beam:
            return "wave", say("No wave of an electron is asked for", "전자의 파동을 풀라는 말이 없습니다"), "ring"
        if settings.show == "glow" and not scene.beam or settings.show == "beam" and not scene.beam and not scene.comes:
            return "light", say("No light is put on", "비춘 빛이 없습니다"), "light"
        if settings.show in ("strength", "potential") and not scene.powered:
            return "contact", say("No voltage is put on", "건 전압이 없습니다"), "post"
        return None

    def view(self, state, settings):
        _show = self._shown(state, settings)
        _v = self.VIEWS[_show]
        if _show == "glow" or (_show == "beam" and not state.deck.comes) or (_show == "phase" and state.deck.beam and not state.deck.quantum):
            return (_v if state.light is not None else _v._replace(title=NO_LIGHT if not state.deck.beam else say("being solved ..", "푸는 중 .."))), 1.0 if _show == "phase" else None
        if _show in ("strength", "potential") and state.box is None:
            return _v._replace(title=NOTHING_ON), 1.0
        if _show == "potential" and (state.box.volts.min() >= -1e-9 * np.ptp(state.box.volts)):
            _v = _v._replace(size=True)
        if state.deck.comes and _show in COMES:
            return _v._replace(title=ALL_BACK if state.gone is not None and state.gone.wave is None else COMES[_show], low="", high="" if _show == "chance" else _v.high), 1.0 if _show == "phase" else None
        if _show in ("chance", "phase"):
            return (_v if state.waves is not None else _v._replace(title=NO_WAVE)), 1.0
        _v = _v._replace(unit=_v.unit.replace("µm", state.deck.length))
        return _v, float(np.abs(state.box.volts).max()) or 1.0 if _show == "potential" else None

    def outlines(self, state, settings):
        _span, _all = self.span(state, settings), []
        _z = self._z(state.deck, settings)
        _show, _above = self._shown(state, settings), self._above(state.deck, settings)
        if settings.mesh and (state.box or state.solved or state.states or state.way):
            _x0, _x1, _y0, _y1 = _span
            for _f, _way in zip(self._faces(state, _above), (0, 1)):
                _in = _f[(_f >= _span[2 * _way]) & (_f <= _span[2 * _way + 1])]
                if len(_in) < 2000:
                    _one, _low, _high = np.ones(len(_in)), _span[2 - 2 * _way], _span[3 - 2 * _way]
                    _all.append(np.stack([_in, _low * _one, _in, _high * _one, 0.2 * _one] if not _way else [_low * _one, _in, _high * _one, _in, 0.2 * _one], -1))
        if settings.levels and _show in ("strength", "potential", "structure") and state.box is not None:
            _x, _y = self._places(state, settings, 240)
            _v, _metal = self._over(state, dataclasses.replace(settings, show="potential"), _x, _y)
            _v = np.where(_metal, np.nan, _v)
            _there = _v[np.isfinite(_v)]
            if _there.size:
                _all.append(lines.contours(_v, lines.steps(float(_there.min()), float(_there.max()), 16), _span, 0.4))
        for _r in state.deck.regions:
            for _p in self._cut(_r, settings, _z, _above):
                _all.append(lines.along(np.concatenate([_p, _p[:1]])))
        if settings.graph in ("across", "up"):
            _c, (_x0, _x1, _y0, _y1) = settings.cut, _span
            _all.append(np.array([[_x0, _c, _x1, _c, 0.9]] if settings.graph == "across" else [[_c, _y0, _c, _y1, 0.9]]))
        return np.concatenate(_all) if _all else None

    @staticmethod
    def _cut(region, settings, z, above):
        """Its closed lines in the picture."""
        if not above:
            return region.lines(z)
        if region.stands:
            return ([region.ring()] if region.circle else region.outlines) if region.along[0] <= settings.height <= region.along[1] else []
        if not region.bounds()[2] <= settings.height <= region.bounds()[3] or region.along is None:
            return []
        _x = np.linspace(*region.bounds()[:2], 400)
        _in = _x[region.flat(_x, settings.height) >= 0]
        return [np.array([[_in[0], region.along[0]], [_in[-1], region.along[0]], [_in[-1], region.along[1]], [_in[0], region.along[1]]])] if len(_in) else []

    @staticmethod
    def _faces(state, above):
        """Where cells meet, across and up the picture."""
        if state.box is not None:
            return state.box.faces["x"], state.box.faces["z" if above else "y"]
        if isinstance(state.solved, Space):
            _s = state.solved
            _of = {_a: _s.begin[_i] + np.arange(_s.shape[_i] + 1) * _s.h for _i, _a in enumerate(_s.names)}
            return _of["x"], _of["z" if above else "y"]
        return (state.solved or state.states or state.way).faces

    def labels(self, state, settings):
        if state is None or not settings.names:
            return []
        _x0, _x1, _y0, _y1 = self.span(state, settings)
        _volt = lambda _n, _v: f"{_n}  {_v:g} V"        # noqa: E731
        _all, _z = [], self._z(state.deck, settings)
        _seen = {}
        for _r in state.deck.regions:
            if _r.material == state.deck.air and _r.name not in state.deck.volts:
                continue                        # a hole
            for _p in self._cut(_r, settings, _z, self._above(state.deck, settings))[:1]:
                _in = np.clip([_p[:, 0].min(), _p[:, 0].max()], _x0, _x1), np.clip([_p[:, 1].min(), _p[:, 1].max()], _y0, _y1)
                if np.ptp(_in[0]) > 0 and np.ptp(_in[1]) > 0:
                    _v = state.deck.volts.get(_r.name)
                    _seen[_r.name] = float(_in[0].mean()), float(_in[1].mean()), _r.name if _v is None else _volt(_r.name, _v)
        _all += _seen.values()
        _sx, _sy = 0.03 * (_x1 - _x0), 0.03 * (_y1 - _y0)
        _where = {"left": (_x0 + 4 * _sx, (_y0 + _y1) / 2), "right": (_x1 - 4 * _sx, (_y0 + _y1) / 2), "bottom": (_x0 + 0.3 * (_x1 - _x0), _y0 + 3 * _sy), "top": ((_x0 + _x1) / 2, _y1 - _sy)}
        _edge = {"left": _x0 <= state.deck.sizes["x"][0], "right": _x1 >= state.deck.sizes["x"][1], "bottom": _y0 <= state.deck.sizes["y"][0], "top": _y1 >= state.deck.sizes["y"][1]}
        for _n, _at in _where.items() if not self._above(state.deck, settings) else ():
            _v = state.deck.sides.get(_n)
            if _edge[_n] and isinstance(_v, float):
                _all.append((*_at, _volt(_n, _v)))
        return _all

    # ── the curve ──

    def axes(self, settings):
        _x, _y = self._axes(settings)
        return (_v.replace("µm", "nm") for _v in (_x, _y)) if re.search(r"(?m)^unit\(.nm", settings.scene or self.EXAMPLES[settings.example].text) else (_x, _y)

    def table(self, state, settings, scene):
        _names, _rows = super().table(state, settings, scene)
        return [next(iter(self.axes(settings))), *_names[1:]], _rows

    def _axes(self, settings):
        _y = {"strength": say("Field (V/µm)", "전계 (V/µm)"), "potential": say("Potential (V)", "전위 (V)"), "structure": say("Relative permittivity", "비유전율"), "chance": say("Chance", "확률"), "phase": say("Phase (π)", "위상 (π)"), "glow": "|E|²", "beam": say("Field", "장")}[settings.show]
        _comes = bool(re.search(r"(?m)^\s*electron\(", settings.scene or self.EXAMPLES[settings.example].text))
        if settings.graph == "angle":
            return say("Turned from its way (degrees)", "가던 길에서 꺾인 각도 (도)"), say("Scattered (µm for a radian)", "산란 (라디안마다 µm)")
        if settings.graph == "flux" and _comes:
            return say("Flux through the ring (h/e)", "고리를 지나는 자속 (h/e)"), say("Passed", "투과")
        if settings.graph == "spectrum" and _comes:
            return say("Energy (eV)", "에너지 (eV)"), say("Share, or width (µm)", "몫, 또는 폭 (µm)")
        if settings.graph == "flux":
            return say("Flux through the ring (h/e)", "고리를 지나는 자속 (h/e)"), say("How far a level moves (meV)", "준위가 움직인 양 (meV)")
        if settings.graph == "spectrum":
            return say("Wavelength (µm)", "파장 (µm)"), say("Of the light: share, or width / area", "빛의 몫, 또는 폭 / 넓이")
        if settings.graph == "interface" and settings.show in ("glow", "beam"):
            return say("Along the interface (µm)", "계면을 따라 (µm)"), say("|E|² beside it", "계면 바로 바깥 |E|²")
        if settings.graph == "interface" and settings.show in ("chance", "phase"):
            return say("Along the interface (µm)", "계면을 따라 (µm)"), _y
        if settings.graph == "interface":
            return say("Along the interface (µm)", "계면을 따라 (µm)"), say("Field beside it (V/µm)", "계면 바로 바깥 전계 (V/µm)")
        return ("x (µm)" if settings.graph == "across" else "y (µm)"), _y

    def curves(self, state, settings):
        _x0, _x1, _y0, _y1 = self.span(state, settings)
        if settings.graph == "interface":
            return self._beside(state, settings)
        if settings.graph == "angle":
            if state.gone is None or state.gone.angles is None:
                return [(np.linspace(-180, 180, 2), np.zeros(2), say("only of an electron on something that stands alone, with no layer from side to side", "홀로 선 것에 부딪힌 전자에만 있습니다. 끝에서 끝까지 가는 층이 있으면 없습니다"))]
            return [(*state.gone.angles, say("scattered", "산란"))]
        if settings.graph == "spectrum" and state.deck.comes:
            _s = state.passages or ([] if state.gone is None else [(state.gone.energy, state.gone)] * 2)
            _e = np.array([_a for _a, _ in _s])
            return [(_e, np.array([getattr(_b, _k) for _, _b in _s]), _n) for _k, _n in (("passed", say("passed", "투과")), ("reflected", say("reflected", "반사")), ("whole", say("passed, all channels", "투과, 모든 통로")), ("width", say("scattered", "산란")), ("slit", say("passed", "투과")))
                    if _s and getattr(_s[0][1], _k) is not None and not (_s[0][1].width is not None and _k in ("passed", "reflected")) and not (_k == "whole" and max(_b.channels for _, _b in _s) < 2)] or [(np.linspace(0, 1, 2), np.zeros(2), say("being solved ..", "푸는 중 .."))]
        if settings.graph == "flux" and state.deck.comes:
            if state.turned is None:
                return [(np.linspace(0, 1, 2), np.zeros(2), say("electron(.., about=(x, y)) in a way with walls is needed", "옆이 막힌 길과 electron(.., about=(x, y)) 가 있어야 합니다"))]
            return [(state.turned[0], state.turned[1][:, 0], say("passed", "투과"))]
        if settings.graph == "spectrum":
            _s = state.spectrum or ([(state.deck.beam["wavelength"], state.light)] * 2 if state.light is not None else [])
            if not _s:
                return [(np.linspace(0, 1, 2), np.zeros(2), NO_LIGHT)]
            _l = np.array([_a for _a, _ in _s])
            return [(_l, np.array([getattr(_b, _k) for _, _b in _s]), _n) for _k, _n in (("reflected", say("reflected", "반사")), ("passed", say("passed", "투과")), ("scattered", say("scattered", "산란")), ("absorbed", say("absorbed", "흡수")))
                    if getattr(_s[0][1], _k) is not None]
        if settings.graph == "flux":
            if state.turned is None:
                return [(np.linspace(0, 1, 2), np.zeros(2), say("wave(.., about=(x, y)) is needed", "wave(.., about=(x, y)) 가 있어야 합니다"))]
            return [(state.turned[0], 1000 * (_l - _l[0]), str(_i + 1)) for _i, _l in enumerate(state.turned[1].T)]
        _t = np.linspace(_x0, _x1, 1200) if settings.graph == "across" else np.linspace(_y0, _y1, 1200)
        _at = (_t, np.full(1200, settings.cut)) if settings.graph == "across" else (np.full(1200, settings.cut), _t)
        _v, _metal = self._over(state, settings, *_at)
        _v = np.where(_metal & (settings.show != "potential"), 0.0, np.real(_v))
        return [(_t, np.nan_to_num(_v), f"{'y' if settings.graph == 'across' else 'x'} = {settings.cut:g} {state.deck.length}")]

    def _beside(self, state, settings):
        """The field just outside the outline of a region, from its lowest left corner round against the clock."""
        _d = state.deck
        _metals = [_r for _r in _d.regions if _r.material.permittivity is None or _r.name in _d.volts]
        _all = [_r for _r in _d.regions if _r.name == settings.surface] if settings.surface else (_metals or _d.regions)[-1:]
        if not _all:
            _d.named(settings.surface)
        _drawn = []
        for _r in _all[:6]:
            for _p in _r.lines(self._z(state.deck, settings))[:1]:
                _p = np.concatenate([_p, _p[:1]])
                if ((_p[:-1, 0] * _p[1:, 1] - _p[1:, 0] * _p[:-1, 1]).sum()) < 0:
                    _p = _p[::-1]
                _s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(_p, axis=0).T))])
                _t = np.unique(np.concatenate([_s, np.linspace(0, _s[-1], 1500)]))
                _t = (_t[1:] + _t[:-1]) / 2
                _k = np.clip(np.searchsorted(_s, _t) - 1, 0, len(_p) - 2)
                _way = (_p[_k + 1] - _p[_k]) / (_s[_k + 1] - _s[_k])[:, None]
                _x, _y = (np.interp(_t, _s, _p[:, _i]) for _i in (0, 1))
                _out = min(np.diff(_f).min() for _f in self._faces(state, False)) if state.box or state.solved or state.states or state.way else 1e-3 * _s[-1]
                _v, _metal = self._over(state, dataclasses.replace(settings, show=settings.show if settings.show in ("chance", "phase") else "strength", above=False), _x + _out * _way[:, 1], _y - _out * _way[:, 0])
                _in = (_x > _d.sizes["x"][0] + _out) & (_y > _d.sizes["y"][0] + _out) & ~_metal
                _drawn.append((_t[_in], np.nan_to_num(_v[_in]), _r.name))
        return _drawn

    def report(self, state, settings):
        _show = self._shown(state, settings)
        if state.deck.comes and _show in ("chance", "phase", "beam", "structure") or state.deck.comes and settings.graph in ("spectrum", "flux", "angle"):
            return self._went(state) if _show != "structure" else self._stands(state.deck)
        if _show in ("glow", "beam") or settings.graph == "spectrum" or (_show == "phase" and state.deck.beam and not state.deck.quantum):
            return self._lit(state)
        if _show in ("chance", "phase") or settings.graph == "flux":
            return self._told(state, settings)
        if _show == "structure":
            return self._stands(state.deck)
        if state.box is None:
            return NOTHING_ON
        _b, _u = state.box, state.deck.length
        _most = _b.strength()[1]
        _k = np.unravel_index(int(np.argmax(np.where(_b.within, _most, 0))), _most.shape)
        _where = ", ".join(f"{_a} {_b.middles[_a][_k[2 - 'xyz'.index(_a)]]:.4g}" for _a in _b.axes)
        _per = "C" if "z" in _b.axes or _b.round else say("C per µm of depth", "C (깊이 1 µm 마다)")
        _kind = say("turned about x = 0", "x = 0 둘레로 돌린 구조") if _b.round else say("three-dimensional", "3차원") if "z" in _b.axes else say("the same all along z", "z 로 끝없이 긴 구조")
        _q = ", ".join(f"{_n} {said(_v * (1e-3 if _u == "nm" and _per == "C" else 1), _per)}" for _n, _v in _b.charge().items())
        return say(f"Strongest field {_most[_k]:.4g} V/{_u} at {_where} {_u}. Charge: {_q}. {_kind}, {_most.size} cells", f"가장 센 전계 {_most[_k]:.4g} V/{_u} ({_where} {_u}). 전하: {_q}. {_kind}, 칸 {_most.size}개") + (
            say(f", {_b.coarser:.2g} times coarser than asked", f", 너무 많아 {_b.coarser:.2g}배 성기게") if _b.coarser > 1.01 else "")

    @staticmethod
    def _stands(deck):
        """What is there, by what the reckoning takes of it."""
        _said = {}
        for _r in deck.regions:
            _m = _r.material
            _of = [say("a conductor", "도체") if _m.permittivity is None else f"ε {_m.permittivity:.3g}"]
            if deck.beam:
                _e = np.sqrt(complex(_m.light(deck.beam["wavelength"] * (1e-3 if deck.length == "nm" else 1.0))))
                _of.append(say(f"for the light n {_e.real:.3g}, k {_e.imag:.3g}", f"빛에는 n {_e.real:.3g}, k {_e.imag:.3g}"))
            if deck.quantum and _m.of is not None and _m.permittivity is not None and deck.quantum["wall"] is None:
                _of.append(say(f"for the electron {_m.of.band:.3g} eV, mass {_m.of.mass:.3g}", f"전자에는 {_m.of.band:.3g} eV, 질량 {_m.of.mass:.3g}"))
            _said.setdefault(_m.name, ", ".join(_of))
        return ". ".join(f"{_n}: {_v}" for _n, _v in _said.items()) + "." if _said else say("Nothing stands here yet.", "아직 놓인 것이 없습니다.")

    @staticmethod
    def _lit(state):
        _d, _l = state.deck, state.light
        if not _d.beam:
            return NO_LIGHT
        if _l is None:
            return say("the light is being solved ..", "빛을 푸는 중 ..")
        _u, _space = _d.length, "z" in _d.sizes
        _line = say(f"Light of {_d.beam['wavelength']:g} {_u}, {_d.beam['polarization']}. ", f"빛 {_d.beam['wavelength']:g} {_u}, {_d.beam['polarization']} 편광. ")
        if _l.reflected is not None:
            _line += say(f"Reflected {100 * _l.reflected:.3g} %, passed {100 * _l.passed:.3g} %, absorbed {100 * _l.absorbed:.3g} %. ", f"반사 {100 * _l.reflected:.3g} %, 투과 {100 * _l.passed:.3g} %, 흡수 {100 * _l.absorbed:.3g} %. ")
        else:
            _of = f"{_u}²" if _space else _u
            _line += say(f"{'Area' if _space else 'Width'} that is absorbed {_l.absorbed:.3g} {_of}", f"흡수 {'단면적' if _space else '단면 폭'} {_l.absorbed:.3g} {_of}") + (
                say(f", scattered {_l.scattered:.3g} {_of}", f", 산란 {_l.scattered:.3g} {_of}") if _l.scattered is not None else "") + ". "
        _line += say(f"Strongest |E|² {_l.most:.3g} times, at ", f"가장 센 곳 |E|² {_l.most:.3g}배 (") + ", ".join(f"{_v:.3g}" for _v in _l.where) + say(f" {_u}. {_l.cells} cells", f" {_u}). 칸 {_l.cells}개")
        if _l.left > 0.02:
            _line += say(f". {100 * _l.left:.2g} % of the light still rings: the numbers are that rough", f". 빛이 {100 * _l.left:.2g} % 남아 울리는 중이라 그만큼 거칩니다")
        return _line

    @staticmethod
    def _went(state):
        """What came of an electron that came in."""
        _g, _way, _u = state.gone, state.way, state.deck.length
        if _g is None:
            return say("being solved ..", "푸는 중 ..")
        _line = say(f"Electron of {_g.energy:g} eV. ", f"{_g.energy:g} eV 전자. ")
        if _g.wave is None:
            return _line + ALL_BACK + say(f": the first opens at {_g.first:.4g} eV.", f": 첫 길은 {_g.first:.4g} eV 에서 열립니다.")
        if _g.width is not None:
            _line += say(f"Scatters as much as comes through {_g.width:.4g} {_u}.", f"{_g.width:.4g} {_u} 폭으로 들어온 만큼 흩어집니다.")
            if _g.passed is not None:
                _line += say(f" Through the layers by themselves {_g.passed:.3g} passes.", f" 층만 있으면 {_g.passed:.3g} 이(가) 투과합니다.")
            if _g.slit is not None:
                _line += say(f" What comes through is that of {_g.slit:.4g} {_u}.", f" 빠져나온 것은 {_g.slit:.4g} {_u} 폭의 몫입니다.")
        else:
            _line += say(f"Passed {_g.passed:.4g}, reflected {_g.reflected:.4g}.", f"투과 {_g.passed:.4g}, 반사 {_g.reflected:.4g}.")
            if _way.beside == "closed":
                _line += say(f" {_g.channels} channel(s) open, the first from {_g.first:.3g} eV; all together pass {_g.whole:.4g}.", f" 열린 통로 {_g.channels}개, 첫 통로는 {_g.first:.3g} eV 부터. 모두 합친 투과 {_g.whole:.4g}.")
        if _way.step > _way.short / 12:
            _line += say(" The cells are coarse for its shortest wave.", " 가장 짧은 파장에 견주어 칸이 성깁니다.")
        return _line + (" " + _g.note if _g.note else "")

    @staticmethod
    def _told(state, settings):
        if state.waves is None:
            return NO_WAVE
        _n, _u, _w = min(settings.state, len(state.energies)), state.deck.length, state.deck.waves
        _e = state.energies[_n - 1]
        _psi = state.waves[_n - 1]
        _s = state.states
        _bend = (1 if _s.mass is None else float((_s.mass * np.abs(_psi) ** 2 * _s.size).sum())) * sum(float((np.where(_both, np.abs(_psi[_b] - _psi[_a]) ** 2 * _g, 0)).sum()) for _, _a, _b, _both, _g in _s._links)      # the kinetic energy settles how fast it bends
        _line = say(f"State {_n}: {_e:.5g} eV, wavelength {2 * np.pi / np.sqrt(max(_bend, 1e-300)):.3g} {_u}.", f"상태 {_n}: {_e:.5g} eV, 파장 {2 * np.pi / np.sqrt(max(_bend, 1e-300)):.3g} {_u}.")
        if _w["about"] and state.turned and _n <= state.turned[1].shape[1]:
            _go, _unit = prefixed(float(np.ptp(state.turned[1][:, _n - 1])), "eV")
            _round = float(np.ptp(state.turned[1][:, _n - 1])) > 1e-6 * abs(_e)
            _line += say(f" Half a flux quantum through the ring moves it by {_go:.3g} {_unit}.", f" 고리에 자속을 반 양자 넣으면 {_go:.3g} {_unit} 움직입니다.") if _round else say(
                " A flux through the ring does not move it: nothing goes round.", " 고리에 자속을 넣어도 움직이지 않습니다. 도는 파동이 없습니다.")
        if _w["about"]:
            _v = going_round(state.energies, state.waves, _n - 1)
            _x, _y = np.meshgrid(_s.x - _w["about"][0], _s.y - _w["about"][1])
            _far = float((np.abs(_v) ** 2 * _s.size * np.hypot(_x, _y)).sum())
            _turns = winding(lambda x, y: _v[np.clip(np.searchsorted(_s.faces[1], y) - 1, 0, len(_s.y) - 1), np.clip(np.searchsorted(_s.faces[0], x) - 1, 0, len(_s.x) - 1)], _w["about"], _far)
            if _turns:
                _line += say(f" Its phase winds {_turns:+d} times.", f" 위상이 한 바퀴에 {_turns:+d}번 감깁니다.")
        return _line

    def relevant(self, settings):
        _hidden = {"surface"} if settings.graph in ("across", "up") else {"cut"}
        if "z=" not in settings.scene.replace(" ", ""):
            _hidden |= {"depth", "above", "height"}
        elif not settings.above:
            _hidden.add("height")
        if not re.search(r"(?m)^\s*wave\(", settings.scene or self.EXAMPLES[settings.example].text):
            _hidden.add("state")
        return [_n for _n in Settings.__dataclass_fields__ if _n not in _hidden]

    def summary(self, group, infos, settings):
        return super().summary(group, infos, settings) if group == "result" else ""

    # ── what the mouse does ──

    def clicked(self, state, settings, x, y):
        if state is None or settings.tool == "erase":
            return {}
        return {"cut": round(float(y if settings.graph == "across" else x), 6)} if settings.graph in ("across", "up") else {}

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
