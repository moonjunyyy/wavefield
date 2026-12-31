"""An electron that comes in, against what is known without a grid."""
import numpy as np
import pytest
from m00nny_utils.simulator.deck import DeckError
from scipy.special import h1vp, hankel1, jv, jvp

from wavefield.passage import Passage
from wavefield.states import ELECTRON as S
from wavefield.structure import Settings, Structure, StructureProgram


def barrier(energy, high, wide, mass=1.0):
    k, q = np.sqrt(mass * energy / S), np.sqrt(mass * (energy - high) / S + 0j)
    return float((1 / (1 + (k * k - q * q) ** 2 * np.sin(q * wide) ** 2 / (4 * k * k * q * q))).real)


def plates(beside, rows=40, mass=1.0, **more):
    x, y = np.linspace(0, 10, 501), np.linspace(0, 4, rows + 1)
    u = np.where(np.abs((x[1:] + x[:-1]) / 2 - 5) < 0.5, 0.4, 0.0)[None, :] * np.ones((rows, 1))
    return Passage((x, y), np.ones(u.shape), u, np.full(u.shape, mass), S, "left", beside, **more)


@pytest.mark.parametrize("energy", [0.1, 0.3, 0.5, 0.9])
def test_a_barrier(energy):
    p = plates("repeat", 8).solve(energy)
    assert p.passed == pytest.approx(barrier(energy, 0.4, 1), rel=3e-3) and abs(p.lost) < 1e-12


def test_a_barrier_at_an_angle():
    assert plates("repeat", 80, angle=30).solve(0.6).passed == pytest.approx(barrier(0.6 * 0.75, 0.4, 1), rel=2e-3)


def test_each_channel_of_a_guide_goes_by_itself():
    way, first = plates("closed"), S * (np.pi / 4) ** 2
    for n in (1, 2, 3):
        assert way.solve(0.3, n).passed == pytest.approx(barrier(0.3 - n * n * first, 0.4, 1), abs=3e-4)
    p = way.solve(0.3)
    assert p.channels == 3 and p.first == pytest.approx(first, rel=1e-3) and p.whole == pytest.approx(sum(barrier(0.3 - n * n * first, 0.4, 1) for n in (1, 2, 3)), rel=5e-3)
    shut = way.solve(0.9 * first)
    assert shut.passed == 0 and shut.reflected == 1 and shut.wave is None


def test_there_and_back_is_the_same():
    f = np.linspace(0, 6, 121)
    x, y = np.meshgrid((f[1:] + f[:-1]) / 2, (f[1:] + f[:-1]) / 2)
    u, all_ = np.where(np.hypot(x - 2, y - 3.7) < 0.8, 0.5, 0), {}
    for side in ("left", "right", "top", "bottom"):
        all_[side] = Passage((f, f), np.ones(u.shape), u, np.ones(u.shape), S, side, "closed").solve(0.4)
        assert abs(all_[side].lost) < 1e-12
        edge = {"left": np.s_[:, 0], "right": np.s_[:, -1], "bottom": np.s_[0], "top": np.s_[-1]}
        over = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}[side]
        assert np.ptp(np.abs(all_[side].wave[edge[over]])) > 0
    assert all_["left"].whole == pytest.approx(all_["right"].whole) and all_["top"].whole == pytest.approx(all_["bottom"].whole)


def disc(energy, inside, radius, hard):
    k, angles = np.sqrt(energy / S), np.radians(np.linspace(-180, 180, 720, endpoint=False))
    width, far = 0.0, 0j
    for n in range(-25, 26):
        if hard:
            c = -jv(n, k * radius) / hankel1(n, k * radius)
        else:
            q, a = np.sqrt((energy - inside) / S + 0j), radius
            c = -(k * jvp(n, k * a) * jv(n, q * a) - q * jvp(n, q * a) * jv(n, k * a)) / (k * h1vp(n, k * a) * jv(n, q * a) - q * jvp(n, q * a) * hankel1(n, k * a))
        width, far = width + 4 / k * abs(c) ** 2, far + c * np.exp(1j * n * angles)
    return width, 2 / (np.pi * k) * np.abs(far) ** 2


@pytest.mark.parametrize("inside,hard,cells,angle", [(0.5, False, 160, 0), (-1.0, False, 320, 0), (0.0, True, 160, 0), (0.0, True, 160, 30)])
def test_a_round_post_alone(inside, hard, cells, angle):
    f = np.linspace(-4, 4, cells + 1)
    x, y = np.meshgrid((f[1:] + f[:-1]) / 2, (f[1:] + f[:-1]) / 2)
    r = np.hypot(x, y)
    u = inside * np.clip(0.5 + (1.2 - r) / (8 / cells * (np.abs(x) + np.abs(y)) / r), 0, 1)
    p = Passage((f, f), r - 1.2 if hard else np.ones(r.shape), u, np.ones(r.shape), S, "top", "open", angle=angle).solve(0.4)
    width, far = disc(0.4, inside, 1.2, hard)
    assert p.width == pytest.approx(width, rel=1e-2) and abs(p.lost) < 1e-2 * width
    assert np.abs(np.interp(np.linspace(-170, 170, 300), *p.angles) - np.interp(np.linspace(-170, 170, 300), np.linspace(-180, 180, 720, endpoint=False), far)).max() < 0.03 * far.max()


RING = 'unit("nm")\nsize(x=(-8, 8), y=(-6, 6))\nregion("way", oxide, y=(-1, 1))\ncircle("ring", oxide, diameter=9)\ncircle("hole", air, diameter=5)\n'


def test_half_a_quantum_shuts_an_even_ring():
    p = StructureProgram()
    settings, deck = p.scene_of(Settings(scene=RING + 'electron(0.35, side="left", inside=["way", "ring"], mass=1, wall="ideal", about=(0, 0), energies=(0.05, 0.4, 5))\n', show="chance", graph="flux"))
    s = p.finish(settings, deck)
    (x, y, _), = p.curves(s, settings)
    assert y[x == 0.5][0] < 1e-12 < 1e-2 < y[0] == y[-1] and len(s.passages) == 5 and s.passages[0][1].passed == 0
    assert "eV" in p.report(s, settings) and p.picture(s, settings, 80).max() > 1
    for show in ("phase", "beam"):
        settings.show = show
        assert np.isfinite(p.picture(s, settings, 80)).any() and p.view(s, settings)[0].title
    cut = Structure(RING + 'region("cut", air, x=(-0.5, 0.5), y=(2, 6))\nelectron(0.35, side="left", inside=["way", "ring"], mass=1, wall="ideal", about=(0, 0))\n')
    way = cut.coming(None)
    before, way.flux = way.solve(0.35).passed, 0.3
    assert way.solve(0.35).passed == pytest.approx(before, abs=1e-10)               # what cannot go round feels no flux


def test_materials_and_a_voltage():
    layers = 'unit("nm")\nsize(x=2, y=(0, 12))\nambient(cdse)\nside(left="repeat", right="repeat")\nregion("one", cds, y=(5, 6))\n'
    p = Structure(layers + "electron(0.1)").coming(None).solve(0.1)
    k, q = np.sqrt(0.112 * 0.1 / S), np.sqrt(0.20 * (0.18 - 0.1) / S)
    ratio = (q / 0.20) / (k / 0.112)                                                 # psi' / m goes on
    assert p.passed == pytest.approx(1 / (1 + ((ratio + 1 / ratio) / 2 * np.sinh(q)) ** 2), rel=1e-2)
    deck = Structure(layers + 'contact("bottom", 0.2)\ncontact("top", 0)\nelectron(0.1)')
    falls = deck.coming(deck.box().solve()).solve(0.1)
    assert falls.passed > p.passed and abs(falls.lost) < 1e-10


def test_a_table_says_what_its_numbers_are():
    p = StructureProgram()
    settings, deck = p.scene_of(Settings(scene='unit("nm")\nsize(x=2, y=6)\nside(left="repeat", right="repeat")\nelectron(0.3, energies=(0.1, 0.3, 3))\nview("chance", graph="spectrum")'))
    names, rows = p.table(p.finish(settings, deck), settings, deck)
    assert "eV" in names[0] and len(rows) == 3 and rows[0][0] == pytest.approx(0.1) and rows[0][1] == pytest.approx(1)


def test_through_a_slit():
    slit = Structure('unit("nm")\nsize(x=(-6, 6), y=(-4, 4))\nregion("screen", gold, y=(-0.3, 0.3))\nregion("slit", air, x=(-1, 1), y=(-0.3, 0.3))\nelectron(0.4)')
    p = slit.coming(None).solve(0.4)
    assert p.reflected == pytest.approx(1) and 0.5 < p.slit < 3 and p.angles is None


@pytest.mark.parametrize("line,said", [("electron(0)", "0"), ('electron(0.3, side="up")', "top"), ("wave()\nelectron(0.3)", "one of the two|하나만"), ('electron(0.3, wall=1)', "wall"), ("electron(0.3, flux=0.5)", "about"), ('electron(0.3, energies=(0, 1))', "0")])
def test_what_is_wrong_is_told(line, said):
    with pytest.raises(DeckError, match=said):
        Structure('unit("nm")\nsize(x=5, y=5)\n' + line)


def test_a_box_too_large_is_told():
    with pytest.raises(DeckError, match="mesh"):
        Structure("size(x=20, y=20)\nelectron(0.3)").coming(None)
