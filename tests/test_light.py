"""Light on a structure against what is known exactly: Fresnel, and the round bodies of Mie."""
import numpy as np
import pytest
from m00nny_utils.simulator.deck import Region
from scipy.optimize import brentq
from scipy.special import h1vp, hankel1, jv, jvp, kv, spherical_jn, spherical_yn

from wavefield.light import Plane, Space, index
from wavefield.states import ELECTRON
from wavefield.structure import Settings, StructureProgram


def cylinder(m, x, polarization):
    """(scattered, absorbed) widths over its diameter."""
    n = np.arange(-30, 31)
    j, h, dj, dh, i, di = jv(n, x), hankel1(n, x), jvp(n, x), h1vp(n, x), jv(n, m * x), jvp(n, m * x)
    a = (m * di * j - i * dj) / (m * di * h - i * dh) if polarization == "s" else (di * j - m * i * dj) / (di * h - m * i * dh)
    s, e = 2 / x * (np.abs(a) ** 2).sum(), 2 / x * a.real.sum()
    return s, e - s


def ball(m, x):
    n = np.arange(1, 12)
    psi, dpsi = (lambda z: z * spherical_jn(n, z)), (lambda z: spherical_jn(n, z) + z * spherical_jn(n, z, True))
    xi = psi(x) + 1j * x * spherical_yn(n, x)
    dxi = dpsi(x) + 1j * (spherical_yn(n, x) + x * spherical_yn(n, x, True))
    a = (m * psi(m * x) * dpsi(x) - psi(x) * dpsi(m * x)) / (m * psi(m * x) * dxi - xi * dpsi(m * x))
    b = (psi(m * x) * dpsi(x) - m * psi(x) * dpsi(m * x)) / (psi(m * x) * dxi - m * xi * dpsi(m * x))
    s, e = 2 / x**2 * ((2 * n + 1) * (np.abs(a) ** 2 + np.abs(b) ** 2)).sum(), 2 / x**2 * ((2 * n + 1) * (a + b).real).sum()
    return s, e - s


@pytest.mark.parametrize("m,r,length,near", [(2 + 0j, 0.3, 1.0, 0.01), (1.5 + 0.3j, 0.3, 1.0, 0.01), (0.05 + 4j, 0.1, 1.0, 0.04), ("gold", 0.5, 10.0, 0.012)])
@pytest.mark.parametrize("polarization", ["s", "p"])
def test_a_round_post(m, r, length, near, polarization):
    m = index(m, length) if isinstance(m, str) else m
    side = 2.5 * max(r, length / 3)
    lit = Plane({"x": (-side, side), "y": (-side, side)}, [(Region("c", None, [], circle=((0.0, 0.0), r), round=r), m * m)], 1.0, length, polarization=polarization).solve()
    scattered, absorbed = cylinder(m, 2 * np.pi * r / length, polarization)
    assert lit.scattered / (2 * r) == pytest.approx(scattered, rel=near)
    assert lit.absorbed / (2 * r) == pytest.approx(absorbed, rel=near, abs=2e-3)


@pytest.mark.parametrize("polarization", ["s", "p"])
@pytest.mark.parametrize("angle", [0, 40])
def test_a_mirror_and_a_lattice(polarization, angle):
    layer = lambda y0, y1, a, b: Region("l", None, [np.array([[a, y0], [b, y0], [b, y1], [a, y1]], float)])       # noqa: E731
    gold, c = index("gold", 1.0) ** 2, np.cos(np.radians(angle))
    t = np.sqrt(gold - np.sin(np.radians(angle)) ** 2)
    r = abs((c - t) / (c + t) if polarization == "s" else (c - t / gold) / (c + t / gold)) ** 2
    lit = Plane({"x": (-0.5, 0.5), "y": (-1, 1)}, [(layer(-1, 0, -0.5, 0.5), gold)], 1.0, 1.0, angle, polarization, True).solve()
    assert lit.reflected == pytest.approx(r, abs=1e-6) and lit.absorbed == pytest.approx(1 - r, rel=0.02)
    lit = Plane({"x": (-0.6, 0.6), "y": (-1, 1)}, [(layer(-1, 0, -0.6, 0.6), 2.25), (layer(0, 0.4, -0.2, 0.2), 6.25)], 1.0, 1.0, angle, polarization, True).solve()
    assert lit.reflected + lit.passed + lit.absorbed == pytest.approx(1, abs=0.02)


@pytest.mark.parametrize("m", [1.5 + 0j, 1.5 + 0.3j])
def test_a_ball(m):
    class Ball:
        tilted, round = False, 0.3
        bounds = staticmethod(lambda: (-0.3, 0.3, -0.3, 0.3, -0.3, 0.3))
        depth = staticmethod(lambda x, y, z: 0.3 - np.sqrt(x**2 + y**2 + z**2))
    lit = Space(dict.fromkeys("xyz", (-0.5, 0.5)), [(Ball, m * m)], 1.0, 1.0, threads=2).solve()
    scattered, absorbed = ball(m, 0.6 * np.pi)
    assert lit.scattered / (np.pi * 0.09) == pytest.approx(scattered, rel=0.04) and lit.absorbed / (np.pi * 0.09) == pytest.approx(absorbed, rel=0.04, abs=0.01)


def test_what_a_script_says_of_the_light():
    program = StructureProgram()
    text = 'size(x=2, y=2)\nregion("base", silica, y=(0, 1))\nregion("bar", gold, x=(0.8, 1.2), y=(1, 1.2))\nlight(1.6, polarization="{0}")\nside(left="repeat", right="repeat")\n'
    seen = {}
    for polarization in "ps":
        settings, deck = program.scene_of(Settings(scene=text.format(polarization), show="glow"))
        state = program.finish(settings, deck)
        seen[polarization] = state.light.reflected
        assert np.isfinite(program.picture(state, settings, 60)).all() and "%" in program.report(state, settings)
        settings.show = "structure"
        assert "n 1.4" in program.report(state, settings)
    assert abs(seen["p"] - seen["s"]) > 0.02


def test_the_layers_alone_take_nothing_of_a_body():
    program = StructureProgram()
    settings, deck = program.scene_of(Settings(scene='size(x=1, y=1.2, z=1)\nregion("g", gold, y=(0, 0.3))\nlight(2)\nmesh(0.08)\n'))
    lit = program.finish(settings, deck).light
    assert abs(lit.absorbed) < 2e-3 and abs(lit.scattered) < 2e-3


@pytest.mark.parametrize("name", ["cdse", "zns"])
def test_the_wave_of_an_electron_has_the_wall_and_the_mass_of_the_materials(name):
    program = StructureProgram()
    settings, deck = program.scene_of(Settings(scene=f'unit("nm")\nsize(x=10, y=10)\ncircle("dot", {name}, at=(5, 5), diameter=6)\nwave("dot", states=2)\nmesh(0.03)\n'))
    state = program.finish(settings, deck)
    stuff, air = deck.regions[0].material.of, deck.air.of

    def off(energy):                            # psi and psi' / mass go on at the edge
        k, out = np.sqrt((energy - stuff.band) * stuff.mass / ELECTRON), np.sqrt((air.band - energy) * air.mass / ELECTRON)
        return k * jv(1, 3 * k) / jv(0, 3 * k) / stuff.mass - out * kv(1, 3 * out) / kv(0, 3 * out) / air.mass
    exact = brentq(off, stuff.band + 1e-4, stuff.band + 0.999 * (2.404 / 3) ** 2 * ELECTRON / stuff.mass)
    assert state.energies[0] - stuff.band == pytest.approx(exact - stuff.band, rel=0.03)
