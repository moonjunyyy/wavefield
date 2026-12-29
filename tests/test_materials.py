"""Materials against the vacuum, threads, surfaces and mixtures, against what is known of each."""
import math

import numpy as np
import pytest

from wavefield import materials as m
from wavefield.bodies import Thread
from wavefield.device import Device, box, circle
from wavefield.electrons import C, Q


def test_a_tube_has_the_gap_and_the_width_of_its_indices():
    tube = m.nanotube(13, 0)
    wide = 2 * (tube.radius - 0.17)
    assert wide == pytest.approx(1.018, abs=0.002) and tube.gap == pytest.approx(0.71 / wide, rel=0.01) and 0.08 < tube.along < 0.11
    assert tube.level == pytest.approx(tube.gap / 2 - 4.66) and m.nanotube(10, 10).metal == 4.66 and m.nanotube(12, 0).metal


@pytest.mark.parametrize("step", [0.25, 0.4])
def test_a_thread_has_its_lowest_wave_where_it_should_and_moves_along_easily(step):
    """A tube through a closed box: its levels are those of a line, over the level that the tube is said to have; a little closer, since
    a part of the wave is outside, where it is heavier."""
    tube, long = m.nanotube(13, 0), 20.0
    d = Device(5, height=long, step=step)
    d.fill(m.polymer())
    d.put(tube, circle(tube.radius))
    d.electrons(1, push=False)
    levels = d.solve().levels
    line = C / tube.along * (math.pi * np.arange(1, 4) / long) ** 2
    assert levels[0] - line[0] == pytest.approx(tube.level, abs=0.03)
    assert levels[1:3] - levels[0] == pytest.approx(line[1:3] - line[0], rel=0.13)


def test_a_thread_is_as_easy_whichever_way_it_goes():
    """A slanted one against an upright one of the same length."""
    tube, found = m.nanotube(13, 0), []
    for way in (np.array([0.0, 0.0, 1.0]), np.array([0.48, 0.36, 0.8])):
        d = Device(14, height=14, step=0.25)
        d.fill(m.polymer())
        d.put(tube, Thread(np.array([0, 0, 7]) - 5 * way, np.array([0, 0, 7]) + 5 * way, tube.radius))
        d.electrons(1, push=False)
        found.append(d.solve().levels[:3])
    assert found[1][0] == pytest.approx(found[0][0], abs=0.03) and np.diff(found[1]) == pytest.approx(np.diff(found[0]), rel=0.12)


def test_a_sheet_of_dipoles_is_a_step():
    """N mu / epsilon0 / permittivity, up toward the inside when the positive ends are outside."""
    surface = m.Surface(m.Material("shell", permittivity=3), 1.0, per_nm2=2, dipole=5)
    d = Device(4, height=20, step=0.25, edges="repeats")
    d.fill(m.Material("out", permittivity=3))
    d.put(m.Material("in", permittivity=3), box(100), height=8, surface=surface)
    d.electrons(None, level=-50.0)
    u = d.solve().field[:, 0, 0]
    assert u[4] - u[-4] == pytest.approx(Q * 2 * 5 * m.DEBYE / 3, rel=0.01) and u[-1] - u[-20] == pytest.approx(0, abs=1e-6)
    assert d._surfaces(1.0).sum() == pytest.approx(0, abs=1e-12)


def test_carboxyl_groups():
    assert m.ionised(4.76) == 0.5 and m.ionised(7, 3.13) > 0.999
    dry = m.carboxyl(per_nm2=2, ionised=0.5, counter=0.3)
    assert dry.dipole == pytest.approx(0.5 * 0.3 * 48.03, rel=1e-3) and dry.charge == 0 and m.carboxyl(ionised=0.5, free=True).charge == -0.5
    d = Device(12, height=12, step=0.4)
    d.fill(m.polymer())
    d.put(m.silica, circle(3), base=3, height=6, surface=m.carboxyl(per_nm2=1, ionised=0.4, free=True))
    rho = d.solid().donors
    area = 2 * math.pi * 3 * 6 + 2 * math.pi * 9
    assert rho.sum() == pytest.approx(0, abs=1e-9) and -rho[rho < 0].sum() * d.cells()[0] ** 3 == pytest.approx(0.4 * area, rel=0.15)


def test_cmc_is_nearly_all_salt_where_water_is_neutral():
    layer = m.carboxymethyl(ds=0.8, ph=7, outward=1, counter=0.3)
    assert layer.per_nm2 == pytest.approx(2) and layer.dipole == pytest.approx(0.3 * 48.03, rel=2e-3) and m.carboxymethyl(ph=3.8).dipole == pytest.approx(layer.dipole / 2, rel=2e-3)
    assert m.carboxymethyl(outward=-1).dipole < 0 == m.carboxymethyl(outward=0).dipole
    both = m.blend(m.cmc(permittivity=6), m.pvp(permittivity=4), 0.25)
    assert both.permittivity == 5.5 and both.band == -2 and m.blend(m.cmc(), m.pvp(), 0).name == "CMC"


def test_a_metal_bends_the_field_by_its_work_function():
    """Between two metals, in level with each other, the field drops by what their work functions differ by."""
    d = Device(3, height=10, step=0.25, edges="repeats")
    d.fill(m.Material("between", permittivity=2))
    d.ground("")
    d.put(m.Material("a", metal=5.1), box(100), height=2)
    d.put(m.Material("b", metal=4.3), box(100), base=8, height=2)
    d.electrons(None, level=-4.8)
    u = d.solve().field[:, 0, 0]
    assert u[0] == pytest.approx(0.3) and u[-1] == pytest.approx(-0.5) and np.ptp(np.diff(u[9:31])) < 1e-6


def test_holes_are_electrons_upside_down():
    levels = []
    for holes in (False, True):
        d = Device(10, height=10, step=0.5)
        d.fill(m.Material("out", mass=0.5, band=-1.0, gap=8.0, hole=0.5, permittivity=5))
        a = m.Material("in", mass=0.2, band=-3.0, gap=4.0, hole=0.2, permittivity=5)
        d.put(a, circle(3), base=2, height=6)
        (d.holes if holes else d.electrons)(3, donors=a)
        levels.append(d.solve().levels[:4])
    assert levels[1] - 7.0 == pytest.approx(levels[0] + 3.0, abs=1e-6)


def test_a_mixture_has_the_shares_that_were_asked_and_nothing_overlaps():
    d = Device(24, height=24, step=0.8, edges="repeats")
    d.fill(m.polymer())
    tube = m.nanotube(13, 0)
    got = d.mix({m.Rod(tube, 14): 0.01, m.Ball(m.cadmium_selenide, 2, surface=m.carboxyl(thickness=0.5)): 0.03, m.Ball(m.silica, 3.0): 0.05}, seed=3)
    assert got["silica"] == pytest.approx(0.05, abs=0.006) and got["CdSe"] == pytest.approx(0.03, abs=0.003) and got[tube.name] == pytest.approx(0.01, abs=0.002)
    shares = d.shares()
    assert sum(shares.values()) == pytest.approx(1)
    for thing in (m.silica, m.cadmium_selenide):        # what is drawn is what is there, so none hides another
        assert shares[thing].mean() == pytest.approx(got[thing.name], rel=0.06)
    again = Device(24, height=24, step=0.8, edges="repeats")
    again.mix({m.Ball(m.silica, 3.0): 0.05}, seed=3)
    assert len(again.parts) == round(got["silica"] * 24**3 / (4 / 3 * math.pi * 27))


def test_what_a_mixture_passes_on():
    """Layers along and across exactly; a few balls as Maxwell and Garnett say."""
    d = Device(8, height=4, step=0.25, edges="repeats")
    d.fill(m.Material("a", permittivity=2))
    d.put(m.Material("b", permittivity=10), box(4, 100))
    assert d.effective() == pytest.approx((2 * 2 * 10 / 12, 6), rel=1e-3)
    d = Device(10, height=10, step=0.25, edges="repeats")
    d.fill(m.Material("a", permittivity=2))
    ball = m.Material("b", permittivity=20)
    from wavefield.bodies import Ball
    d.put(ball, Ball((0, 0, 5), 3))
    share, more = d.shares()[ball].mean(), (20 - 2) / (20 + 4)
    assert d.effective()[0] == pytest.approx(2 * (1 + 2 * share * more) / (1 - share * more), rel=0.02)


def test_what_cannot_be_is_said():
    d = Device(8, height=8)
    d.fill(m.Material("low", band=-5))
    d.put(m.nanotube(13, 0), circle(0.7))
    with pytest.raises(ValueError, match="nothing holds"):
        d.solid()
    with pytest.raises(ValueError):
        m.carboxyl(ionised=2)
    with pytest.raises(ValueError, match="gap"):
        m.Material("x").of_holes()
