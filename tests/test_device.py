"""Electrons in a device against what can be known without this program: closed boxes, a round well, a capacitor, a depleted layer."""
import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import jv, kv

from wavefield import device as dev
from wavefield.device import Device, around, box, circle, device, knob, polygon
from wavefield.electrons import C, Filling, K, Q, Solid, _eigen, finest, holds, solve
from wavefield.workbench import contour, workbench


def solid(shape, step, **more):
    one = np.ones(shape)
    return Solid(**{"step": step, "mass": one, "band": 0 * one, "permittivity": one, "donors": 0 * one, "gates": np.full(shape, np.nan)} | more)


def lowest(which, count=2, **more):
    return finest(solve(which, Filling(count, push=False), threads=2, **more))


def test_a_closed_box_has_its_levels():
    """Of the cells themselves they are known exactly, and those near the box's as the square of the step."""
    turns = np.array([[1, 1, 1], [1, 1, 2], [1, 2, 1], [2, 1, 1], [1, 2, 2], [2, 1, 2], [2, 2, 1], [1, 1, 3]])
    for n in (12, 24):
        step = 8 / n
        found = lowest(solid((n, n, n), step)).levels[:8]
        assert np.allclose(found, (4 * C / step**2 * np.sin(math.pi * turns * step / 16) ** 2).sum(1), rtol=1e-6)
        assert np.abs(found / (C * (math.pi * turns / 8) ** 2).sum(1) - 1).max() < 7 / n**2


def test_a_round_well_with_another_mass_outside():
    radius, wall, inside, outside = 4.0, 0.3, 0.067, 0.09

    def match(energy, turns):
        k, q = math.sqrt(energy * inside / C), math.sqrt((wall - energy) * outside / C)
        slope_in = (jv(turns - 1, k * radius) - jv(turns + 1, k * radius)) / 2 * k
        slope_out = -(kv(turns - 1, q * radius) + kv(turns + 1, q * radius)) / 2 * q
        return slope_in / inside * kv(turns, q * radius) - slope_out / outside * jv(turns, k * radius)

    d = Device(30, step=0.25)
    d.fill(d.material("out", mass=outside, band=wall))
    d.put(d.material("in", mass=inside), circle(radius))
    d.electrons(0.1, push=False)
    found = d.solve()
    assert np.allclose(found.levels[:3], [brentq(match, 1e-3, 0.2, (0,)), *[brentq(match, 0.05, 0.28, (1,))] * 2], rtol=2e-3)


def test_what_is_found_solves_the_equation_and_its_waves_are_apart():
    d = octagon_like()
    found = d.solve()
    waves = found.waves.reshape(len(found.levels), -1)
    assert np.allclose(waves @ waves.T * found.solid.cell, np.eye(len(waves)), atol=1e-8) and found.doubt < 1e-4
    assert found.count == pytest.approx(6) and found.chance.sum() * found.solid.cell == pytest.approx(1) and found.off < 1e-4
    assert found.held.max() <= 2 + 1e-12


def octagon_like(**more):
    d = Device(16, height=10, step=0.8, **more)
    d.fill(d.material("out", mass=0.1, permittivity=10))
    pillar = d.material("pillar", mass=0.1, permittivity=10, band=-0.6)
    for place in around(4, 4.5):
        d.put(pillar, circle(2), at=place, height=6)
    d.electrons(6, donors=pillar)
    return d


def test_single_precision_gives_the_same():
    d = octagon_like()
    double = d.solve()
    d.electrons(6, donors=d.materials["pillar"], precision="single")
    single = d.solve()
    assert np.allclose(single.levels, double.levels, atol=1e-6) and np.abs(single.chance - double.chance).max() < 1e-5 * double.chance.max()


def test_it_is_as_symmetric_as_the_device():
    density = octagon_like().solve().density
    for other in (density[:, ::-1], density[:, :, ::-1], density.transpose(0, 2, 1)):
        assert np.allclose(density, other, atol=2e-4 * density.max())


def test_electrons_push_each_other_apart():
    d = octagon_like()
    d.left_in = None
    pushed = d.solve()
    d.filling.push = False
    free = d.solve()
    spread = lambda e: 1 / (e.chance**2).sum()       # noqa: E731
    assert spread(pushed) > 1.05 * spread(free) and pushed.levels[0] > free.levels[0]


def test_a_capacitor():
    """Two plates, a volt between them, nothing in it: the field is even, also through two materials."""
    shape = (20, 4, 4)
    gates, permittivity = np.full(shape, np.nan), np.ones(shape)
    gates[0], gates[-1], permittivity[10:] = 0.0, 1.0, 3.0
    found = finest(solve(solid(shape, 1.0, gates=gates, permittivity=permittivity, band=np.full(shape, 50.0), ground=""), Filling(None, 0.0), threads=2))
    u = -found.field[:, 1, 2]
    lower, upper = u[2] - u[1], u[-2] - u[-3]
    assert lower == pytest.approx(3 * upper, rel=1e-5) and np.ptp(np.diff(u[1:10])) < 1e-6
    assert u[1] == pytest.approx(lower, rel=1e-5) and 9.5 * lower + 9.5 * upper == pytest.approx(1.0, rel=1e-5)     # from the middle of the metal's cells


def test_donors_without_electrons_bend_the_field_as_they_should():
    """An even charge between a ground and a free end: U = - Q N (L z - z^2 / 2) / permittivity."""
    shape, many = (40, 4, 4), 1e-3
    found = finest(solve(solid(shape, 0.5, donors=np.full(shape, many), permittivity=np.full(shape, 10.0), band=np.full(shape, 50.0)), Filling(None, 0.0), threads=2))
    z = (np.arange(40) + 0.5) * 0.5
    assert np.allclose(found.field[:, 0, 0], -Q * many / 10 * (20 * z - z**2 / 2), rtol=2e-3, atol=1e-3)


def test_how_many_electrons_an_endless_level_holds():
    """Cold: 2 k / pi for a nanometre; and the slope is the slope."""
    warm = 4 * K
    for energy in (-0.02, -0.3):
        assert holds(np.array([energy]), warm, 0.067)[0][0] == pytest.approx(2 / math.pi * math.sqrt(-energy * 0.067 / C), rel=1e-3)
    e = np.array([-0.01, 0.0, 0.01])
    for mass in (None, 0.067):
        up, down = holds(e + 5e-4, 77 * K, mass)[0], holds(e - 5e-4, 77 * K, mass)[0]
        assert np.allclose((down - up) / 1e-3, holds(e, 77 * K, mass)[1], rtol=2e-3)


def test_an_edge_that_repeats_goes_on():
    d = Device(8, step=0.5, edges="repeats")
    d.fill(d.material("one"))
    d.electrons(0.01, push=False)
    levels = d.solve().levels
    assert abs(levels[0]) < 1e-6 and levels[1:5] == pytest.approx(C * (2 * math.pi / 8) ** 2, rel=0.02)


def test_shares_follow_the_edge():
    d = Device(20, step=1.0)
    d.fill(d.material("a"))
    b = d.material("b")
    d.put(b, circle(4.3))
    assert d.shares()[b].sum() == pytest.approx(math.pi * 4.3**2, rel=0.01)
    d.put(d.materials["a"], circle(2))
    assert d.shares()[b].sum() == pytest.approx(math.pi * (4.3**2 - 4), rel=0.02)
    assert sum(d.shares().values()) == pytest.approx(1)


def test_shapes_join_and_are_taken_from_each_other():
    square = polygon([(-1, -1), (1, -1), (1, 1), (-1, 1)])
    x, y = np.random.default_rng(1).uniform(-3, 3, (2, 200))
    assert np.allclose(square.depth(x, y), box(2).depth(x, y))
    both = circle(2) - box(1)
    assert both.depth(0, 0) < 0 < both.depth(1.2, 0) and (circle(1) | circle(1).moved(3, 0)).depth(3, 0) == pytest.approx(1)
    assert box(4, 1).turned(90).depth(0, 1.5) > 0 > box(4, 1).depth(0, 1.5)


def test_a_contour_is_where_it_is_zero():
    x = np.linspace(-2, 2, 81)
    lines = contour(1.3 - np.hypot(x[None], x[:, None]), x, x)
    assert np.allclose(np.hypot(lines[:, 0], lines[:, 1]), 1.3, atol=2e-3)
    assert np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]).sum() == pytest.approx(2 * math.pi * 1.3, rel=2e-3)


@device(begin={"one": {}, "two": {"radius": 2.0}})
def small(radius=knob(3.0, 1.0, 4.0, "nm"), height=knob(5.0, 1.0, 8.0), count=knob(2, 1, 8), step=1.0):
    """A pillar"""
    d = Device(12, height=8, step=step)
    d.fill(d.material("out", mass=0.1))
    d.put(d.material("in", mass=0.1, band=-1.0), circle(radius), height=height)
    d.electrons(count)
    return d


def test_a_device_is_a_program(tmp_path, capsys):
    bench = workbench(small)
    assert bench.main(["--radius", "2.5", "--show", "wave", "--picture", str(tmp_path / "a.png"), "--pixels", "200"]) == 0
    assert (tmp_path / "a.png").stat().st_size > 2000
    assert bench.main(["--scene", "radius 2\nput circle at 3 0 size 2 height 4\n", "--table", str(tmp_path / "a.csv")]) == 0
    assert (tmp_path / "a.csv").read_text().count("\n") > 100
    assert bench.main(["--over", "radius=1.5,2.5,3.5", "--table", str(tmp_path / "b.csv")]) == 0
    rows = [line.split(",") for line in (tmp_path / "b.csv").read_text().split()]
    inside = [float(row[rows[0].index("in_in")]) for row in rows[1:]]
    assert len(rows) == 4 and inside == sorted(inside)
    capsys.readouterr()
    assert bench.main(["--over", "nothing=1"]) == 2 and "nothing" not in capsys.readouterr().out


@pytest.mark.parametrize("wrong", [lambda d: d.electrons(0), lambda d: d.ground("up"), lambda d: d.put(d.material("x"), circle(1), height=2), lambda d: d.material("x", mass=0)])
def test_what_makes_no_sense_is_said(wrong):
    with pytest.raises(ValueError):
        wrong(Device(5))


def test_a_knob_that_the_window_has_is_refused():
    with pytest.raises(TypeError, match="scene"):
        workbench(dev.Built(lambda scene=1.0: None))


def volume(d, material, coarser=1.0):
    return d.shares(coarser)[material].sum() * d.cells(coarser)[0] ** 3


def room(step=0.5):
    d = Device(20, height=20, step=step)
    d.fill(d.material("out"))
    return d, d.material("in")


def test_a_straight_path_is_a_pillar():
    d, wire = room()
    d.sweep(wire, box(4, 2).turned(30), [(1, 2, 3), (1, 2, 15)])
    e, pillar = room()
    e.put(pillar, box(4, 2).turned(30), at=(1, 2), base=3, height=12)
    assert np.allclose(d.shares()[wire], e.shares()[pillar], atol=1e-9)


def test_what_is_swept_has_its_section_times_its_way():
    d, wire = room()
    d.sweep(wire, circle(1.5), [(6 * math.cos(a), 6 * math.sin(a), 10) for a in np.arange(12) * math.pi / 6], closed=True)
    e, lathe = room()
    e.turn(lathe, circle(1.5).moved(6, 10))
    assert volume(d, wire) == pytest.approx(2 * math.pi * 6 * math.pi * 1.5**2, rel=0.02)
    assert volume(e, lathe) == pytest.approx(2 * math.pi * 6 * math.pi * 1.5**2, rel=0.01) and np.abs(d.shares()[wire] - e.shares()[lathe]).max() < 0.2


def test_twist_keeps_the_volume_and_narrow_makes_a_cone():
    d, a = room()
    d.put(a, box(6, 2), base=2, height=15, twist=180)
    assert volume(d, a) == pytest.approx(6 * 2 * 15, rel=0.03)
    d, a = room()
    d.put(a, circle(5), base=2, height=15, narrow=0.2)
    assert volume(d, a) == pytest.approx(math.pi * 15 / 3 * (25 + 5 + 1), rel=0.02)
    d, a = room()
    d.turn(a, box(8, 6).moved(0, 5), degrees=90)
    assert volume(d, a) == pytest.approx(math.pi * 16 * 6 / 4, rel=0.03)


def test_a_picture_and_its_curves_stand_as_pillars(tmp_path):
    from m00nny_utils.simulator import vectors
    from m00nny_utils.util.png import save_png
    t = np.arange(48) + 0.5
    far = np.hypot(t[None] - 24, t[:, None] - 24)
    save_png(str(tmp_path / "a.png"), np.repeat(np.where((far < 20) & (far > 9), 0, 255).astype(np.uint8)[..., None], 3, -1))
    assert vectors.main([str(tmp_path / "a.png"), str(tmp_path / "a.svg")]) == 0
    for name, width in (("a.png", 9.6), ("a.svg", 8.0)):    # an SVG is as wide as what is drawn in it
        shape = dev.picture(str(tmp_path / name), width)
        ring = np.array([shape.depth(6 * math.cos(a), 6 * math.sin(a)) for a in np.linspace(0, 6.28, 200)])
        assert shape.depth(0, 0) == pytest.approx(-1.8, abs=0.1) and np.allclose(ring, -2, atol=0.12)       # half a dot is 0.1


def test_a_body_from_a_file_is_as_large_as_it_is_said(tmp_path):
    corners = np.array([[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 3]], float)      # upright, z 3
    with open(tmp_path / "a.obj", "w") as f:
        f.writelines(f"v {x} {y} {z}\n" for x, y, z in corners)
        f.write("f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n")
    d, a = room()
    d.model(a, str(tmp_path / "a.obj"), 10, base=2)
    assert volume(d, a) == pytest.approx(10 * 5 * 15 / 6, rel=0.05)
    share = d.shares()[a]
    heights = share.sum((1, 2)) @ d.cells()[3] / share.sum()
    assert heights == pytest.approx(2 + 15 / 4, abs=0.3)            # its foot is below
    x = share.sum((0, 1)) @ d.cells()[1] / share.sum()
    y = share.sum((0, 2)) @ d.cells()[2] / share.sum()
    assert x == pytest.approx(-2.5, abs=0.2) and y == pytest.approx(-1.25, abs=0.2)


def test_levels_come_even_where_the_quick_way_gives_up(monkeypatch):
    def gives_up(matrix):
        raise np.linalg.LinAlgError("Eigenvalues did not converge")
    _a = np.random.default_rng(1).normal(size=(9, 9))
    _a = _a + _a.T
    monkeypatch.setattr(np.linalg, "eigh", gives_up)
    _d, _v = _eigen(_a)
    assert np.allclose(_a @ _v, _v * _d, atol=1e-12)
