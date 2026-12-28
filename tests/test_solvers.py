import numpy as np
import pytest
from scipy.special import h1vp, hankel1, jv, jvp

from wavefield import arrangement, curves
from wavefield.arrangement import ArrangementWave
from wavefield.model import ArrangementSettings, ShapeSettings, picture, solve, sweep
from wavefield.shape import WALLS, ShapeWave, plane_wave


@pytest.mark.parametrize("wall", WALLS)
@pytest.mark.parametrize("k", [0.7, 3.0])
def test_circle_is_the_known_solution(wall, k):
    s = ShapeWave(curves.circle(), k, wall)
    known = -(jv(s.m, k) / hankel1(s.m, k) if wall == "zero" else jvp(s.m, k) / h1vp(s.m, k))
    assert np.abs(s.T - np.diag(known)).max() < 1e-10


@pytest.mark.parametrize("wall", WALLS)
@pytest.mark.parametrize("curve", [curves.folded(), curves.folded(opened=0.5), curves.polygon(3), curves.crescent(0.6)])
def test_a_shape_loses_nothing_and_gains_digits_with_nodes(wall, curve):
    errors = [ShapeWave(curve, 2.5, wall, nodes=n).error for n in (64, 128, 256)]
    assert errors[2] < 1e-8 and (errors[2] < errors[0] / 100 or errors[0] < 1e-11)
    s = ShapeWave(curve, 2.5, wall)
    sign = (-1.0) ** (s.m[:, None] + s.m)
    assert np.abs(s.T - sign * s.T[::-1, ::-1].T).max() < 1e-5  # reciprocity: source and listener change places


def test_unfolding_keeps_the_skin():
    lengths = [curves.folded(opened=o).perimeter() for o in (0, 0.3, 0.7, 1)]
    assert np.ptp(lengths) < 1e-9


@pytest.mark.parametrize("wall", WALLS)
def test_field_obeys_the_equation_and_the_wall(wall):
    curve = curves.folded(opened=0.3).scaled(0.2)
    places = arrangement.disordered(arrangement.lattice(3, 2)[0], 0.02, 20, 1)
    s = ShapeWave(curve, 5.0, wall)
    w = ArrangementWave(places, [s], 0.4)
    h, at = 0.01, 1.7 + 0.33j
    q = w.field(at.real + h * np.arange(-1, 2), at.imag + h * np.arange(-1, 2))
    assert abs((q[0, 1] + q[2, 1] + q[1, 0] + q[1, 2] - 4 * q[1, 1]) / h ** 2 + 25 * q[1, 1]) < 0.02 * 25 * abs(q[1, 1])
    turn, step = np.exp(1j * places.turn[2]), 0.001  # below the radius of the corners
    psi = [np.array([w.field([p.real], [p.imag], detail=96)[0, 0] for p in
                     places.position[2] + turn * (s.z + s.normal * step * i)[::16]]) for i in (1, 2, 3)]
    at_wall = 3 * psi[0] - 3 * psi[1] + psi[2] if wall == "zero" else (-2.5 * psi[0] + 4 * psi[1] - 1.5 * psi[2]) / step / 5
    assert np.abs(at_wall).max() < 0.01


def test_one_place_is_the_shape_alone_and_far_places_do_not_meet():
    s = ShapeWave(curves.circle().scaled(0.25), 4.0, "zero")
    assert ArrangementWave(arrangement.lattice(1, 1)[0], [s]).gain() == pytest.approx([1.0])
    far = ArrangementWave(arrangement.from_table([[0, 0], [4000, 0]])[0], [s])
    assert far.gain() == pytest.approx([1.0, 1.0], abs=0.02)


def test_arrangement_loses_nothing_and_has_settled_in_its_orders():
    places = arrangement.lattice(6, 6)[0]
    a, b = (ArrangementWave(places, [ShapeWave(curves.circle().scaled(0.25), 2 * np.pi * 0.66, "zero", orders=n)], 1.0)
            for n in (7, 10))
    assert a.cross_section()[1] < 1e-9
    assert np.abs(a.gain() - b.gain()).max() < 1e-4 * b.gain().max()


def test_turning_everything_changes_nothing():
    curve = curves.folded().scaled(0.2)
    s = ShapeWave(curve, 5.0, "free")
    places = arrangement.rings(5, 2, twist=10)[0]
    turned = arrangement.Places(places.position * np.exp(0.7j), places.size, places.turn + 0.7)
    a, b = ArrangementWave(places, [s], 0.3).gain(), ArrangementWave(turned, [s], 1.0).gain()
    assert a == pytest.approx(b, rel=1e-6)


def test_overlap_is_refused():
    with pytest.raises(ValueError, match="too near"):
        ArrangementWave(arrangement.lattice(2, 1)[0], [ShapeWave(curves.circle().scaled(0.51), 1.0)])


def test_orders_of_size_go_around():
    places, sizes = arrangement.rings(8, order=(1, 2, 3, 4, 4, 3, 2, 1))
    assert list(sizes[places.size]) == [1, 2, 3, 4, 4, 3, 2, 1]


def test_sweep_closes_in_on_a_peak():
    f, values = sweep(ArrangementSettings(columns=4, rows=4, start=0.6, stop=0.75), count=12)
    y = values["strongest (alone = 1)"]
    assert np.diff(f).min() < 0.15 / 11 / 8
    dense = [solve(ArrangementSettings(columns=4, rows=4), v).gain().max() for v in np.linspace(0.6, 0.75, 300)]
    assert y.max() > 0.97 * max(dense)


def test_a_file_outline(tmp_path):
    path = tmp_path / "o.csv"
    path.write_text("0,0\n2,0\n2,1\n0,1\n")
    settings = ShapeSettings(outline="file", file=str(path))
    values = picture(settings, solve(settings), 40)
    assert np.isnan(values).any() and np.isfinite(values).any()
