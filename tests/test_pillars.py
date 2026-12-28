import numpy as np
import pytest
from scipy.special import eval_legendre, spherical_jn, spherical_yn

from wavefield import arrangement, curves, model
from wavefield.pillar import RaisedOutline, RoundPillar
from wavefield.shape import orders_for
from wavefield.standing import StandingWave
from wavefield.vertical import Vertical

ONE = arrangement.from_table([[0.0, 0.0]])[0]
K, TILT, TOWARD = 2.7, np.deg2rad(35), 0.7
WAVE = (K * np.cos(TILT), K * np.sin(TILT))


def ball(wall, a, place, height):
    """Exact: half a ball on the ground is a ball in free space, met by the wave and by its mirror image."""
    n = np.arange(30)
    x = np.array([place.real, place.imag, height])
    r = np.linalg.norm(x)

    def h(at, slope=False):
        return spherical_jn(n, K * at, slope) + 1j * spherical_yn(n, K * at, slope)

    t = -spherical_jn(n, K * a, wall == "free") / h(a, wall == "free")
    total = 0
    for up, size in ((-1, 1), (1, -1 if wall == "zero" else 1)):
        d = np.array([np.sin(TILT) * np.cos(TOWARD), np.sin(TILT) * np.sin(TOWARD), up * np.cos(TILT)])
        total += size * (np.exp(1j * K * d @ x) + np.sum((2 * n + 1) * 1j ** n * t * h(r) * eval_legendre(n, d @ x / r)))
    return total


@pytest.mark.parametrize("wall", ["zero", "free"])
def test_steps_that_near_a_ball_near_its_exact_wave(wall):
    a, places, heights = 0.8, np.array([1.1 + 0.3j, -1.5 + 0.9j, 0.1 - 0.95j]), np.array([0.05, 0.4, 1.0])
    exact = np.array([[ball(wall, a, z, h) for z in places] for h in heights])
    off = []
    for steps in (6, 12):
        rim = a * np.sin((np.arange(steps) + 1) / steps * np.pi / 2)
        floor = a * np.cos((np.arange(steps) + 0.5) / steps * np.pi / 2)
        vertical = Vertical(K, floor, wall, wall, degree=5, above=0.6)
        pillar = RoundPillar(vertical, list(zip(rim, floor)), *WAVE, orders_for(K * a))
        off.append(np.abs(StandingWave(ONE, [pillar], TOWARD).field(places, heights) - exact).max())
    assert off[1] < 0.035 and off[1] < 0.6 * off[0]     # the steps' own error, which halves with them


@pytest.mark.parametrize("wall", ["zero", "free"])
def test_a_round_outline_agrees_with_a_round_pillar(wall):
    vertical = Vertical(K, [1.2], wall, "zero", corners=[1.2], degree=6)
    common = (*WAVE, orders_for(K * 0.5))
    pillars = [RoundPillar(vertical, [(0.5, 1.2)], *common),
               RaisedOutline(vertical, curves.circle().scaled(0.5), 1.2, *common, nodes=128, waves=10)]
    places, heights = np.array([1.1 + 0.3j, 0.2]), np.array([0.5, 1.3])
    one, other = (StandingWave(ONE, [p], TOWARD) for p in pillars)
    np.testing.assert_allclose(one.tips(), other.tips(), rtol=1e-3)
    np.testing.assert_allclose(one.field(places, heights), other.field(places, heights), atol=2e-3)


@pytest.mark.parametrize("wall", ["zero", "free"])
def test_walls_and_tops_hold_among_pillars_of_two_heights(wall):
    settings = model.PillarSettings(wall=wall, columns=2, rows=2, heights="1,2", height=1.6, size=0.2, tilt=30.0,
                                    direction=20.0, hollow=0.5, frequency=0.5)
    wave = model.solve(settings)
    assert wave.how.left < 1e-6 and {p.height for p in wave.pillars} == {0.8, 1.6}
    ring = np.exp(1j * np.arange(12) / 12 * 2 * np.pi)
    for i in range(4):
        pillar, at = wave.pillars[wave.places.size[i]], wave.places.position[i]
        h, r = pillar.height, pillar.radius
        beside, over = np.array([0.2, 0.5, 0.9]) * h, np.array([h + 0.1, h + 0.4])
        outside = wave.field(at + r * (1 + 1e-9) * ring, np.concatenate([beside, over]))
        inside = wave.field(at + r * (1 - 1e-9) * ring, np.concatenate([beside, over]))
        assert np.isnan(inside[:3]).all()
        assert np.abs(outside[3:] - inside[3:]).max() < 1e-5      # one wave across the surface over the wall
        if wall == "zero":
            assert np.abs(outside[:3]).max() < 1e-4
        else:
            step = 1e-4
            slope = (wave.field(at + (r + step) * ring, beside) - outside[:3]) / step
            assert np.abs(slope).max() < 1e-3 * np.abs(outside).max() * wave.vertical.k


def test_the_open_end_does_not_matter():
    tips = []
    for layer, above in ((1.0, None), (1.3, 1.5)):
        vertical = Vertical(K, [5.0], corners=[5.0], layer=layer, above=above)
        pillar = RoundPillar(vertical, [(0.3, 5.0)], *WAVE, 6)
        tips.append(StandingWave(ONE, [pillar], TOWARD).field(np.array([0.5, 2j]), np.array([1.0, 5.2])))
    np.testing.assert_allclose(tips[0], tips[1], atol=1e-3)


def test_a_pillar_far_from_the_others_is_alone():
    settings = model.PillarSettings(columns=1, rows=1)
    wave = model.solve(settings)
    np.testing.assert_allclose(wave.tips(), wave.alone())
