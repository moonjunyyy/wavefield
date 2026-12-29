"""Waves in structures against what is known exactly: Bessel's zeros, a ring with a flux through it, what a cut does."""
import numpy as np
import pytest
from m00nny_utils.simulator.deck import DeckError
from scipy.optimize import brentq
from scipy.special import jn_zeros, jv, yv

from wavefield.boxes import spaced
from wavefield.states import ELECTRON, States, going_round, winding
from wavefield.structure import Settings, Structure, StructureProgram

FINE = spaced(-1.1, 1.1, 0.03, [])
RING = 'unit("nm")\nsize(x=(-9, 9), y=(-9, 9))\nmesh(0.15)\ncircle("ring", cdse, diameter=14)\ncircle("hole", air, diameter=8)\n'


def ring(x, y):
    return np.minimum(1 - np.hypot(x, y), np.hypot(x, y) - 0.5)


def of_ring(order):
    """k^2 of the lowest wave between 0.5 and 1 that goes round so many times."""
    _of = lambda k: jv(order, k / 2) * yv(order, k) - yv(order, k / 2) * jv(order, k)       # noqa: E731
    return brentq(_of, 5.5, 7.5) ** 2


def test_a_round_well():
    _e, _w = (_s := States((FINE, FINE), lambda x, y: 1 - np.hypot(x, y))).solve(6)
    _exact = np.sort([*jn_zeros(0, 2), *np.repeat([jn_zeros(1, 1)[0], jn_zeros(2, 1)[0]], 2)]) ** 2
    assert np.abs(_e / _exact - 1).max() < 2.5e-3 and abs((np.abs(_w[0]) ** 2 * _s.size).sum() - 1) < 1e-12


def test_a_flux_moves_what_goes_round():
    _s = States((FINE, FINE), ring)
    for _flux, _orders in ((0.0, (0, 1, 1, 2, 2)), (0.5, (0.5, 0.5, 1.5, 1.5)), (0.25, (0.25, 0.75, 1.25))):
        _e = _s.solve(len(_orders), _flux, (0, 0))[0]
        assert np.abs(_e / [of_ring(_o) for _o in _orders] - 1).max() < 4e-3
    assert np.abs(_s.solve(3, 1.0, (0, 0))[0] / _s.solve(3)[0] - 1).max() < 1e-9     # a whole quantum is none


def test_a_cut_ring_feels_no_flux():
    _s = States((FINE, FINE), lambda x, y: np.minimum(ring(x, y), np.maximum(-x, np.abs(y) - 0.05)))
    assert np.abs(_s.moved(4)).max() < 1e-9 * _s.solve(1)[0][0]


def test_two_alike_are_one_that_goes_round():
    _s = States((FINE, FINE), ring)
    _e, _w = _s.solve(5)
    _of = lambda _v: lambda x, y: _v[np.searchsorted(_s.faces[1], y) - 1, np.searchsorted(_s.faces[0], x) - 1]       # noqa: E731
    assert sorted(abs(winding(_of(going_round(_e, _w, _i)), (0, 0), 0.75) or 0) for _i in range(5)) == [0, 1, 1, 2, 2]


def test_a_step_for_a_wall_and_a_floor():
    _f = spaced(-3, 3, 0.05, [])                # a square well: two of one dimension
    _s = States((_f, _f), lambda x, y: 1 - np.maximum(np.abs(x), np.abs(y)), wall=None)
    assert abs(_s.solve(1)[0][0] / (np.pi**2 / 2) - 1) < 2e-3
    _low = States((_f, _f), lambda x, y: np.full(np.broadcast(x, y).shape, 1.0), energy=lambda x, y: x**2 + y**2).solve(3)[0]
    assert np.abs(_low / [2, 4, 4] - 1).max() < 1e-2                                 # an oscillator


def test_a_deck_has_its_waves():
    _p = StructureProgram()
    _of = {}
    for _name, _more in (("whole", ""), ("cut", 'region("cut", air, x=(3, 8), y=(-0.5, 0.5))\n')):
        _settings, _deck = _p.scene_of(Settings(scene=RING + _more + 'wave("ring", mass=0.13, wall="ideal", about=(0, 0), states=5)\n', show="phase", graph="flux", state=3))
        _state = _of[_name] = _p.finish(_settings, _deck)
        assert np.abs(_p.picture(_state, _settings, 80)).max() > 0.5 and "eV" in _p.report(_state, _settings) and len(_p.curves(_state, _settings)) == 5
    _whole, _cut = _of["whole"], _of["cut"]
    _r, _e = 7.0, _whole.energies[0]
    _f = lambda k: jv(0, 4 * k) * yv(0, _r * k) - yv(0, 4 * k) * jv(0, _r * k)       # noqa: E731
    assert abs(_e / (ELECTRON / 0.13 * brentq(_f, 0.9, 1.2) ** 2) - 1) < 5e-3
    assert np.ptp(_whole.turned[1], 0).min() > 1e-3 and np.ptp(_cut.turned[1], 0).max() < 1e-8


def test_the_voltage_pushes_on_the_wave():
    _box = 'unit("nm")\nsize(x=10, y=10)\nregion("dot", oxide, x=(1, 9), y=(1, 9))\nregion("rest", oxide)\nregion("dot", oxide, x=(1, 9), y=(1, 9))\ncontact("bottom", 0)\ncontact("top", {0})\nside(left="mirror", right="mirror")\nwave("dot", wall="ideal")\n'
    _p = StructureProgram()
    _high = []
    for _v in (0, 1):
        _settings, _deck = _p.scene_of(Settings(scene=_box.format(_v), show="chance"))
        _s = _p.finish(_settings, _deck)
        _high.append(float((np.abs(_s.waves[0]) ** 2 * _s.states.size * _s.states.y[:, None]).sum()))
    assert abs(_high[0] - 5) < 1e-3 and _high[1] > 6.5                               # an electron goes to the plus


@pytest.mark.parametrize("line,said", [('wave("none")', "none"), ('wave("ring", mass=0)', "0"), ('wave("ring", about=(5.5, 0))', "about"), ('unit("cm")', "nm")])
def test_what_is_wrong_is_told(line, said):
    with pytest.raises(DeckError, match=said):
        Structure(RING + line)
