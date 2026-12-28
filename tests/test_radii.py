"""What a picture takes from a few radii (pillar.Radii) against the waves themselves at every place."""
import numpy as np

from wavefield import model


def test_waves_over_a_hollow_top():
    _pillar = model.solve(model.PillarSettings(columns=1, rows=1, height=2., hollow=.5)).pillars[0]
    _inner = 0.0
    for _i, (_edge, _) in enumerate(_pillar.profile):
        _r = np.linspace(_inner, _edge, 57)
        for _got, _want in zip(_pillar._waves(_i, _r), _pillar._radial(_i, _r, slice(None))):
            assert np.abs(_got - np.array(_want)).max() < 1e-9
        _inner = _edge
