"""The kernels of the light in space against the processor's own way (an OpenCL of the processor is enough for it)."""
import numpy as np
import pytest
from m00nny_utils.util import devices
from wavefield.native import native
from wavefield.structure import Settings, StructureProgram

CARDS = [_k for _k in ("cuda", "mps", "opencl") if devices.found()[_k][0]]
DOUBLES = bool(CARDS) and devices.found()[CARDS[0]][3]
SCENES = {
    "absorbs, open": 'size(x=2, y=2, z=2)\nregion("bar", gold, x=(0.8, 1.2), y=(1, 1.4), z=(0.7, 1.3))\nlight(1.6)\nmesh(0.1)\n',
    "across": 'size(x=2, y=2, z=2)\nregion("bar", silicon, x=(0.8, 1.2), y=(1, 1.4), z=(0.7, 1.3))\nlight(1.6, polarization="s")\nmesh(0.1)\n',
    "goes round": 'size(x=2, y=2, z=2)\nregion("base", silica, y=(0, 1))\nregion("bar", gold, x=(0.8, 1.2), y=(1, 1.2))\nlight(1.6)\nmesh(0.1)\nside(left="repeat", right="repeat", front="repeat", back="repeat")\n',
}


@pytest.mark.skipif(not CARDS, reason="no card here")
@pytest.mark.parametrize("which", list(SCENES))
def test_light_in_space(which):
    _program, _found = StructureProgram(), {}
    for _where in ("cpu", CARDS[0]):
        devices.want(_where)
        try:
            _deck = _program.scene_of(Settings(scene=SCENES[which]))[1]
            _space = _deck.lit(_deck.beam["wavelength"])
            _result = _space.solve()
        finally:
            devices.want()
        _found[_where] = _space.fields, _result
    (_a, _r), (_b, _q) = _found.values()
    assert np.abs(_a - _b).max() < 1e-5 * np.abs(_a).max()
    for _name in ("scattered", "absorbed", "reflected", "passed"):
        if getattr(_r, _name, None) is not None:
            assert getattr(_q, _name) == pytest.approx(getattr(_r, _name), rel=1e-4, abs=1e-6)


def test_cuda_takes_the_kernels():
    try:
        _ptx = native.cuda_ptx(True)
    except RuntimeError as _error:
        pytest.skip(str(_error))
    assert ".entry advance(" in _ptx


def matrix(shape=(9, 12, 14), more=False, floating=False):
    """Any couplings through the faces, those round the box too, and a diagonal that holds them."""
    _r = np.random.default_rng(3)
    _faces = [_r.uniform(0.2, 1, shape) for _ in range(3)]
    _own = sum(_f + np.roll(_f, -1, _a) for _f, _a in zip(_faces, (2, 1, 0))) + (0 if floating else _r.uniform(0, 0.3, shape))
    if not more:
        return (*_faces, _own)
    _rows, _n = np.array([3, 200, 1111], np.int32), int(np.prod(shape))
    _columns = np.concatenate([np.sort(_r.choice(_n, 5, replace=False)) for _ in _rows]).astype(np.int32)
    return (*_faces, _own, _rows, np.array([0, 5, 10, 15], np.int32), _columns, _r.uniform(0, 0.1, 15))


@pytest.mark.skipif(not CARDS, reason="no card here")
@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("more", [False, True])
def test_the_filter_of_the_levels(more, single):
    if not single and not DOUBLES:
        pytest.skip("it has no 64-bit numbers")
    _m = matrix(more=more)
    _a = np.random.default_rng(1).standard_normal((5, _m[3].size))
    _b = _a.copy()
    native.filter(_m, _a, 24, -0.01, 1.0, 8.0, single, 2)
    native.filter(_m, _b, 24, -0.01, 1.0, 8.0, single, 2, CARDS[0])
    assert np.abs(_a - _b).max() < (1e-5 if single else 1e-12) * np.abs(_a).max()


@pytest.mark.skipif(not DOUBLES, reason="no card with 64-bit numbers here")
@pytest.mark.parametrize("floating", [False, True])
def test_the_potential(floating):
    _m = matrix(floating=floating)
    _b = np.random.default_rng(2).standard_normal(_m[3].size)
    _all = []
    for _where in ("cpu", CARDS[0]):
        _x = np.zeros_like(_b)
        _turns, _left = native.solve(_m, _b, _x, 1e-10, 2000, floating, 2, _where)
        assert _left < 1e-10 and 5 < _turns < 500
        _all.append(_x - _x.mean() if floating else _x)
    assert np.abs(_all[0] - _all[1]).max() < 1e-8 * np.abs(_all[0]).max()
