"""m00nny_utils.blocks against the same matrices written out and solved whole, on every device this machine has."""
import numpy as np
import pytest

from m00nny_utils.blocks.solver import Blocks, devices, solve

SIZE = 300


def _matrix(random, height, width, kinds, count, row_stride, column_stride, step=1):
    """Blocks at places of chance (rows in steps of `step`), some over each other, and the same matrix in full."""
    _numbers = lambda *_shape: random.normal(size=_shape) + 1j * random.normal(size=_shape)
    _bank = .05 * _numbers(kinds, height, width)
    _entries = np.stack([step * random.integers(0, (SIZE - (height - 1) * row_stride) // step, count),
                         random.integers(0, SIZE - (width - 1) * column_stride, count), random.integers(0, kinds, count)], axis=1)
    _full = np.zeros((SIZE, SIZE), complex)
    for _row, _column, _kind in _entries:
        _full[np.ix_(_row + np.arange(height) * row_stride, _column + np.arange(width) * column_stride)] += _bank[_kind]
    return Blocks(_bank, _entries, (SIZE, SIZE), row_stride, column_stride), _full


@pytest.fixture(scope="module")
def system():
    _random = np.random.default_rng(0)
    _a, _full_a = _matrix(_random, 7, 5, 9, 150, 1, 3, step=7)
    _b, _full_b = _matrix(_random, 11, 11, 4, 60, 1, 1, step=11)
    _right = _random.normal(size=SIZE) + 1j * _random.normal(size=SIZE)
    return (_a, _b), (_full_a, _full_b), _right, np.linalg.solve(np.eye(SIZE) - _full_a @ _full_b, _right)


@pytest.mark.parametrize("shape", [(7, 5, 9, 150, 1, 3), (3, 13, 5, 100, 4, 2), (49, 49, 2, 6, 1, 1), (1, 1, 3, 50, 1, 1)])
def test_product(shape):
    _random = np.random.default_rng(1)
    _blocks, _full = _matrix(_random, *shape)
    _x = _random.normal(size=SIZE) + 1j * _random.normal(size=SIZE)
    assert np.allclose(_blocks @ _x, _full @ _x, rtol=0, atol=1e-12)


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("device, threads", [("cpu", 1), ("cpu", 4), ("opencl", 1), ("cuda", 1)])
def test_solution(system, device, threads, single):
    if device != "cpu" and device not in devices():
        pytest.skip(f"no {device} here")
    _factors, _, _right, _exact = system
    _x, _how = solve(_factors, _right, 1e-10, device, single, threads)
    assert _how.left <= 1e-10
    assert np.abs(_x - _exact).max() < 1e-8 * np.abs(_exact).max()


def test_begins_again(system):
    _factors, _, _right, _exact = system
    _x, _how = solve(_factors, _right, 1e-10, "cpu", restart=5, cycles=400)
    assert _how.cycles > 1 and np.abs(_x - _exact).max() < 1e-8 * np.abs(_exact).max()


def test_refuses(system):
    _factors, _, _right, _ = system
    with pytest.raises(ValueError):
        Blocks(np.ones((1, 2, 2)), [[SIZE - 1, 0, 0]], (SIZE, SIZE)) @ _right
    with pytest.raises(ValueError):
        solve(_factors, _right[:-1], device="cpu")
    with pytest.raises(ValueError):
        solve(_factors, _right * np.nan, device="cpu")
    with pytest.raises(ValueError):
        solve(_factors, _right, device="tpu")


@pytest.mark.skipif(not devices(), reason="no card here")
def test_card_refuses_rows_that_overlap_in_part():
    _blocks = Blocks(np.ones((1, 2, 2)), [[0, 0, 0], [1, 0, 0]], (4, 4))
    with pytest.raises(ValueError):
        solve([_blocks], np.ones(4), device=next(iter(devices())))
