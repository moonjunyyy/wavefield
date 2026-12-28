import numpy as np
import pytest

from m00nny_utils.gui.picture import render_curves, render_field


@pytest.fixture(autouse=True)
def drawing():
    try:
        render_field(np.ones((2, 2)), 4, 4)
    except RuntimeError as error:
        pytest.skip(f"no off-screen OpenGL here: {error}")


def test_field_draws_sign_solid_and_margin():
    values = np.ones((40, 40), complex)
    values[:20] = -1  # the lower half
    values[15:25, 15:25] = np.nan
    p = render_field(values, 200, 100, scale=1.0).astype(int)
    assert (p[50, 5] == 255).all()                      # beside the square field
    assert p[10, 60, 0] > p[10, 60, 2] and p[90, 60, 2] > p[90, 60, 0]   # above: plus, red; below: minus, blue
    assert np.ptp(p[50, 100]) < 10 and p[50, 100, 0] < 90                 # the solid in the middle
    turned = render_field(values, 200, 100, scale=1.0, phase=np.pi).astype(int)
    assert turned[10, 60, 2] > turned[10, 60, 0]


def test_field_takes_every_kind_of_number_and_order():
    values = np.arange(12.0).reshape(3, 4) - 5
    wanted = render_field(values, 40, 30)
    for other in (values.astype(np.float32), values.astype(complex), values.astype(np.complex64), values.astype(int),
                  np.asfortranarray(values)):
        assert np.abs(render_field(other, 40, 30).astype(int) - wanted).max() <= 1
    with pytest.raises(ValueError):
        render_field(np.ones(3), 4, 4)


def test_curves_go_where_their_numbers_say():
    x = np.linspace(0, 1, 50)
    p = render_curves([(x, x, "up"), (x, np.where(x < 0.5, 0.5, np.nan), "half")], 200, 100)
    line = p[..., 3] > 200
    row = lambda y: 100 - y / 1.06 * 100  # noqa: E731  the axis goes 6 % over the highest
    for at in (0.25, 0.75):
        found = np.flatnonzero(line[:, int(at * 200)] & (p[:, int(at * 200), 2] > p[:, int(at * 200), 0]))   # the blue one
        assert abs(found.mean() - row(at)) < 2
    brown = (p[..., 3] > 200) & (p[..., 0].astype(int) > p[..., 2] + 60)
    assert brown[:, :95].any() and not brown[:, 105:].any()      # not drawn where it is not a number
    assert 0.5 < brown[:, 10:80].any(axis=0).mean() < 0.85       # the second is dashed, 6 on and 3 off
