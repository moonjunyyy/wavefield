import numpy as np
import pytest

from m00nny_utils.gl.context import OffscreenContext
from m00nny_utils.gl.field_view import FieldView, render


def test_field_view_draws_sign_solid_and_margin():
    try:
        OffscreenContext().close()
    except (OSError, RuntimeError) as error:
        pytest.skip(f"no off-screen OpenGL here: {error}")
    values = np.ones((40, 40), complex)
    values[:20] = -1  # the lower half
    values[15:25, 15:25] = np.nan
    view = FieldView(scale=1.0)
    view.set(values)
    p = render(view, 200, 100).astype(int)
    assert (p[50, 5] == 255).all()                      # beside the square field
    assert p[10, 60, 0] > p[10, 60, 2] and p[90, 60, 2] > p[90, 60, 0]   # above: plus, red; below: minus, blue
    assert np.ptp(p[50, 100]) < 10 and p[50, 100, 0] < 90                 # the solid in the middle
    turned = render(view, 200, 100, phase=np.pi).astype(int)
    assert turned[10, 60, 2] > turned[10, 60, 0]
