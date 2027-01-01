"""A matrix on the cells of a box, as grid.h has it, on the processor or on a card (m00nny_utils.util.devices): who calls these need not know which."""
from m00nny_utils.util import devices
from m00nny_utils.util.words import say

from .native import native


def solve(matrix, right, x, tolerance, most, floating, threads):
    """(turns, what is left): x, which is where it begins, becomes what the matrix makes `right` of. In 64 bits: it goes far below what 32 could tell."""
    _name = say("the potential", "전위")
    _on = devices.choose(_name, x.size, 300_000, able=("double",), single_is_right=False)
    return devices.run(_name, _on, lambda _on: native.solve(matrix, right, x, tolerance, most, floating, threads, _on.device))


def filter(matrix, block, degree, bottom, cut, top, single, threads):
    """Leaves of each row what lies below `cut`. single: where nothing else is asked for; what comes of it is measured in 64 bits all the same."""
    _name = say("the levels", "준위")
    _on = devices.choose(_name, block.size, 3_000_000, usual="single" if single else "double", cpu=("double", "single"))
    devices.run(_name, _on, lambda _on: native.filter(matrix, block, degree, bottom, cut, top, _on.single, threads, _on.device))
