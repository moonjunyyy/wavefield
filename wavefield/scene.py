"""What the wave meets, as a text of a line each (readme.md has the words):

    pattern lattice
    order 1,2,3,4
    wall circle at 3 0 size 0.6
    wall picture "star.svg" at 0 3 size 1 turn 20 height 4
    frequency 0.5

The shapes and how a line is read are m00nny_utils.simulator's; here a shape becomes the smooth outline of a wall.
"""
import math

import numpy as np
from m00nny_utils.simulator.scene import Scene as Shapes
from m00nny_utils.simulator.scene import SceneError
from m00nny_utils.util.words import say

from . import curves


class Scene(Shapes):
    LOW, SIDE = -5.0, 10.0                      # what a per cent is of; the picture itself is as wide as what stands in it
    WORDS = {"height": 1}

    def given(self, item):
        if item.outside:
            raise SceneError(say("a wave meets walls from outside: `outside` is not for them", "파동은 벽의 바깥에 있습니다. outside 는 쓸 수 없습니다"))
        if item.given.get("height", 1) <= 0:
            raise SceneError(say("a height is above 0", "높이는 0보다 커야 합니다"))

    def walls(self):
        """(place x + i y, angle, outline, height or None) of each; walls that are alike have the same outline object."""
        _known, _all = {}, []
        for _item in self.items:
            _g = _item.given
            _key = (_item.shape, *(repr(_g.get(_n)) for _n in ("size", "file", "views", "width", "points")), repr(np.subtract(_g["to"], _g["from"])) if "from" in _g else "",
                    0 if _item.shape in ("circle", "ball") else _g.get("turn", 0), _item.line if _item.shape == "where" else "")
            if _key not in _known:
                _known[_key] = self._curve(_item)
            _curve, _off = _known[_key]
            _x, _y = self.middle(_item)
            _all.append((complex(_x, _y) + _off, math.radians(_g.get("turn", 0)) if _item.shape in ("circle", "ball") else 0.0, _curve, _g.get("height")))
        return _all

    def _curve(self, item):
        """(outline about its own centre, where that is from the middle of the item)."""
        if item.shape in ("circle", "ball"):    # exactly
            _s = item.given["size"]
            _wide, _high = _s[0] / 2, (_s[1] if len(_s) > 1 else _s[0]) / 2
            return (curves.circle().scaled(_wide) if _wide == _high else curves.ellipse(_wide, _high)), 0j
        try:
            _p = self.outline(item)
            _x, _y = _p[:, 0], _p[:, 1]
            _u, _v = np.roll(_x, -1), np.roll(_y, -1)
            _cross = _x * _v - _u * _y
            _centre = complex(((_x + _u) * _cross).sum(), ((_y + _v) * _cross).sum()) / (3 * _cross.sum())
            return curves.from_points(_p, 0.012), _centre
        except ValueError as _error:
            raise SceneError(say(f"line {item.line + 1}: ", f"{item.line + 1}번째 줄: ") + str(_error)) from None
