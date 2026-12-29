"""From what size on a singular place of a shape, and one of an arrangement, does something to a wave.

    python studies/scales.py out.json

Lengths against the wavelength 2 pi / k of the level itself, so the numbers hold for any wave of div grad psi + k^2 psi = 0 with psi = 0 on
the walls; the barriers are those of a particle."""
import json
import sys

import numpy as np

from wavefield.boxes import spaced
from wavefield.states import States


def faces(low, high, step, *marks):
    return spaced(low, high, step, list(marks))


def level(fx, fy, depth, **more):
    return States((fx, fy), depth, **more).solve(1)[0][0]


def box(x, y, x0, x1, y0, y1):
    return np.minimum(np.minimum(x - x0, x1 - x), np.minimum(y - y0, y1 - y))


def shapes():
    """[(what, exponent expected or None, sizes / wavelength, change of the energy / energy)]"""
    _all = []

    def sweep(name, expected, sizes, make, step=0.02, at=(0.0, 0.0), plain=None, area=(-1.05, 1.05)):
        _l, _de = [], []
        for _s in sizes:
            _m = [(at[_i] - 1.6 * _s, at[_i] + 1.6 * _s, _s / 14) for _i in (0, 1)]
            _fx, _fy = (faces(*area, step, _m[_i]) for _i in (0, 1))
            _e0, _e = level(_fx, _fy, plain), level(_fx, _fy, make(_s))
            _l.append(_s * np.sqrt(_e0) / (2 * np.pi))
            _de.append(abs(_e / _e0 - 1))
        _all.append((name, expected, _l, _de))

    _square = lambda x, y: box(x, y, -1, 1, -1, 1)                              # noqa: E731
    _many = np.geomspace(0.01, 0.3, 9)
    sweep("corner90", 4.0, np.geomspace(0.1, 0.9, 7), lambda r: lambda x, y: np.minimum(_square(x, y), np.where((x > 1 - r) & (y > 1 - r), r - np.hypot(x - 1 + r, y - 1 + r), 9)), at=(1, 1), plain=_square)
    sweep("dent180", 2.0, _many, lambda a: lambda x, y: np.minimum(_square(x, y), np.hypot(x - 1, y) - a), at=(1, 0), plain=_square)
    _ell = lambda x, y: np.minimum(_square(x, y), np.maximum(-x, -y))           # noqa: E731  the corner of 270 degrees is at 0, 0

    def filled(r):                              # the corner of the wall rounded: (r, r) is the middle of the arc
        return lambda x, y: np.where((x > 0) & (y > 0) & (x < r) & (y < r) & (_square(x, y) > 0), np.hypot(x - r, y - r) - r, _ell(x, y))
    sweep("corner270", 4 / 3, _many, filled, plain=_ell)
    _w = 0.004
    _crack = lambda tip: lambda x, y: np.minimum(_square(x, y), np.maximum(tip - x, np.abs(y) - _w / 2))      # noqa: E731  a wall from x = tip on
    _l, _de = [], []
    for _s in np.geomspace(0.02, 0.3, 8):
        _fx, _fy = faces(-1.05, 1.05, 0.02, (-_s - 0.01, 0.01, min(0.0015, _s / 14))), faces(-1.05, 1.05, 0.02, (-0.01, 0.01, 0.001))
        _e0, _e = level(_fx, _fy, _crack(0.0)), level(_fx, _fy, _crack(-_s))
        _l.append(_s * np.sqrt(_e0) / (2 * np.pi)), _de.append(abs(_e / _e0 - 1))
    _all.append(("crack360", 1.0, _l, _de))
    sweep("hole", None, np.geomspace(1e-4, 0.3, 12), lambda a: lambda x, y: np.minimum(_square(x, y), np.hypot(x, y) - a), plain=_square)
    return _all


def ring(middle=1.0, wide=0.4, off=0.0, gap=0.0):
    """Depth in a ring; off: how far its hole is from its middle; gap: a cut through it at the right."""
    def depth(x, y):
        _d = np.minimum(middle + wide / 2 - np.hypot(x, y), np.hypot(x - off, y) - (middle - wide / 2))
        return _d if not gap else np.minimum(_d, np.maximum(-x, np.abs(y) - gap / 2))
    return depth


def cuts():
    """How much of the going round is left behind a cut: {wall: [kappa gap, share]}"""
    _out = {}
    for _wall in (100.0, 200.0, 400.0):
        _rows, _whole = [], None
        for _gap in (0.0, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.2, 0.25):
            _fy = faces(-1.6, 1.6, 0.025, (-0.13, 0.13, 0.01))
            _s = States((faces(-1.6, 1.6, 0.025), _fy), ring(gap=_gap), wall=_wall)
            _e = _s.solve(1)[0][0]
            _m = abs(_s.moved(1)[0])
            _whole = _whole or _m
            _rows.append((float(np.sqrt(max(_wall - _e, 0)) * _gap), float(_m / _whole), float(_e)))
        _out[_wall] = _rows
    return _out


def uneven():
    """The same for a hole that is off the middle: {width: [(change of width / width), share]}"""
    _out = {}
    for _wide in (0.6, 0.4, 0.25):
        _rows, _whole = [], None
        for _part in (0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15, 0.3):
            _f = faces(-1.35, 1.35, _wide / 22)
            _m = abs(States((_f, _f), ring(1.0, _wide, _part * _wide)).moved(1)[0])
            _whole = _whole or _m
            _rows.append((_part, float(_m / _whole)))
        _out[_wide] = _rows
    return _out


ORDERS = {"same": (0,) * 8, "12341234": (0, 1, 2, 3, 0, 1, 2, 3), "12344321": (0, 1, 2, 3, 3, 2, 1, 0), "alternate": (0, 1) * 4}


def dots(gap, step=0.0, order=(0,) * 8, wall=60.0, wide=1.0):
    """Eight round wells of a diameter `wide` on a ring; the floor of each is step x its place in the order (how high a post is sets it)."""
    _r = (wide + gap) / 2 / np.sin(np.pi / 8)
    _at = [(_r * np.cos((_i + 0.5) * np.pi / 4), _r * np.sin((_i + 0.5) * np.pi / 4)) for _i in range(8)]
    _f = faces(-_r - wide, _r + wide, 0.05)

    def depth(x, y):
        return np.max([wide / 2 - np.hypot(x - _a, y - _b) for _a, _b in _at], 0)

    def floor(x, y):
        _d = np.array([np.hypot(x - _a, y - _b) for _a, _b in _at])
        return step * np.asarray(order, float)[np.argmin(_d, 0)]
    return States((_f, _f), depth, wall=wall, energy=floor)


def arranged():
    """gaps: [kappa gap, width of the band / energy]; orders: {order: [step of the floor / width of the band, spread over the wells, share of the going round]}"""
    _gaps = []
    for _gap in (0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6):
        _e = dots(_gap).solve(8)[0]
        _gaps.append((float(np.sqrt(60 - _e.mean()) * _gap), float((_e[-1] - _e[0]) / _e.mean())))
    _s = dots(0.1)
    _e = _s.solve(8)[0]
    _band, _whole = _e[-1] - _e[0], abs(_s.moved(1)[0])
    _out = {}
    for _name, _order in ORDERS.items():
        _rows = []
        for _part in (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0) if _name != "same" else (0.0,):
            _s = dots(0.1, _part * _band, _order)
            _v = np.abs(_s.solve(1)[1][0]) ** 2 * _s.size
            _x, _y = np.meshgrid(_s.x, _s.y)
            _in = np.bincount(((np.arctan2(_y, _x) % (2 * np.pi)) // (np.pi / 4)).astype(int).ravel(), _v.ravel(), 8)
            _rows.append((_part, float(1 / (_in**2).sum()), float(abs(_s.moved(1)[0]) / _whole)))
        _out[_name] = _rows
    return {"gaps": _gaps, "band": float(_band), "energy": float(_e.mean()), "orders": _out}


def sent(order, radius, degrees=90.0):
    """What a ring of posts sends out, against what they would each alone: posts are points, the step of the order is a phase.
    radius: against the wavelength."""
    _n = len(order)
    _a = np.exp(1j * np.radians(degrees) * np.asarray(order, float))
    _t = 2 * np.pi * np.arange(_n) / _n
    _d = 2 * radius * np.abs(np.sin((_t[:, None] - _t[None, :]) / 2))
    return float((_a.conj()[:, None] * _a[None, :] * np.sinc(2 * _d)).sum().real / _n)


def main(path):
    _r = np.geomspace(0.03, 3, 120)
    _all = {"shapes": shapes(), "cuts": cuts(), "uneven": uneven(), "arranged": arranged(),
            "sent": {"radius": _r.tolist(), **{_n: [sent(_o, _x) for _x in _r] for _n, _o in ORDERS.items() if _n != "alternate"}, "12345678 (45)": [sent(range(8), _x, 45.0) for _x in _r]}}
    with open(path, "w") as f:
        json.dump(_all, f)
    for _name, _expected, _l, _de in _all["shapes"]:
        print(_name, "slope", np.round(np.polyfit(np.log(_l[:5]), np.log(_de[:5]), 1)[0], 3), "expected", _expected, [f"{_a:.3g}:{_b:.2e}" for _a, _b in zip(_l, _de)])
    for _k in ("cuts", "uneven", "arranged"):
        print(_k, {_n: np.round(_v, 4).tolist() for _n, _v in (_all[_k].items() if _k != "arranged" else [("gaps", _all[_k]["gaps"]), *_all[_k]["orders"].items()])})
    for _n in _all["sent"]:
        if _n != "radius":
            print("sent", _n, [round(sent(ORDERS.get(_n, range(8)), _x, 45.0 if "45" in _n else 90.0), 4) for _x in (0.05, 0.1, 0.2, 0.3, 0.5, 1, 2)])


if __name__ == "__main__":
    main(sys.argv[1])
