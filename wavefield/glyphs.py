"""The small pictures of the panel that only this program shows (m00nny_utils.simulator.glyphs has the rest)."""
import numpy as np
from m00nny_utils.simulator.glyphs import tool as standard  # noqa: F401
from m00nny_utils.simulator.glyphs import BLUE, GREY, RED, arrow, pen, ring, several, wave


def _rays(*rows):
    return [_s for _y in rows for _s in arrow(0.02, _y, 0.26, _y, BLUE, 1.4, 0.08)]


def _star(x, y, size, arms=4, thick=0.3):
    _all = []
    for _i in range(arms):
        _a, _b = 2 * np.pi * _i / arms, 2 * np.pi * (_i + 0.5) / arms
        _n = np.array([-np.sin(_a), np.cos(_a)]) * thick / 2
        _r = np.array([np.cos(_a), np.sin(_a)])
        _all += [_r - _n, _r + _n, thick / 2 / np.sin(np.pi / arms) * np.array([np.cos(_b), np.sin(_b)])]
    return np.array(_all) * size + [x, y]


def _posts(heights):
    _w = 0.8 / len(heights)
    return [([[0.03, 0.1], [0.97, 0.1]], 1.5, False, GREY)] + [
        ([[0.1 + _i * _w + 0.2 * _w, 0.1], [0.1 + _i * _w + 0.8 * _w, 0.1], [0.1 + _i * _w + 0.8 * _w, 0.1 + _h], [0.1 + _i * _w + 0.2 * _w, 0.1 + _h]], 1, True, None)
        for _i, _h in enumerate(heights)]


def example(choice):
    if choice == "circle":
        return _rays(0.7, 0.5, 0.3) + [(ring(0.55, 0.5, 0.2), 1, True, None)]
    if choice == "folded":
        return _rays(0.8, 0.2) + [(_star(0.58, 0.5, 0.38), 1, True, None)]
    if choice == "crescent":
        _t = np.linspace(0, 2 * np.pi, 60)
        _r = 0.32 * (1 - 0.6 * np.exp(-(np.angle(np.exp(1j * _t)) / 0.55) ** 2))
        return _rays(0.7, 0.3) + [(np.stack([0.58 + _r * np.cos(_t), 0.5 + _r * np.sin(_t)], -1), 1, True, None)]
    if choice == "lattice":
        return several(4, 0.07)
    if choice == "sizes":
        return [(ring((_i + 0.5) / 4, (_j + 0.5) / 4, 0.03 + 0.022 * ((_i + _j) % 4)), 1, True, None) for _i in range(4) for _j in range(4)]
    if choice == "octagon":
        return [(ring(0.5 + 0.38 * np.cos(_a), 0.5 + 0.38 * np.sin(_a), 0.04 + 0.018 * (_i % 4)), 1, True, None) for _i, _a in enumerate(np.arange(8) * np.pi / 4)]
    if choice == "pillars":
        return _posts((0.62,) * 4) + arrow(0.5, 0.98, 0.5, 0.78, BLUE, 1.4, 0.09)
    if choice == "steps":
        return _posts((0.35, 0.68) * 2) + arrow(0.5, 0.98, 0.5, 0.8, BLUE, 1.4, 0.09)
    return pen()


def show(choice):
    if choice == "chance":                      # where most of them are
        return [(ring(0.5, 0.5, _r), 1, False, RED) for _r in (0.42, 0.3)] + [(ring(0.5, 0.5, 0.17), 1, True, RED)]
    if choice == "energy":                      # levels, one of them meant
        return [([[0.15, _y], [0.85, _y]], 1.4, False, GREY) for _y in (0.15, 0.32, 0.82)] + [([[0.15, 0.56], [0.85, 0.56]], 3, False, RED)]
    if choice == "potential":
        return [([[0, 0.8], [0.28, 0.8], [0.28, 0.2], [0.72, 0.2], [0.72, 0.8], [1, 0.8]], 1.7, False, None)]
    if choice == "wave":
        return [wave(0.68, RED, 0.12), wave(0.32, BLUE, 0.12)]
    _x = np.linspace(0, 1, 40)
    return [(np.stack([_x, 0.15 + 0.65 * np.exp(-((_x - 0.5) / 0.16) ** 2)], -1), 1.8, False, RED), ([[0, 0.12], [1, 0.12]], 1, False, GREY)]


def _hollow(x, top, wide=0.2, bottom=0.1):
    """A pillar whose top is hollow, cut through."""
    _t = np.linspace(np.pi, 2 * np.pi, 16)
    _dish = np.stack([x + 0.72 * wide / 2 * np.cos(_t), top + 0.45 * wide * np.sin(_t)], -1)
    return (np.concatenate([[[x - wide / 2, bottom], [x - wide / 2, top]], _dish, [[x + wide / 2, top], [x + wide / 2, bottom]]]), 1, True, None)


def tips(choice):
    """Of the program of the interface: its examples, views and regions."""
    _ground = ([[0.03, 0.1], [0.97, 0.1]], 1.5, False, GREY)
    if choice == "one":
        return [_ground, _hollow(0.5, 0.6), *arrow(0.5, 0.97, 0.5, 0.72, RED, 1.5, 0.1)]
    if choice == "steps":
        return [_ground, *(_hollow(_x, _h, 0.15) for _x, _h in ((0.16, 0.38), (0.39, 0.66), (0.62, 0.38), (0.85, 0.66)))]
    if choice == "octagon":
        return [(ring(0.5 + 0.38 * np.cos(_a), 0.5 + 0.38 * np.sin(_a), 0.04 + 0.018 * (_i % 4)), 1, True, None) for _i, _a in enumerate(np.arange(8) * np.pi / 4)]
    if choice == "printed":
        return [_ground, *(_hollow(_x, _h, 0.05) for _x, _h in ((0.2, 0.5), (0.4, 0.92), (0.6, 0.5), (0.8, 0.92)))]
    if choice == "shape":
        return [_ground, ([[0.34, 0.1], [0.42, 0.4], [0.3, 0.7], [0.3, 0.88], [0.4, 0.88], [0.44, 0.74], [0.56, 0.74], [0.6, 0.88], [0.7, 0.88], [0.7, 0.7], [0.58, 0.4], [0.66, 0.1]], 1, True, None)]
    if choice == "resonant":
        return [_ground, _hollow(0.5, 0.5, 0.3), *(([[_x, 0.62], [_x, 0.62 + _y]], 1.6, False, RED) for _x, _y in ((0.38, 0.3), (0.44, 0.12), (0.5, 0.06), (0.56, 0.12), (0.62, 0.3)))]
    if choice == "added":
        return [_hollow(0.5, 0.45, 0.24), *((ring(0.5, 0.45, _r, turn=np.pi), 1.4, False, RED) for _r in (0.24, 0.36, 0.46))]
    if choice == "mutual":
        return [_hollow(0.25, 0.7), _hollow(0.75, 0.7), *arrow(0.42, 0.5, 0.6, 0.5, RED, 1.5, 0.09), *arrow(0.58, 0.32, 0.4, 0.32, BLUE, 1.5, 0.09)]
    if choice == "tip":
        return [_hollow(0.5, 0.62, 0.62, 0.0)]
    if choice == "whole":
        return [_ground, *(_hollow(_x, _h, 0.12) for _x, _h in ((0.2, 0.45), (0.5, 0.85), (0.8, 0.45)))]
    if choice == "top":
        return [(ring(_x, _y, 0.11), 1.6, False, None) for _x in (0.27, 0.73) for _y in (0.27, 0.73)]
    if choice == "pillar":
        return [(ring(0.5, 0.5, 0.3), 1, True, None)]
    return pen()


def toward(value):
    _a = np.deg2rad(value)
    _d = 0.42 * np.array([np.cos(_a), np.sin(_a)])
    return arrow(*(0.5 - _d), *(0.5 + _d), BLUE, 2, 0.2)


def frequency(value):
    _x = np.linspace(0, 1, 60)
    return [(np.stack([_x, 0.5 + 0.25 * np.sin(2 * np.pi * (1 + 3 * value) * _x)], -1), 1.6, False, None)]


def wall(choice):
    """The wave beside a wall: nothing there, or as high as it can be."""
    _x = np.linspace(0.2, 1, 40)
    _y = np.sin(9 * (_x - 0.2)) if choice == "zero" else np.cos(9 * (_x - 0.2))
    return [([[0.05, 0.1], [0.2, 0.1], [0.2, 0.9], [0.05, 0.9]], 1, True, GREY), (np.stack([_x, 0.5 + 0.28 * _y], -1), 1.7, False, RED)]


def tool(choice):
    return toward(25)
