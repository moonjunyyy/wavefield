"""The program without a window: its scenes against what is solved without one, and the three programs it once was."""
import csv
import dataclasses

import numpy as np
import pytest
from m00nny_utils.simulator.scene import SceneError

from wavefield import curves, model
from wavefield.program import EXAMPLES, ProgramSettings, Wavefield
from wavefield.scene import Scene

SIM = Wavefield()


def solved(text, **more):
    settings, scene = SIM.scene_of(ProgramSettings(scene=text, **more))
    kind, problem = SIM.problem(settings, scene)
    return model.solve(kind, problem=problem)


@pytest.mark.parametrize("example", [e for e in EXAMPLES if e != "own"])
def test_every_example(example):
    settings, scene = SIM.scene_of(ProgramSettings(example=example))
    state = SIM.finish(settings, scene)
    picture = SIM.picture(state, settings, 40)
    assert picture.shape == (40, 40) and np.isfinite(picture).any() and SIM.report(state, settings)
    names = SIM.relevant(settings)
    assert {"example", "show", "scene", "tool", "file", "pattern", "standing"} <= set(names) and ("height" in names) == settings.standing


def test_what_is_placed_is_what_a_pattern_places():
    a = solved("pattern lattice\ncolumns 2\nrows 1\nsize 0.3\nfrequency 0.6\n")
    b = solved("wall circle at -0.5 0 size 0.6\nwall circle at 0.5 0 size 0.6\nfrequency 0.6\n")
    assert np.allclose(np.sort(a.gain()), np.sort(b.gain()), atol=1e-9) and abs(a.cross_section()[0] - b.cross_section()[0]) < 1e-9
    a = solved("pattern lattice\ncolumns 2\nrows 1\nsize 0.2\nheight 2\nheights 1,2\nfrequency 0.4\nstanding yes\n")
    b = solved("wall circle at -0.5 0 size 0.4 height 1\nwall circle at 0.5 0 size 0.4 height 2\nfrequency 0.4\nstanding yes\n")
    assert np.allclose(np.sort(a.tips()), np.sort(b.tips()), atol=1e-7)


def test_a_pattern_and_what_is_placed_beside_it():
    wave = solved("pattern lattice\ncolumns 3\nrows 1\nwall box at 0 2 size 0.8 0.5 turn 30\nwall circle at 0 -2 size 0.8 0.4 turn 20\n")
    assert len(wave.places) == 5 and abs(wave.cross_section()[1]) < 1e-6


@pytest.mark.parametrize("line,wide,high,area", [("circle at 1 2 size 2", 2, 2, np.pi), ("circle at 1 2 size 2 1", 2, 1, np.pi / 2), ("box at 1 2 size 2 1", 2, 1, 2), ("line from 0 2 to 2 2 width 0.4", 2.4, 0.4, 0.8 + 0.04 * np.pi),
                                                 ("polygon points 0,1 2,1 2,3 0,3", 2, 2, 4), ("where (x - 1)^2 + (y - 2)^2 < 1", 2, 2, np.pi)])
def test_a_shape_becomes_an_outline(line, wide, high, area):
    (at, turn, curve, height), = Scene("wall " + line).walls()
    z = curve.at(np.linspace(0, 2 * np.pi, 400))
    assert abs(at - (1 + 2j)) < 0.02 and height is None and turn == 0
    assert abs(np.ptp(z.real) - wide) < 0.06 * wide and abs(np.ptp(z.imag) - high) < 0.1 and abs(curve.area() / area - 1) < 0.03


def test_a_picture_becomes_a_wall(tmp_path):
    (tmp_path / "a.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><circle cx="5" cy="5" r="4"/></svg>')
    (_, _, curve, _), = Scene('wall picture "a.svg" at 0 0 size 2', tmp_path).walls()
    a, b = (model.ShapeWave(c, 2.5, "zero").T for c in (curve, curves.circle()))
    n = (len(a) - len(b)) // 2
    a = a[n:len(a) - n or None, n:len(a) - n or None] if n > 0 else a
    b = b[-n:n or None, -n:n or None] if n < 0 else b
    assert np.abs(a - b).max() < 0.03


@pytest.mark.parametrize("text", ["wall outside circle at 0 0 size 1", "wall circle at 0 0 size 1 height 0", "wall circle", "wind 1 0", "frequency much"])
def test_wrong_lines(text):
    with pytest.raises(SceneError):
        Scene(text, known={"frequency": float}).walls()


def test_nothing_stands_there():
    with pytest.raises(ValueError):
        solved("pattern none\n")


@pytest.mark.parametrize("words,settings", [
    (["shape", "--outline", "crescent", "--frequency", "0.5"], model.ShapeSettings(outline="crescent", frequency=0.5)),
    (["arrangement", "--order", "1,2", "--columns", "3", "--rows", "2", "--start", "0.6", "--stop", "0.7"], model.ArrangementSettings(order="1,2", columns=3, rows=2, start=0.6, stop=0.7)),
    (["pillars", "--columns", "2", "--rows", "1", "--height", "2", "--stop", "0.3"], model.PillarSettings(columns=2, rows=1, height=2.0, stop=0.3))])
def test_the_three_programs_it_was(words, settings, tmp_path):
    """The same words give the same sweep as before."""
    table = tmp_path / "a.csv"
    assert SIM.main([*words, "--sweep", str(table)]) == 0
    with open(table) as f:
        rows = list(csv.reader(f))
    f, values = model.sweep(settings)
    assert np.allclose(np.array(rows[1:], float), np.stack([f, *values.values()], -1), rtol=1e-9)


def test_settings_that_a_slider_changes_stay_in_the_text():
    settings, scene = SIM.scene_of(ProgramSettings(scene="pattern one\nwall free\nfrequency 0.7\n"))
    assert settings.wall == "free" and not scene.items and dataclasses.asdict(SIM.kind(settings, scene))["frequency"] == 0.7
