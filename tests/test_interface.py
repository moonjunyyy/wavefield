"""The charge on interfaces against what is known exactly, and the program that shows it."""
import os
import subprocess
import sys

import numpy as np
import pytest
from m00nny_utils.simulator.trial import NoDisplay, display, on, use

from wavefield.build import Script, dielectric, pillar, turned
from wavefield.interface import Interfaces, Pillar, arc, tip
from wavefield.tips import EXAMPLES, Settings, Tips

SIM = Tips()


def bump():
    return Pillar([arc((0, 0), 1.0, 0.0, np.pi / 2)], 0.3)


@pytest.mark.parametrize("permittivity", [None, 4.0, -5 + 0.1j])
def test_half_a_ball_on_the_ground(permittivity):
    """Its image makes it a ball in a field that is the same everywhere: 3 e / (e + 2) at its top."""
    found = Interfaces([0.7 - 0.2j], [0], [bump()]).solve(permittivity)
    top, share = (3, 1) if permittivity is None else (3 * permittivity / (permittivity + 2), (permittivity - 1) / (permittivity + 2))
    assert np.abs(found.outside(0) + top * found.stand.kinds[0].z).max() < 5e-6
    p = np.array([0.3, 0.2, 1.7])
    assert abs(found.field([p + [0.7, -0.2, 0]])[0, 0] - p[2] * (1 - share / np.linalg.norm(p) ** 3)) < 1e-6


def pillars(count=3, spacing=3.0, fine=1.0):
    kinds = []
    for height in (3.0, 6.0):
        line = tip(0.5, height, 0.3, 0.05)
        kinds.append(Pillar(line, 2.0 / fine, [(line[0].length + line[1].length / 2, 0.05 / fine)]))
    return Interfaces((np.arange(count) - 1) * spacing, [i % 2 for i in range(count)], kinds)


def test_conductors_are_at_zero_and_finer_panels_change_little():
    found = pillars().solve()
    assert found.astray() < 5e-4
    assert np.abs(pillars(fine=2).solve().strongest() / found.strongest() - 1).max() < 2e-3
    field = found.field([[0.1, 0, 5.69], [1.5, 0, 0.0]])      # just above the hollow, and on the ground
    assert abs(field[0, 0]) < 0.05 and abs(field[1, 0]) < 1e-12


def test_neighbours_shield_and_far_ones_do_not():
    near, far = pillars(spacing=3.0).solve(), pillars(spacing=300.0).solve()
    alone = np.abs(near.alone[1]).max()
    assert near.strongest()[1] < 0.98 * alone and abs(far.strongest()[1] / alone - 1) < 1e-3
    assert near.strongest()[0] == pytest.approx(near.strongest()[2], rel=1e-6)


def test_the_field_is_the_slope_of_the_potential():
    found, p, h = pillars().solve(), np.array([0.62, 0.1, 6.05]), 1e-4
    slope = [(found.field([p + h * e]) - found.field([p - h * e]))[0, 0].real / (2 * h) for e in np.eye(3)]
    assert np.allclose(-np.array(slope), found.field([p])[0, 1:].real, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("hollow", [0.0, 0.2, 0.45, 1.5])
def test_the_line_of_a_tip_has_no_corner(hollow):
    line = tip(0.5, 6.0, hollow, 0.05)
    for a, b in zip(line, line[1:]):
        assert np.allclose(np.array(a.at(1.0)), np.array(b.at(0.0)), atol=1e-9)
    assert np.allclose(line[-1].at(1.0)[:2], (0, 6.0 - hollow), atol=1e-9)


@pytest.mark.parametrize("example", [e for e in EXAMPLES if e != "own"])
def test_every_example(example):
    settings, scene = SIM.scene_of(Settings(example=example))
    state = SIM.finish(settings, scene)
    for region in ("tip", "whole", "top"):
        settings.region = region
        assert np.isfinite(SIM.picture(state, settings, 24)).any() and SIM.outlines(state, settings).shape[1] == 5
    assert SIM.report(state, settings) and {"scene", "over"} <= set(SIM.relevant(settings))


def run(text):
    settings, scene = SIM.scene_of(Settings(scene=text))
    return settings, scene, SIM.finish(settings, scene)


def test_a_stronger_field_only_scales_it():
    (sa, _, a), (sb, _, b) = (run(f"field({f})\nput(pillar(height=4))\n") for f in (1, 2.5))
    assert np.allclose(2.5 * SIM.picture(a, sa, 20), SIM.picture(b, sb, 20), equal_nan=True)


def test_a_line_of_ones_own_is_the_pillar_it_draws():
    """The flat pillar as points, and the ball that a single rounded corner on the axis makes."""
    flat = turned([(0.5, 0), (0.5, 4), (0, 4)], rim=0.05)
    a, b = (run(f"put({t})\n")[2].charged for t in ("turned([(0.5, 0), (0.5, 4), (0, 4)], rim=0.05)", "pillar(height=4, hollow=0, rim=0.05)"))
    assert flat.width == 1 and flat.height == pytest.approx(4) and a.strongest()[0] == pytest.approx(b.strongest()[0], rel=1e-3)
    for shape in (turned([(0.5, 0), (0, 3)], rim=0.1), turned([(0.5, 0), (0.5, 3), (0.3, 3), (0.3, 2.5, 0.1), (0, 2.4)], rim=0.03)):
        for p, q in zip(shape.pieces, shape.pieces[1:]):
            assert np.allclose(np.array(p.at(1.0)), np.array(q.at(0.0)), atol=1e-9)
        r, _, nr, nz = shape.pieces[-1].at(1.0)
        assert abs(r) < 1e-12 and abs(nr) < 1e-9 and nz == pytest.approx(1)


def test_each_pillar_has_its_material():
    _, _, state = run("put(pillar(height=4), 0, 0)\nput(pillar(height=4), 3, 0, dielectric(4))\n")
    found = state.charged
    assert found.permittivity == [None, 4] and found.astray() < 1e-3
    assert found.strongest()[1] < 0.6 * found.strongest()[0] and np.isfinite(found.field([[3, 0, 2]])).all()


@pytest.mark.parametrize("text,said", [("put(pillar())\nput(pillar(rim=1))", "2"), ("x = (", "1"), ("field(1)\n\nput(nothing)", "3"), ("put(turned([(1, 0), (1, 2)]))", "1"),
                                       ("a = 1\nput(3)", "2"), ("dielectric(0.5)", "1"), ("def f():\n    return 1 / 0\nf()", "2")])
def test_what_is_wrong_is_told_with_its_line(text, said):
    with pytest.raises(ValueError, match=said):
        Script(text)


def test_nothing_or_too_near():
    for text in ("field(1)", "put(pillar())\nput(pillar(), 0.5, 0)"):
        with pytest.raises(ValueError):
            run(text)
    assert dielectric(-15, 0.3).permittivity == -15 + 0.3j and pillar().but(height=3).height == 3


def test_a_script_from_the_command_line(tmp_path):
    (tmp_path / "a.py").write_text("put(pillar(height=3))\n")
    done = subprocess.run([sys.executable, "-m", "wavefield", "tips", str(tmp_path / "a.py"), "--table", str(tmp_path / "a.csv")], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0 and len((tmp_path / "a.csv").read_text().splitlines()) > 50, done.stderr


def test_the_window(tmp_path):
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), str(tmp_path / "a.png")], env=on(number), capture_output=True, text=True, timeout=300)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def user(window, until):
    def after(act, what):
        fields = window.fields
        act()
        until(lambda: window.fields >= fields + 2, what, 120)

    until(lambda: window.fields >= 2 and window.drawn_curves, "the first picture", 120)
    for region in ("whole", "top"):
        after(lambda region=region: window.set("region", region, tell=True), region)
    after(lambda: window.set("scene", window.settings.scene + "put(low, 0, 4)\n", tell=True), "a pillar more")
    assert len(window.state.charged.charge) == 6 and window.settings.example == "own"
    after(lambda: (window.pointed("begin", 5.0, 0.0), window.pointed("end", 5.0, 0.0)), "the pillar that was clicked")
    assert window.settings.region == "tip" and window.state.looked == 3
    for step in SIM.GROUPS:
        window.step(step)
    window.set("scene", "put(pilar())\n", tell=True)
    until(lambda: "pilar" in window.status_line, "what is wrong with the script")
    path = os.path.join(os.path.dirname(sys.argv[1]), "mine.py")
    with open(path, "w") as f:
        f.write("put(pillar(height=4))\n")
    after(lambda: window.filed(path), "a script from a file")
    with open(path, "w") as f:
        f.write("put(pillar(height=4))\nput(pillar(height=2), 3)\n")
    until(lambda: window.state and len(window.state.charged.charge) == 2, "the file as it was saved again", 60)


if __name__ == "__main__":
    use(Tips(), Settings(), user, sys.argv[1])
