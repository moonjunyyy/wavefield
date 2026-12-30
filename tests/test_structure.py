"""Potential and field of decks, against what is known exactly; and the window of them."""
import os
import subprocess
import sys

import numpy as np
import pytest
from m00nny_utils.simulator.deck import DeckError
from m00nny_utils.simulator.trial import NoDisplay, display, on, use

from wavefield.boxes import VACUUM
from wavefield.interface import Interfaces, Pillar
from wavefield.build import pillar
from wavefield.structure import EXAMPLES, Settings, Structure, StructureProgram


def solved(text):
    return Structure(text).box().solve()


def at(box, *place):
    return float(box.at(box.volts, *place))


def test_a_stack_of_plates():
    _b = solved('size(x=4, y=3)\nregion("oxide", oxide, y=(0, 1))\ncontact("bottom", 0)\ncontact("top", 10)\nside(left="mirror", right="mirror")')
    _d = 10 / (1 / 3.9 + 2)                     # e E is the same all the way
    assert abs(at(_b, 2.0, 1.5) - (_d / 3.9 + 0.5 * _d)) < 1e-5
    assert abs(_b.charge()["top"] / (_d * 4 * VACUUM) - 1) < 1e-5 and abs(sum(_b.charge().values())) < 1e-9 * _b.charge()["top"]


def test_a_round_wire_in_a_round_tube():
    _points = "[(4.5*cos(2*pi*i/240), 4.5*sin(2*pi*i/240)) for i in range(240)]"
    _b = solved(f'size(x=(-5, 5), y=(-5, 5))\nregion("tube", metal)\npolygon("hole", air, {_points})\ncircle("wire", metal, diameter=2)\ncontact("tube", 0)\ncontact("wire", 1)')
    assert abs(_b.charge()["wire"] * np.log(4.5) / (2 * np.pi * VACUUM) - 1) < 3e-3
    assert abs(at(_b, 1.2, 1.6) - (1 - np.log(2) / np.log(4.5))) < 2e-3


def exact(heights, places, rim=0.05):
    _kinds = sorted(set(heights))
    _shapes = [pillar(height=_h, hollow=0, rim=rim).shape for _h in _kinds]
    return Interfaces(places, [_kinds.index(_h) for _h in heights], [Pillar(_s.pieces, 1.0, [(_s.pieces[0].length + _s.pieces[1].length / 2, rim)]) for _s in _shapes]).solve()


def test_a_round_post_against_the_solution_without_a_grid():
    _b = solved('size(x=30, y=60)\nmesh(cylindrical=True)\nregion("post", gold, x=(0, 0.5), y=(0, 10), round=0.05)\nrefine(0.005, x=(0.45, 0.55), y=(9.95, 10.05))\ncontact("bottom", 0)\ncontact("post", 0)\ncontact("top", 60)')
    _e = exact([10], [0])
    for _x, _y in ((0, 10.3), (0.6, 10.1), (1, 9)):
        assert abs(at(_b, _x, _y) / _e.field(np.array([[_x, 0.0, _y]])).real[0, 0] - 1) < 5e-3
    assert abs(_b.strength()[1].max() / _e.strongest()[0] - 1) < 0.02


def test_a_row_of_posts_in_three_dimensions():
    _heights = (5, 10, 5)
    _posts = "\n".join(f'cylinder("p{_i}", gold, at=({5 * _i - 5}, 0), diameter=1, y=(0, {_h}))\ncontact("p{_i}", 0)' for _i, _h in enumerate(_heights))
    _b = solved(f'size(x=(-8, 8), y=60, z=(-3, 3))\nmesh(0.8)\n{_posts}\ncontact("bottom", 0)\ncontact("top", 60)')
    _e = exact(_heights, [-5, 0, 5])
    for _x, _y in ((0, 10.5), (2.5, 7), (-5, 5.5), (0, 13)):
        assert abs(at(_b, _x, _y, 0.0) / _e.field(np.array([[_x, 0.0, _y]])).real[0, 0] - 1) < 0.03
    assert all(_q < 0 for _n, _q in _b.charge().items() if _n.startswith("p"))


def test_a_conductor_on_no_contact_floats():
    _b = solved('size(x=4, y=4)\nregion("bar", gold, x=(1, 3), y=(1.5, 2.5))\ncontact("bottom", 0)\ncontact("top", 8)\nside(left="mirror", right="mirror")')
    assert abs(at(_b, 2.0, 2.0) - 4) < 1e-6 and abs(_b.charge()["bar"]) < 1e-9 * _b.charge()["top"]


def test_a_side_that_repeats_is_the_row_that_goes_on():
    _post = 'region("a{0}", gold, x=({0}+1, {0}+2), y=(0, 3))\ncontact("a{0}", 0)\n'
    _ends = 'contact("bottom", 0)\ncontact("top", 6)\nside(left="repeat", right="repeat")'
    _one, _two = solved("size(x=3, y=6)\nmesh(0.1)\n" + _post.format(0) + _ends), solved("size(x=6, y=6)\nmesh(0.1)\n" + _post.format(0) + _post.format(3) + _ends)
    assert abs(at(_one, 0.5, 3.0) / at(_two, 3.5, 3.0) - 1) < 3e-3


@pytest.mark.parametrize("text,said", [('region("a", gold)', "size"), ('size(x=1, y=1)\nregion("a", mud)', "mud"), ('size(x=1, y=1)\ncontact("a", 1)', "a"), ('size(x=1, y=1)\nregion("left", gold)', "left"),
                                       ('size(x=1, y=1)\ncylinder("a", gold)', "z"), ('size(x=1, y=1)\nside(left="repeat")', "right"), ('size(x=1, y=1)\n\nregion("a", gold, x=(1, 0))', "3")])
def test_what_is_wrong_is_told(text, said):
    with pytest.raises(DeckError, match=said):
        Structure(text)


def test_no_voltage_is_told():
    with pytest.raises(ValueError):
        solved('size(x=1, y=1)\nregion("a", oxide)')


@pytest.mark.parametrize("example", [_k for _k in EXAMPLES if _k != "own"])
def test_every_example_is_shown(example):
    _p = StructureProgram()
    for _show in _p.VIEWS:
        _settings, _deck = _p.scene_of(Settings(example=example, show=_show))
        _state = _p.finish(_settings, _deck) if _show == "strength" else _state
        assert np.isfinite(_p.picture(_state, _settings, 60)).any()
        _p.view(_state, _settings)
        for _graph in ("across", "up", "interface"):
            _settings.graph = _graph
            assert all(np.isfinite(_y).all() and len(_x) == len(_y) for _x, _y, _ in _p.curves(_state, _settings))
        assert _p.outlines(_state, _settings).shape[1] == 5 and _p.labels(_state, _settings) and _p.report(_state, _settings)


def test_a_file_without_a_window(tmp_path):
    (tmp_path / "a.py").write_text('size(x=2, y=2)\ncontact("bottom", 0)\ncontact("top", 4)\n')
    _run = subprocess.run([sys.executable, "-m", "wavefield", str(tmp_path / "a.py"), "--picture", str(tmp_path / "a.png"), "--pixels", "64"], capture_output=True, text=True)
    assert _run.returncode == 0 and (tmp_path / "a.png").read_bytes()[:4] == b"\x89PNG", _run.stderr
    assert "2 V/µm" in _run.stdout


def test_the_window_runs_a_deck(tmp_path):
    shots = os.environ.get("WAVEFIELD_SHOTS") or tmp_path
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), os.path.join(shots, "deck.png")], env=on(number), capture_output=True, text=True, timeout=300)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def user(window, until):
    def pull(tool, a, b):
        window.set("tool", tool, tell=True)
        until(lambda: window.settings.tool == tool, "the tool")
        window.pointed("begin", *a), window.pointed("move", *b), window.pointed("end", *b)

    until(lambda: window.state and "V/µm" in window.status_line, "the field")
    pull("box", (3.0, 3.0), (4.0, 3.5))
    assert window.settings.scene.rstrip().splitlines()[-1] == 'region("drawn1", gold, x=(3, 4), y=(3, 3.5))'
    until(lambda: any(r.name == "drawn1" for r in window.state.deck.regions), "the box in the structure")
    pull("erase", (3.5, 3.2), (3.5, 3.2))
    assert "drawn1" not in window.settings.scene
    script = window.settings.scene
    pull("zoom", (1.0, 1.0), (3.0, 4.0))
    until(lambda: window.settings.seen == "1, 3, 1, 4", "the part that is seen")
    assert window.settings.scene == script
    window.pressed("whole")
    until(lambda: not window.settings.seen, "all of it")
    window.write("sze(1)\n")
    until(lambda: "sze" in window.status_line, "what is wrong with the script")


if __name__ == "__main__":
    use(StructureProgram(), Settings(scene='size(x=6, y=5)\nregion("post", gold, x=(2, 2.5), y=(0, 2))\ncontact("bottom", 0)\ncontact("post", 0)\ncontact("top", 5)\n'), user, sys.argv[1])


def test_a_sweep_measures_what_each_value_makes():
    from m00nny_utils.simulator.sweep import collect
    sim = StructureProgram()
    text = 'size(x=2, y=1)\nd = sweep("gap", [0.5, 1.0], unit="µm")\nregion("a", gold, y=(0, 0.1))\nregion("b", gold, y=(0.1 + d*0.8, 1))\ncontact("a", 0)\ncontact("b", 1)\nside(left="mirror", right="mirror")\nmeasure("half way", lambda s: s.field(1, 0.1 + 0.4*d), unit="V/µm")\nmeasure("q", lambda s: s.charge("b"), unit="C/µm")\n'
    settings, scene = sim.scene_of(Settings(scene=text.replace("0.1 + d*0.8, 1)", "0.1 + d*0.8, 0.95)")))
    *_, last = collect(sim, settings, scene)
    (_, e, name), (_, q, _) = last.curves
    assert e[0] == 1 and abs(e[1] - 0.5) < 0.02 and "2.5" in name          # V / d, against the largest
    assert abs(q[1] / q[0] - 0.5) < 0.05                                    # and so the charge of two plates
