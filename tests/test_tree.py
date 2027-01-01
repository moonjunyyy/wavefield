"""The tree and its forms: what is written in a field is written in the script."""
import os
import subprocess
import sys

import pytest
from m00nny_utils.simulator.trial import NoDisplay, display, emptied, on, use

from wavefield.structure import EXAMPLES, Settings, StructureProgram


def test_the_forms_write_the_script():
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__)], env=on(number) | {"M00NNY_LANG": "en"}, capture_output=True, text=True, timeout=300)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.parametrize("name", [_k for _k in EXAMPLES if _k != "own"])
def test_every_example_has_a_tree(name):
    """What the branches and the fields say of it, and what follows from it."""
    _sim = StructureProgram()
    _settings, _scene = _sim.scene_of(Settings(scene=EXAMPLES[name].text))
    for _b in _sim.tree(_scene):
        assert _b.note is None or isinstance(_b.note(_scene), str)
        assert _b.told is None or all(len(_one) == 3 for _one in _b.told(_scene))
        for _w in _b.words:
            _names = [_f.name for _f in _sim.fields(_w, _scene)]
            assert _names and set(_names) <= set(_sim.positions(_w, None)) | {"what", "unit"}
    _sim.remarks(_settings, _scene)


def user(w, until):
    def there():
        """The script, when the window has it too."""
        until(lambda: w.text("scene") == w.settings.scene, "the script in the window")
        return w.settings.scene

    def field(node, text):
        w.event("node", node, 0)
        w.event("field", text, 0)
        return there()

    until(lambda: w.scene is not None and w.fields, "the first script")
    assert {"unit", "size", "ambient", "shapes", "region:0", "region:1", "contact:0", "side", "wave", "light", "mesh", "result"} <= {n.name for n in w.model.nodes}
    assert 'region("post", silver,' in field("region:0", "material\nsilver") and "x=(0, 0.8)" in field("region:0", "x\n0\n0.8")
    assert 'contact("top", 45)' in field("contact:2", "volts\n45") and "mesh(0.8, cylindrical=True)" in field("mesh", "step\n0.8")
    assert "cylindrical" not in field("mesh", "cylindrical\n0").split("mesh")[1].split("\n")[0] or not w.scene.cylindrical
    assert 'side(left="mirror")' in field("side", "left\nmirror") and "ambient(water)" in field("ambient", "material\nwater")
    before = w.settings.scene
    assert field("region:0", "x\n5\n((") == before          # what the script would not take is not written
    w.event("add", "circle", 0)
    assert 'circle("circle1", gold' in there() and w.model.chosen == "circle:0" and w.hand.held[0] == "circle1"
    w.event("add", "contact", 0)
    assert 'contact("circle1", 1)' in there()
    w.event("remove", "circle:0", 0)                        # and its voltage with it
    assert "circle1" not in there() and 'contact("top", 45)' in there()
    assert "light(" not in field("light", "wavelength\n10")       # not with a mirror at a side
    assert "mirror" not in field("side", "left\n")
    assert "light(10)" in field("light", "wavelength\n10") and 'polarization="s"' in field("light", "polarization\ns")
    assert "light(" not in field("light", "!remove")
    w.event("node", "result", 0)
    w.event("field", "=show\npotential", 0)
    until(lambda: w.settings.show == "potential", "another picture")
    emptied(w)


if __name__ == "__main__":
    use(StructureProgram(), Settings(), user)
