"""Opens the window on a display of its own that no one sees (Xvfb), uses it, and looks at what it drew.

WAVEFIELD_SHOTS=folder keeps the pictures of the windows."""
import os
import subprocess
import sys

import pytest
from m00nny_utils.simulator.trial import NoDisplay, display, on, use


@pytest.mark.parametrize("example", ["circle", "octagon", "steps"])
def test_the_window_draws_and_follows_its_controls(example, tmp_path):
    shots = os.environ.get("WAVEFIELD_SHOTS") or tmp_path
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), example, os.path.join(shots, f"{example}.png")], env=on(number), capture_output=True, text=True, timeout=300)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def user(window, until):
    without_gil = not getattr(sys, "_is_gil_enabled", lambda: True)()

    def after(act, what, curves=True):
        """The fine picture (the second of two), and the curves where they change too."""
        fields, drawn = window.fields, window.drawn_curves
        act()
        until(lambda: window.fields >= fields + 2 and (not curves or window.drawn_curves > drawn), what, 120)

    until(lambda: window.fields >= 2 and window.drawn_curves, "the first picture and sweep", 120)
    after(lambda: window.set("wall", "free", tell=True), "the other wall")
    after(lambda: window.picked(0.333), "the picked frequency", curves=False)
    assert window.settings.frequency == 0.333 and "frequency 0.333" in window.settings.scene
    after(lambda: window.set("show", "strength", tell=True), "another look", curves=False)
    window.set("show", "wave", tell=True)
    side = window.settings.standing
    a, b = ((3.5, 1.0), (3.8, 4.0)) if side else ((4.0, 0.0), (4.4, 0.0))
    after(lambda: (window.pointed("begin", *a), window.pointed("move", *b), window.pointed("end", *b)), "a wall that was drawn")
    walls = len(window.state.wave.places)
    assert window.settings.scene.rstrip().splitlines()[-1].startswith("wall circle at") and window.settings.example == "own"
    window.set("tool", "erase", tell=True)
    until(lambda: window.settings.tool == "erase", "the tool")
    if window.settings.pattern != "none":
        after(lambda: (window.pointed("begin", *a), window.pointed("end", *a)), "what is left after the eraser")
        assert len(window.state.wave.places) == walls - 1
    window.write("wal\n")
    until(lambda: "wal" in window.status_line, "what is wrong with the scene")
    after(lambda: window.set("example", sys.argv[1], tell=True), "the example from its beginning")
    until(lambda: "wal" not in window.status_line, "a status that goes on")
    assert not (without_gil and sys._is_gil_enabled()), "something turned the GIL on"


if __name__ == "__main__":
    from wavefield.program import ProgramSettings, Wavefield

    use(Wavefield(), ProgramSettings(example=sys.argv[1]), user, sys.argv[2])
