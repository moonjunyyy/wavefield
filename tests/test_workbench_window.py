"""The window of a device, on a display that no one sees. WAVEFIELD_SHOTS=folder keeps the pictures."""
import os
import subprocess
import sys

import pytest
from m00nny_utils.simulator.trial import NoDisplay, display, on, use


@pytest.mark.parametrize("name", ["octagon", "steps"])
def test_the_window_follows_its_knobs(name, tmp_path):
    shots = os.environ.get("WAVEFIELD_SHOTS") or tmp_path
    try:
        with display() as number:
            done = subprocess.run([sys.executable, os.path.abspath(__file__), name, os.path.join(shots, f"device_{name}.png")], env=on(number), capture_output=True, text=True, timeout=300)
    except NoDisplay as error:
        pytest.skip(str(error))
    assert done.returncode == 0, done.stdout + done.stderr


def user(window, until):
    def after(act, what, met=lambda: True):
        fields = window.fields
        act()
        until(lambda: window.fields > fields and met(), what, 120)

    settled = lambda: window.state is not None and window.state.found.off < 1e-4 and window.state.found.solid.step < 0.9      # noqa: E731
    until(settled, "the first electrons", 120)
    knob = "radius"
    was = window.state.found.levels[0]
    after(lambda: window.set(knob, 2.2, tell=True), "another radius", lambda: settled() and window.state.found.levels[0] > was + 0.01)
    for show in ("energy", "wave", "potential", "chance"):
        after(lambda show=show: window.set("show", show, tell=True), show)
    after(lambda: window.picked(0.1), "a picked energy")
    assert window.settings.energy == 0.1 and window.settings.show == "energy"
    side = window.settings.seen == "side"
    parts = len(window.state.device.parts)
    a, b = ((0.0, 0.5), (1.0, 16.0)) if side else ((0.0, 0.0), (1.5, 0.0))
    after(lambda: (window.pointed("begin", *a), window.pointed("end", *b)), "a pillar that was drawn", lambda: len(window.state.device.parts) == parts + 1)
    assert window.settings.scene.rstrip().splitlines()[-1].startswith("put circle at")
    after(lambda: window.set("example", "1", tell=True), "the device from its beginning", lambda: settled() and len(window.state.device.parts) == parts)
    after(lambda: window.set("show", "chance", tell=True), "how likely")


if __name__ == "__main__":
    from wavefield.workbench import found_in, workbench

    bench = workbench(found_in(sys.argv[1]))
    use(bench, bench.Settings(), user, sys.argv[2])
