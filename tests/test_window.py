"""Opens each program's window on a display of its own that no one sees (Xvfb), uses it, and looks at what it drew.

WAVEFIELD_SHOTS=folder keeps the pictures of the windows."""
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.abspath(__file__)


@pytest.fixture(scope="module")
def display():
    if not shutil.which("Xvfb"):
        pytest.skip("no Xvfb here")
    from m00nny_utils.gui.native import native
    if not native.HAS_WINDOWS:
        pytest.skip("m00nny_utils.gui was built without GTK")
    read, write = os.pipe()
    keys = os.environ.get("XKB_CONFIG_ROOT")
    server = subprocess.Popen(["Xvfb", "-displayfd", str(write), "-screen", "0", "1280x940x24", "-nolisten", "tcp",
                               *(["-xkbdir", keys] if keys else [])], pass_fds=[write], stderr=subprocess.DEVNULL)
    os.close(write)
    number = os.read(read, 16).decode().strip()     # empty if it ended without a display
    os.close(read)
    if not number:
        pytest.skip("Xvfb did not start")
    yield f":{number}"
    server.terminate()
    server.wait()


@pytest.mark.parametrize("program", ["shape", "arrangement", "pillars"])
def test_the_window_draws_and_follows_its_controls(display, program, tmp_path):
    shots = os.environ.get("WAVEFIELD_SHOTS") or tmp_path
    environment = {**os.environ, "DISPLAY": display, "GDK_BACKEND": "x11", "LIBGL_ALWAYS_SOFTWARE": "1"}
    done = subprocess.run([sys.executable, HERE, program, os.path.join(shots, f"{program}.png")],
                          env=environment, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr


def use(program, path):
    """In a process of its own: a thread waits for the picture and the sweep, changes a control, points at a frequency."""
    import threading
    import time

    import wavefield.__main__ as main
    from wavefield.window import Program

    without_gil = not getattr(sys, "_is_gil_enabled", lambda: True)()

    class Watched(Program):
        fields = sweeps = 0

        def field(self, values):
            super().field(values)
            if values.shape[0] > 200:
                self.fields += 1

        def curves(self, curves):
            super().curves(curves)
            self.sweeps += 1

    settings, title = main.PROGRAMS[program]
    window, failed = Watched(settings(), title), []

    def until(condition, what, seconds=120):
        end = time.monotonic() + seconds
        while not condition():
            if window.trouble:
                raise RuntimeError(window.trouble)
            if time.monotonic() > end:
                raise TimeoutError(what)
            time.sleep(0.05)

    def drive():
        try:
            until(lambda: window.fields and window.sweeps, "the first picture and sweep")
            fields, sweeps = window.fields, window.sweeps
            window.set("wall", "free", tell=True)
            until(lambda: window.settings.wall == "free", "the control was not heard")
            until(lambda: window.fields > fields and window.sweeps > sweeps, "the picture and sweep of the other wall")
            fields = window.fields
            window.picked(0.333)
            until(lambda: window.fields > fields, "the picture of the picked frequency")
            assert window.settings.frequency == 0.333 and window.status_line
            time.sleep(0.5)
            window.save(path)
            until(lambda: os.path.exists(path) and os.path.getsize(path) > 20000, "the picture of the window")
            assert not (without_gil and sys._is_gil_enabled()), "something turned the GIL on"
        except BaseException as error:
            failed.append(error)
        window.quit()

    if os.path.exists(path):
        os.remove(path)
    driver = threading.Thread(target=drive)
    driver.start()
    window.run()
    driver.join()
    if failed:
        raise failed[0]


if __name__ == "__main__":
    use(*sys.argv[1:])
