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
    pytest.importorskip("gi")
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
    """In a process of its own: open the window, wait for the picture and the sweep, change a control, pick a frequency."""
    import wavefield.__main__ as main
    from wavefield.window import Gtk, Window
    from gi.repository import GLib

    settings, title = main.PROGRAMS[program]
    application = Gtk.Application(application_id="kr.m00nny.wavefield.test")
    state = {"step": 0, "failed": None}

    def drawn(window):
        return window.view.values is not None and window.plot.plot.curves and not window.trouble

    def tick(window):
        try:
            step = state["step"]
            if step == 0 and drawn(window):
                state["first"] = window.view.values
                window.panel.set("wall", "free")
                window.changed(window.panel.settings, "wall")
                state["step"] = 1
            elif step == 1 and window.view.values is not state["first"] and window.view.values.shape[0] > 200:
                window.pick(0.333)
                assert abs(window.settings.frequency - 0.333) < 1e-3
                state["second"], state["step"] = window.view.values, 2
            elif step == 2 and window.view.values is not state["second"] and window.view.values.shape[0] > 200:
                state["step"] = 3
            elif step == 3:
                shoot(window, path)
                application.quit()
                return False
        except Exception as error:  # a callback's exception would only be printed
            state["failed"] = error
            application.quit()
            return False
        return True

    def start(app):
        window = Window(app, settings(), title)
        window.present()
        GLib.timeout_add(200, tick, window)

    def late():
        state["failed"] = TimeoutError(f"stuck at step {state['step']}")
        application.quit()

    GLib.timeout_add_seconds(240, late)
    application.connect("activate", start)
    application.run(None)
    if state["failed"]:
        raise state["failed"]


def shoot(window, path):
    from wavefield.window import Gtk
    paintable = Gtk.WidgetPaintable.new(window)
    snapshot = Gtk.Snapshot()
    paintable.snapshot(snapshot, window.get_width(), window.get_height())
    window.get_native().get_renderer().render_texture(snapshot.to_node(), None).save_to_png(path)


if __name__ == "__main__":
    use(*sys.argv[1:])
