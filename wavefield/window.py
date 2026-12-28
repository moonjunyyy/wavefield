"""The window of both programs: the field, the sweep under it, the settings beside it."""
import gi
gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk  # noqa: E402

from m00nny_utils.gl.field_view import FieldView  # noqa: E402
from m00nny_utils.gtk.controls import ControlPanel  # noqa: E402
from m00nny_utils.gtk.gl_view import GLView  # noqa: E402
from m00nny_utils.gtk.plot_area import PlotArea  # noqa: E402
from m00nny_utils.gtk.worker import LatestWorker  # noqa: E402
from m00nny_utils.util.plot import Plot  # noqa: E402

from . import model  # noqa: E402

ONLY_SHOWN = {"magnitude", "moving"}           # change how it is shown, not what is solved
NOT_SWEPT = {"frequency", "window", "cut", "offset", "level"} | ONLY_SHOWN
TURN_SECONDS = 2.0
PIXELS = (120, 360)                            # a rough picture at once, then the fine one


class Window(Gtk.ApplicationWindow):
    def __init__(self, application, settings, title):
        super().__init__(application=application, title=title, default_width=1180, default_height=860)
        self.settings = settings
        self.field_worker, self.sweep_worker = LatestWorker(), LatestWorker()
        self.view = FieldView(magnitude=settings.magnitude)
        self.trouble = ""  # what keeps the picture from showing, said for as long as it does
        self.area = GLView(self.view, on_error=self.no_picture)
        self.plot = PlotArea(Plot(x_label=settings.AXIS, y_label="Wall signal"), on_pick=self.pick, height=220)
        self.panel = ControlPanel(settings, self.changed)
        self.status = Gtk.Label(xalign=0, wrap=True, margin_start=12, margin_end=12, margin_top=6, margin_bottom=8)
        _left = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        for _widget in (self.area, self.plot, self.status):
            _left.append(_widget)
        for _side in ("start", "end", "top", "bottom"):
            getattr(self.panel, f"set_margin_{_side}")(14)
        _scroll = Gtk.ScrolledWindow(child=self.panel, hscrollbar_policy=Gtk.PolicyType.NEVER, width_request=330)
        _row = Gtk.Box()
        for _widget in (_left, Gtk.Separator(orientation=Gtk.Orientation.VERTICAL), _scroll):
            _row.append(_widget)
        self.set_child(_row)
        self.changed(settings, None)

    def say(self, message):
        self.status.set_text(" ".join(_s for _s in (str(message), self.trouble) if _s))

    def no_picture(self, message):
        self.trouble = f"The field cannot be drawn: {message}"
        self.say("")

    def pick(self, frequency):
        self.panel.set("frequency", frequency)
        self.changed(self.panel.settings, "frequency")

    def changed(self, settings, name):
        self.settings = settings
        self.panel.show_only(settings.relevant())
        self.view.magnitude = settings.magnitude
        self.area.set_period(TURN_SECONDS if settings.moving and not settings.magnitude else None)
        self.area.queue_render()
        if name not in ONLY_SHOWN:
            self.plot.set(marker=settings.frequency)
            self.field_worker.submit(lambda _cancelled: self.solve(settings, _cancelled), None, self.say)
        if name not in NOT_SWEPT:
            self.sweep_worker.submit(lambda _cancelled: model.sweep(
                settings, cancelled=_cancelled,
                progress=lambda *_table: GLib.idle_add(self.show_sweep, _cancelled, _table)), None, self.say)

    def solve(self, settings, cancelled):
        _wave = model.solve_for_picture(settings)
        _line = model.report(settings, _wave)
        for _pixels in PIXELS:
            if cancelled():
                break
            _values = model.picture(settings, _wave, _pixels)
            GLib.idle_add(self.show, cancelled, _values, _line)

    def show(self, cancelled, values, line):
        if not cancelled():
            self.view.set(values)
            self.area.queue_render()
            self.say(line)
        return False

    def show_sweep(self, cancelled, table):
        if not cancelled():
            _f, _curves = table
            self.plot.set(curves=[(_f, _y, _name) for _name, _y in _curves.items()])
        return False


def run(settings, title):
    _application = Gtk.Application(application_id="kr.m00nny.wavefield")
    _application.connect("activate", lambda _app: Window(_app, settings, title).present())
    return _application.run(None)
