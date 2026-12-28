"""The window of the programs: the field, the sweep under it, the settings beside it."""
from m00nny_utils.gui.window import Window

from . import model

ONLY_SHOWN = {"magnitude", "moving"}           # change how it is shown, not what is solved
NOT_SWEPT = {"frequency", "window", "cut", "offset", "level"} | ONLY_SHOWN
TURN_SECONDS = 2.0
PIXELS = (120, 360)                            # a rough picture at once, then the fine one


class Program(Window):
    def __init__(self, settings, title):
        super().__init__(settings, title, x_label=settings.AXIS, y_label="Wall signal")
        self.changed(list(settings.__dataclass_fields__))

    def picked(self, frequency):
        self.set("frequency", frequency)
        self.changed(["frequency"])

    def changed(self, names):
        _names, _settings = set(names), self.settings
        self.show_only(_settings.relevant())
        self.magnitude(_settings.magnitude)
        self.turning(TURN_SECONDS if _settings.moving and not _settings.magnitude else 0)
        if _names - ONLY_SHOWN:
            self.marker(_settings.frequency)
            self.submit("field", lambda: self.solve(_settings))
        if _names - NOT_SWEPT:
            self.submit("sweep", lambda: self.sweep(_settings))

    def solve(self, settings):
        _wave = model.solve_for_picture(settings)
        _line = model.report(settings, _wave)
        for _pixels in PIXELS:
            if self.cancelled():
                break
            self.field(model.picture(settings, _wave, _pixels))
            self.status(_line)

    def sweep(self, settings):
        model.sweep(settings, cancelled=self.cancelled, progress=lambda _f, _curves: self.curves(
            [(_f, _y, _name) for _name, _y in _curves.items()]))


def run(settings, title):
    Program(settings, title).run()
    return 0
