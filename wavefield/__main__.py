"""python -m wavefield shape | arrangement | pillars [settings]: a window, or with --picture / --sweep files and no window."""
import argparse
import csv
import sys

from m00nny_utils.util.params import add_arguments, from_namespace

from .model import ArrangementSettings, PillarSettings, ShapeSettings, picture, report, solve_for_picture, sweep

PROGRAMS = {"shape": (ShapeSettings, "The wave around a shape"),
            "arrangement": (ArrangementSettings, "The wave among many shapes"),
            "pillars": (PillarSettings, "The wave among pillars of finite height")}


def main(argv=None):
    _parser = argparse.ArgumentParser(prog="wavefield", description="Solves (laplacian + k^2) psi = 0 around walls.")
    _programs = _parser.add_subparsers(dest="program", required=True)
    for _name, (_settings, _title) in PROGRAMS.items():
        _one = _programs.add_parser(_name, help=_title, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        _one.add_argument("--picture", metavar="PNG", help="write the field to this file, without a window")
        _one.add_argument("--sweep", metavar="CSV", help="write the sweep to this file, without a window")
        _one.add_argument("--pixels", type=int, default=800, help="width and height of the picture")
        add_arguments(_one, _settings)
    _arguments = _parser.parse_args(argv)
    _class, _title = PROGRAMS[_arguments.program]
    try:
        _settings = from_namespace(_class, _arguments)
        if not (_arguments.picture or _arguments.sweep):
            from .window import run
            return run(_settings, _title)
        if _arguments.picture:
            from m00nny_utils.gui.picture import render_field
            from m00nny_utils.util.png import save_png
            _wave = solve_for_picture(_settings)
            save_png(_arguments.picture, render_field(picture(_settings, _wave, _arguments.pixels),
                                                      _arguments.pixels, _arguments.pixels, _settings.magnitude))
            print(report(_settings, _wave))
        if _arguments.sweep:
            _f, _curves = sweep(_settings)
            with open(_arguments.sweep, "w", newline="") as f:
                _out = csv.writer(f)
                _out.writerow([_settings.AXIS, *_curves])
                _out.writerows(zip(_f, *_curves.values()))
            for _name, _y in _curves.items():
                print(f"{_name}: highest {_y.max():.4g} at {_f[_y.argmax()]:.5g}")
    except (ValueError, OSError, RuntimeError, ImportError) as _error:
        print(f"wavefield: {_error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
