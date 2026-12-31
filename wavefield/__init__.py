import os

os.environ.setdefault("LIBM00NNY_SKIP_NATIVE", "1")   # nothing here uses the CUDA part of m00nny_utils
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # a sweep runs a frequency on each processor instead
os.environ.setdefault("MKL_NUM_THREADS", "1")

import m00nny_utils  # noqa: E402  after the settings above

__version__ = "0.12.0"
NEEDS = (1, 9)                                  # of m00nny_utils: as pyproject.toml asks for it

_has = getattr(m00nny_utils, "__version__", "1.0.0")
if tuple(map(int, _has.split(".")[:2])) < NEEDS:
    raise ImportError(f"wavefield needs m00nny_utils {'.'.join(map(str, NEEDS))} or newer, and {m00nny_utils.__file__} is {_has}: "
                      "bring in its tag (git push --tags), then uv lock --upgrade-package m00nny-utils && uv sync")
