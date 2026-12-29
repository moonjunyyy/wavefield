"""The compiled part (csrc/): `from wavefield.native import native`."""
import os

import m00nny_utils
from m00nny_utils.util.native_build import load_extension

_utils = os.path.dirname(os.path.abspath(m00nny_utils.__file__))
os.environ["M00NNY_UTILS"] = _utils             # read by CMakeLists.txt
native = load_extension(os.path.dirname(os.path.abspath(__file__)), "_electrons",
                        ("CMakeLists.txt", "csrc", os.path.join(_utils, "device")))
