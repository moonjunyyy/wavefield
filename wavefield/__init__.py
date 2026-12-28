import os

os.environ.setdefault("LIBM00NNY_SKIP_NATIVE", "1")   # nothing here uses the CUDA part of m00nny_utils
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")    # a sweep runs a frequency on each processor instead
os.environ.setdefault("MKL_NUM_THREADS", "1")
