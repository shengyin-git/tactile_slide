"""Keep native graphics-library output quiet; restore stderr for real errors."""

import ctypes
import os
import sys
from contextlib import contextmanager


@contextmanager
def quiet_simulation():
    """Silence native PyBullet startup/shutdown output as well as library warnings.

    Restore the terminal before an exception propagates, so failures stay visible.
    """
    sys.stdout.flush()
    sys.stderr.flush()
    saved = [os.dup(1), os.dup(2)]
    libc = ctypes.CDLL(None)
    try:
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            try:
                yield
            finally:
                sys.stdout.flush()
                sys.stderr.flush()
                libc.fflush(None)
    finally:
        for target, original in zip((1, 2), saved):
            os.dup2(original, target)
            os.close(original)
