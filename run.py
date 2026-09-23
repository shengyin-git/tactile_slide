"""Run the circular tactile slide with one PyBullet window and no console chatter."""

import argparse
import ctypes
import os
import sys
import time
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


def positive_steps(value):
    steps = int(value)
    if steps < 1:
        raise argparse.ArgumentTypeError("steps must be positive")
    return steps


def main():
    parser = argparse.ArgumentParser(
        description="Slide a DIGIT sensor in a circle on a sphere."
    )
    parser.add_argument(
        "--headless", action="store_true", help="run without the PyBullet window"
    )
    parser.add_argument(
        "--steps",
        type=positive_steps,
        help="stop after this many sliding steps and close",
    )
    args = parser.parse_args()
    if args.headless:
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    sys.dont_write_bytecode = True
    with quiet_simulation():
        import pybullet as p
        from simulation import SphereSlideEnv

        env = SphereSlideEnv(gui=not args.headless)
        try:
            for phase in (env.press(), env.slide(args.steps)):
                while p.isConnected(env.cid):
                    start = time.monotonic()
                    try:
                        next(phase)
                    except StopIteration:
                        break
                    if not args.headless:
                        time.sleep(max(0.0, 0.02 - (time.monotonic() - start)))
            if not args.headless and args.steps is None:
                while p.isConnected(env.cid):
                    time.sleep(0.05)
        except p.error:
            if p.isConnected(env.cid):
                raise
        finally:
            env.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
