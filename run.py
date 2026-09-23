"""Start the demo: make contact, slide around the sphere, and keep the view open."""

import argparse
import os
import sys

from _quiet import quiet_simulation

TIME_STEP = 0.02  # Seconds per control step.
SLIDE_SPEED = 0.008  # Commanded tangential speed in metres per second.


def main():
    parser = argparse.ArgumentParser(description="Tactile sliding around a sphere.")
    parser.add_argument("--headless", action="store_true", help="run without a window")
    parser.add_argument(
        "--steps", type=int, help="stop after N sliding steps and close"
    )
    parser.add_argument(
        "--depth-compensation",
        action="store_true",
        help="enable optional depth compensation (default: off)",
    )
    args = parser.parse_args()
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    if args.headless:
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    sys.dont_write_bytecode = True

    with quiet_simulation():
        import pybullet as p
        from simulation import SphereSlideEnv

        env = SphereSlideEnv(
            gui=not args.headless,
            dt=TIME_STEP,
            depth_compensation=args.depth_compensation,
        )
        try:
            env.press()
            env.slide(speed=SLIDE_SPEED, max_steps=args.steps)
            if not args.headless and args.steps is None:
                env.wait_until_closed()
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
