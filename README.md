# tactile_slide

A DIGIT tactile sensor presses onto a sphere and follows one circular lap.
PyBullet opens by default; a cyan line traces the sensor's actual body-frame
origin. Tactile feedback stays active. Depth compensation is **off by default**.

## Run

From this folder, using your existing `actexplore` conda environment:

```bash
./run.sh
```

The launcher selects `actexplore` automatically. To use an already activated
environment instead:

```bash
conda activate actexplore
python run.py
```

The simulation starts immediately and leaves the window open after one lap.
Close the window or press Ctrl+C to exit. The default view needs a desktop display.
Normal runs produce no console output, extra plots, recordings, or saved data.

Optional commands (flags also work with `python run.py`):

```bash
./run.sh --steps 100                 # Short run, then close automatically.
./run.sh --headless --steps 100      # No window; tactile rendering uses EGL.
./run.sh --depth-compensation       # Explicitly enable depth compensation.
```

`--steps` counts sliding steps after pressing into contact.

## Read the code

Start with `run.py`: it creates the simulation, calls `press()`, then `slide()`.
The time step and commanded sliding speed are at the top of that file.
Each step reads tactile contact, computes a small change in sensor pose, and
moves the sensor. The circle follower chooses the tangential direction; tactile
feedback adjusts the normal position and orientation to maintain contact.

- `simulation.py`: sphere and sensor setup, tactile observations, movement, cyan trace.
- `controller.py`: force, contact-centering, and heading feedback with fixed demo gains.
- `path_following.py`: the 30-point circular path and tangential movement commands.
- `depth_compensation.py`: optional compensation; skipped entirely when disabled.

`tacto/` and `assets/` contain the bundled renderer and models. `_quiet.py` keeps
native graphics-library messages quiet while allowing Python errors to be shown.
This copy runs independently of the original AcTExplore repository.
