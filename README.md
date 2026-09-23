# tactile_slide

A standalone, simplified copy of AcTExplore's `examples/examples_sphere_f10`.
A DIGIT sensor presses onto a sphere and follows one circular path using the
original tactile force, contact-centering, and heading feedback. Depth
compensation is disabled by default.

## Run

Use the existing `actexplore` conda environment:

```bash
conda activate actexplore
cd /home/shengyin/projects/tactile_slide
python run.py
```

PyBullet visualization opens by default. The simulation starts automatically,
presses into contact, then traces the circle at 8 mm/s. After one lap, the window
stays open. Close it or press Ctrl+C in the terminal to exit. A desktop display
is required for the default visualization. A cyan line traces the actual DIGIT
sensor body-frame origin during pressing and sliding, and remains visible after
the lap finishes.

Only the PyBullet scene is shown. Tactile force/depth feedback remains internal;
there are no extra plots, tactile image windows, videos, saved data, or normal-run
console output.

For a short run that closes automatically:

```bash
python run.py --steps 100
```

For a run without a window (using EGL for the tactile renderer):

```bash
python run.py --headless --steps 100
```

`--steps` counts sliding steps after the initial contact phase. Omitting it runs
one lap. The sphere/DIGIT assets and the required TACTO code are included, so the
copy does not import or read files from the original AcTExplore repository.
