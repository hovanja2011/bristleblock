# Bristlebot and active-matter research code

The repository contains three cooperating Python projects:

- **bristlebots/** — discrete rigid-body dynamics, propulsion and contact mechanics.
- **toner_tu/** — continuum Toner–Tu active-matter equations and time integration.
- **mazes/** — rectangular domains, internal obstacles and boundary-aware spatial operators.

## Install

Use Python 3.10 or newer, from the repository root:

~~~bash
python -m pip install -e "./toner_tu[viz,test]"
python -m pip install -e "./mazes"
python -m pip install -e "./bristlebots[test]"
~~~

## Test

~~~bash
python -m pytest toner_tu/tests
python -m pytest mazes/tests
python -m pytest bristlebots/tests
~~~

## Run models and view experiments

Run the full validation and visualization suite:

~~~bash
python experiments/run_validation_suite.py
~~~

This opens Matplotlib plots and interactive animations. The bristlebots contact
study displays stiffness/friction sweeps; the nonlinear Toner–Tu run animates
density, velocity and vorticity. The maze experiment plots a rounded polyline
wall, a circular obstacle and geometric grid-refinement error.

For a non-interactive run that only writes files:

~~~bash
python experiments/run_validation_suite.py --no-show
~~~

All CSV tables and PNG figures are written to results/validation/. The combined
summary is summary.csv. GitHub Actions uploads the same directory as the
validation-results artifact.

Run one experiment by itself:

~~~bash
python bristlebots/experiments/contact_parameter_sweep.py
python toner_tu/experiments/nonlinear_spatial_dynamics.py
python mazes/experiments/rounded_obstacle_validation.py
python experiments/dead_end_corridor_comparison.py
~~~

Every experiment accepts --output-dir PATH and --no-show. The dead-end corridor is five robot diameters wide and twenty robot diameters long. The mechanical model has nine equal-speed robots already inside it in a spaced 3×3 arrangement, with different headings. The Toner–Tu model now represents a larger population: a smooth dense plug with integrated mass 30 is initially placed just inside the open end and moves coherently toward the closed end. This is a continuum hydrodynamic scenario, not a particle-by-particle match to the nine-robot run; interpreting it as the large-population limit requires calibration of the continuum coefficients against many-particle simulations. Locally, a live side-by-side view updates during integration every 0.25 simulation-time units. After integration, the stored histories are encoded as results/dead_end_corridor/dead_end_corridor_comparison.gif, alongside paired snapshots, metric time series and individual mechanical robot trajectories. The GIF is generated from saved simulation histories, so the physical calculation is not repeated. Use --no-show for headless runs such as GitHub Actions.


## Simple rounded maze variants

A separate geometry catalogue is available on the `experiment/simple-rounded-mazes`
branch. It contains a straight dead-end corridor, an L-turn, an S-bend, a U-turn
and a T-junction. Every wall segment is built with a rounding/cap radius of
`2 * ROBOT_RADIUS`. The layouts use the same domain and coordinate scale so
they can be compared without changing the plotting window.

Generate geometry-mask previews with:

~~~bash
python experiments/rounded_maze_variants.py
~~~

The PNG previews are written to `results/maze_variants/`. This first step
defines and visualizes the geometries only; it does not yet run the mechanical
or Toner–Tu dynamics. In particular, the discrete `bristlebots.Wall` contact
model still needs a rounded-wall representation before the same corner shape
can be claimed for both models.

## Rounded maze geometry example

~~~python
from mazes import MazeGeometry, CircleObstacle, RoundedPolyline

maze = MazeGeometry(
    width=20.0, height=12.0,
    obstacles=(
        RoundedPolyline(((4.0, 3.0), (12.0, 3.0), (12.0, 9.0)), radius=0.25),
        CircleObstacle((16.0, 7.0), radius=1.0),
    ),
)
grid = maze.grid(200, 120)
operators = maze.operators(grid)
fields = operators.mask_fields(fields)
result = integrate(fields, grid, parameters, dt=1e-3, n_steps=1000,
                   domain=operators)
~~~

The maze boundary operators conserve density and block flux through internal
solid faces. Rounded shapes are analytically defined but currently represented
by a grid-resolved Cartesian mask, not a high-order cut-cell boundary method.

See ARCHITECTURE.md, STAGE1_AUDIT.md, and STAGE2_VALIDATION.md for model
assumptions, numerical scope and known limitations.
