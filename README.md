# Bristlebot and active-matter research code

The repository contains three cooperating Python projects:

- bristlebots/ — discrete rigid-body dynamics, propulsion and contact mechanics.
- toner_tu/ — continuum Toner–Tu active-matter equations and time integration.
- mazes/ — rectangular domains, internal obstacles and boundary-aware spatial operators.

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

For a non-interactive run:

~~~bash
python experiments/run_validation_suite.py --no-show
~~~

Run individual experiments:

~~~bash
python bristlebots/experiments/contact_parameter_sweep.py
python toner_tu/experiments/nonlinear_spatial_dynamics.py
python mazes/experiments/rounded_obstacle_validation.py
python experiments/dead_end_corridor_comparison.py
~~~

## Rounded maze variants and simulations

The experiment branch contains straight, L-turn, S-bend, U-turn and T-junction
geometries. Each wall is a capsule with half-thickness 2R. The discrete model
uses CapsuleWall contact, so the robot-wall exclusion distance is the sum of
robot radius and wall radius. The continuum model uses the same analytic
RoundedSegment solids and grid-resolved no-flux boundary operators.

Install the packages as above, then run all five comparisons:

~~~bash
python experiments/run_rounded_maze_simulations.py
~~~

A short test run:

~~~bash
python experiments/run_rounded_maze_simulations.py --variants straight --final-time 0.5 --no-gif
~~~

Outputs are written under results/maze_simulations/: geometry previews,
per-maze metrics.csv, robot_trajectories.csv, final_comparison.png, optional
comparison.gif and an overall summary.csv. The goal observable is the fraction
of robots or continuum mass inside a radius-4R disk at the designated end.

Both models share the geometry, length scale, nominal free speed and total
initial population/mass (nine). Their initial states are not identical:
one is nine interacting rigid disks, the other a smooth density/polarization
field. This is a model comparison, not proof that Toner–Tu is the large-N limit
of this contact model. The continuum boundary is grid-resolved; grid
convergence and coefficient calibration are required for quantitative claims.

GitHub Actions runs the simulations on pushes to the experiment branch and
uploads all outputs as an artifact. Simulation duration can be adjusted when
manually starting the workflow.


## Corrected thin-wall maze geometry

The experiment uses zero-thickness wall centrelines. Only turns are filleted,
with curvature radius equal to one robot diameter (2R). The intended minimum
clear gap between distinct neighbouring wall runs is five robot diameters
(10R). The mechanical model approximates each curve with zero-thickness
contact segments (maximum chord sagitta 0.02R). The continuum model uses a
grid-scale mask band as a numerical no-flux representation, not as physical
wall thickness. Grid convergence is required for quantitative comparison.
Earlier capsule-wall simulation results are superseded and must not be used.
