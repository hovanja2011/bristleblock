"""Compare discrete bristlebots with a dense Toner–Tu continuum plug.

Nine mechanical robots start spaced inside a long dead-end corridor. The
continuum model represents a larger population initially concentrated near
the open entrance and coherently moving toward the closed end. These are
different initial conditions, not a particle-by-particle comparison.
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from bristlebots.contacts import ContactParameters
from bristlebots.geometry import Wall
from bristlebots.robot import Robot
from bristlebots.simulation import step_robots
from mazes import MazeGeometry, RoundedSegment
from toner_tu.fields import Fields
from toner_tu.parameters import TonerTuParameters
from toner_tu.solver import integrate


# Lengths are measured in robot radii.
RADIUS = 1.0
CORRIDOR_WIDTH = 10.0 * RADIUS  # five robot diameters
CORRIDOR_LENGTH = 40.0 * RADIUS  # twenty robot diameters (twice the previous length)
DOMAIN_WIDTH = 51.0 * RADIUS
DOMAIN_HEIGHT = 14.0 * RADIUS
MOUTH_X = 8.5 * RADIUS
DEAD_END_X = MOUTH_X + CORRIDOR_LENGTH
LOWER_WALL_Y = 2.0 * RADIUS
UPPER_WALL_Y = LOWER_WALL_Y + CORRIDOR_WIDTH
CENTRE_Y = 0.5 * (LOWER_WALL_Y + UPPER_WALL_Y)

N_ROBOTS = 9
INITIAL_SPEED = RADIUS  # one robot radius per unit time
# Nine robots start inside the corridor, with clear gaps between their centres.
# Three longitudinal positions and three transverse positions form a 3-by-3 array.
INITIAL_X = np.repeat(MOUTH_X + np.array([3.0, 8.0, 13.0]) * RADIUS, 3)
INITIAL_Y = CENTRE_Y + np.tile(np.array([-2.5, 0.0, 2.5]) * RADIUS, 3)
# Every robot has its own heading; all initially move generally toward the dead end.
HEADINGS = np.deg2rad(np.array([-20.0, -15.0, -10.0, -5.0, 0.0,
                                5.0, 10.0, 15.0, 20.0]))
SPEEDS = np.full(N_ROBOTS, INITIAL_SPEED)
FINAL_TIME = 24.0
MECHANICAL_DT = 0.001
CONTINUUM_DT = 0.002
SAMPLE_INTERVAL = 0.25
GRID_NX, GRID_NY = 240, 72
CONTINUUM_INITIAL_MASS = 30.0
CONTINUUM_PLUG_LENGTH = 15.0 * RADIUS
CONTINUUM_EDGE_WIDTH = 0.45 * RADIUS


def make_mechanical_setup():
    """Create the corridor and nine equal-speed robots already inside it."""
    walls = [
        Wall((MOUTH_X, LOWER_WALL_Y), (DEAD_END_X, LOWER_WALL_Y)),
        Wall((MOUTH_X, UPPER_WALL_Y), (DEAD_END_X, UPPER_WALL_Y)),
        Wall((DEAD_END_X, LOWER_WALL_Y), (DEAD_END_X, UPPER_WALL_Y)),
    ]
    drag = 1.0
    robots = []
    for index, speed in enumerate(SPEEDS):
        theta = float(HEADINGS[index])
        velocity = (speed * np.cos(theta), speed * np.sin(theta))
        robots.append(Robot(
            position=(INITIAL_X[index], INITIAL_Y[index]),
            velocity=velocity,
            theta=theta,
            radius=RADIUS,
            mass=1.0,
            propulsion_force=drag * speed,
            translational_drag=drag,
            rotational_drag=0.2,
        ))
    contacts = ContactParameters(
        normal_stiffness=5000.0,
        normal_damping=20.0,
        mu_static=0.4,
        mu_kinetic=0.3,
        tangential_stiffness=800.0,
        tangential_damping=1.0,
    )
    return robots, walls, contacts


def make_continuum_setup():
    """Create a dense continuum plug at the entrance of the same corridor."""
    geometry = MazeGeometry(
        DOMAIN_WIDTH,
        DOMAIN_HEIGHT,
        obstacles=(
            RoundedSegment((MOUTH_X, LOWER_WALL_Y),
                           (DEAD_END_X, LOWER_WALL_Y), RADIUS),
            RoundedSegment((MOUTH_X, UPPER_WALL_Y),
                           (DEAD_END_X, UPPER_WALL_Y), RADIUS),
            RoundedSegment((DEAD_END_X, LOWER_WALL_Y),
                           (DEAD_END_X, UPPER_WALL_Y), RADIUS),
        ),
    )
    grid = geometry.grid(GRID_NX, GRID_NY)
    domain = geometry.operators(grid)
    x, y = grid.coordinates()
    fluid_mask = ~domain.solid_mask

    # Smooth dense plug at the open entrance, moving coherently toward the
    # dead end. Its integral is the coarse-grained number of robots.
    edge = CONTINUUM_EDGE_WIDTH
    x_left = MOUTH_X + 0.25 * RADIUS
    x_right = x_left + CONTINUUM_PLUG_LENGTH
    y_low = LOWER_WALL_Y + RADIUS + 0.25 * RADIUS
    y_high = UPPER_WALL_Y - RADIUS - 0.25 * RADIUS
    window_x = (
        0.5 * (1.0 + np.tanh((x - x_left) / edge))
        * 0.5 * (1.0 + np.tanh((x_right - x) / edge))
    )
    window_y = (
        0.5 * (1.0 + np.tanh((y - y_low) / edge))
        * 0.5 * (1.0 + np.tanh((y_high - y) / edge))
    )
    rho = window_x * window_y
    rho[~fluid_mask] = 0.0
    rho *= CONTINUUM_INITIAL_MASS / (np.sum(rho) * grid.dx * grid.dy)

    # The polar velocity field is uniformly oriented toward the dead end.
    # This avoids halving the advective flux at the edge of the density plug
    # when face velocities are interpolated from neighboring grid cells.
    vx = np.full_like(rho, INITIAL_SPEED)
    vy = np.zeros_like(rho)
    fields = domain.mask_fields(Fields(rho, vx, vy))
    # The ordered Toner–Tu state has preferred speed R/time; its mass represents
    # a much larger population than the nine-particle mechanical sample.
    parameters = TonerTuParameters(
        alpha=INITIAL_SPEED**2,
        beta=1.0,
        sigma=0.12,
        diffusion=0.025,
        lambda_=1.0,
    )
    return fields, grid, domain, parameters


def mechanical_metrics(robots):
    positions = np.asarray([robot.position for robot in robots])
    x = positions[:, 0]
    return {
        "x_centroid": float(np.mean(x)),
        "x_spread": float(np.std(x)),
        "fraction_near_dead_end": float(np.mean(x > DEAD_END_X - 2.0 * RADIUS)),
        "mass_or_robot_count": float(len(robots)),
    }


def continuum_metrics(fields, grid, solid_mask):
    fluid = ~solid_mask
    weights = np.where(fluid, fields.rho, 0.0)
    mass = float(np.sum(weights) * grid.dx * grid.dy)
    if mass <= 0.0:
        return {
            "x_centroid": float("nan"),
            "x_spread": float("nan"),
            "fraction_near_dead_end": 0.0,
            "mass_or_robot_count": mass,
        }
    x, _ = grid.coordinates()
    centroid = float(np.sum(weights * x) * grid.dx * grid.dy / mass)
    variance = float(
        np.sum(weights * (x - centroid)**2) * grid.dx * grid.dy / mass
    )
    near = x > DEAD_END_X - 2.0 * RADIUS
    near_fraction = float(
        np.sum(weights[near]) * grid.dx * grid.dy / mass
    )
    return {
        "x_centroid": centroid,
        "x_spread": float(np.sqrt(max(variance, 0.0))),
        "fraction_near_dead_end": near_fraction,
        "mass_or_robot_count": mass,
    }


def domain_mask(grid):
    """Return the obstacle mask used by this experiment's continuum domain."""
    # The mask is reconstructed from the same analytic geometry so the
    # diagnostics do not depend on private implementation attributes.
    geometry = MazeGeometry(
        DOMAIN_WIDTH,
        DOMAIN_HEIGHT,
        obstacles=(
            RoundedSegment((MOUTH_X, LOWER_WALL_Y),
                           (DEAD_END_X, LOWER_WALL_Y), RADIUS),
            RoundedSegment((MOUTH_X, UPPER_WALL_Y),
                           (DEAD_END_X, UPPER_WALL_Y), RADIUS),
            RoundedSegment((DEAD_END_X, LOWER_WALL_Y),
                           (DEAD_END_X, UPPER_WALL_Y), RADIUS),
        ),
    )
    return geometry.solid_mask(grid)


class LiveComparison:
    """Update a side-by-side mechanics/continuum view during integration."""

    def __init__(self, robots, fields, grid):
        plt.ion()
        self.fig, self.axes = plt.subplots(1, 2, figsize=(12, 5))
        self.colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, N_ROBOTS))
        self.circles = []
        ax = self.axes[0]
        ax.plot([MOUTH_X, DEAD_END_X], [LOWER_WALL_Y, LOWER_WALL_Y], "k-", lw=2)
        ax.plot([MOUTH_X, DEAD_END_X], [UPPER_WALL_Y, UPPER_WALL_Y], "k-", lw=2)
        ax.plot([DEAD_END_X, DEAD_END_X], [LOWER_WALL_Y, UPPER_WALL_Y], "k-", lw=2)
        for i, robot in enumerate(robots):
            patch = Circle(robot.position, RADIUS, color=self.colors[i],
                           alpha=0.85, ec="black", lw=0.5)
            ax.add_patch(patch)
            self.circles.append(patch)
        ax.set_title("Mechanical robots")
        self._format_axis(ax)

        self.xgrid, self.ygrid = grid.coordinates()
        ax = self.axes[1]
        self.mesh = ax.pcolormesh(
            self.xgrid, self.ygrid, fields.rho, shading="nearest", cmap="magma"
        )
        ax.plot([MOUTH_X, DEAD_END_X], [LOWER_WALL_Y, LOWER_WALL_Y],
                color="cyan", lw=1.2)
        ax.plot([MOUTH_X, DEAD_END_X], [UPPER_WALL_Y, UPPER_WALL_Y],
                color="cyan", lw=1.2)
        ax.plot([DEAD_END_X, DEAD_END_X], [LOWER_WALL_Y, UPPER_WALL_Y],
                color="cyan", lw=1.2)
        ax.set_title("Toner–Tu density")
        self._format_axis(ax)
        self.fig.colorbar(self.mesh, ax=ax, label="Density")
        self.time_label = self.fig.suptitle("Simulation time: 0.00")
        self.fig.tight_layout()
        self.fig.show()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    @staticmethod
    def _format_axis(ax):
        ax.set_aspect("equal")
        ax.set_xlim(0, DOMAIN_WIDTH)
        ax.set_ylim(0, DOMAIN_HEIGHT)
        ax.set_xlabel("x / R")
        ax.set_ylabel("y / R")
        ax.grid(alpha=0.15)

    def update(self, time, robots, fields):
        for patch, robot in zip(self.circles, robots):
            patch.center = robot.position
        self.mesh.set_array(fields.rho.ravel())
        self.mesh.set_clim(0.0, max(float(np.max(fields.rho)), 1e-12))
        self.time_label.set_text(f"Simulation time: {time:.2f}")
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        plt.pause(0.001)

    def close(self):
        plt.ioff()


def run_experiment(show_live=False):
    robots, walls, contacts = make_mechanical_setup()
    fields, grid, domain, parameters = make_continuum_setup()

    mechanical_steps_per_sample = round(SAMPLE_INTERVAL / MECHANICAL_DT)
    continuum_steps_per_sample = round(SAMPLE_INTERVAL / CONTINUUM_DT)
    solid_mask = domain.solid_mask
    live_view = LiveComparison(robots, fields, grid) if show_live else None
    n_samples = round(FINAL_TIME / SAMPLE_INTERVAL)

    times = [0.0]
    mechanical_history = [[robot.position.copy() for robot in robots]]
    mechanical_velocity_history = [[robot.velocity.copy() for robot in robots]]
    continuum_history = [fields.rho.copy()]
    continuum_vx_history = [fields.vx.copy()]
    continuum_vy_history = [fields.vy.copy()]
    mechanical_rows = []
    continuum_rows = []

    for sample in range(n_samples + 1):
        time = sample * SAMPLE_INTERVAL
        m = mechanical_metrics(robots)
        c = continuum_metrics(fields, grid, solid_mask)
        mechanical_rows.append({"time": time, **m})
        continuum_rows.append({"time": time, **c})
        if live_view is not None:
            live_view.update(time, robots, fields)
        if sample == n_samples:
            break

        for _ in range(mechanical_steps_per_sample):
            step_robots(
                robots, MECHANICAL_DT, walls=walls,
                contact_parameters=contacts,
            )
        fields = integrate(
            fields, grid, parameters, CONTINUUM_DT,
            n_steps=continuum_steps_per_sample, domain=domain,
        )
        times.append((sample + 1) * SAMPLE_INTERVAL)
        mechanical_history.append(
            [robot.position.copy() for robot in robots]
        )
        mechanical_velocity_history.append(
            [robot.velocity.copy() for robot in robots]
        )
        continuum_history.append(fields.rho.copy())
        continuum_vx_history.append(fields.vx.copy())
        continuum_vy_history.append(fields.vy.copy())

    if live_view is not None:
        live_view.close()
    return (
        np.asarray(times),
        np.asarray(mechanical_history),
        np.asarray(mechanical_velocity_history),
        np.asarray(continuum_history),
        np.asarray(continuum_vx_history),
        np.asarray(continuum_vy_history),
        mechanical_rows,
        continuum_rows,
        grid,
        solid_mask,
    )


def save_comparison_animation(output, times, mechanical, continuum, grid):
    """Save paired mechanics/continuum histories as a portable GIF."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, N_ROBOTS))
    circles = []
    left = axes[0]
    left.plot([MOUTH_X, DEAD_END_X], [LOWER_WALL_Y, LOWER_WALL_Y], "k-", lw=2)
    left.plot([MOUTH_X, DEAD_END_X], [UPPER_WALL_Y, UPPER_WALL_Y], "k-", lw=2)
    left.plot([DEAD_END_X, DEAD_END_X], [LOWER_WALL_Y, UPPER_WALL_Y], "k-", lw=2)
    for i, position in enumerate(mechanical[0]):
        patch = Circle(position, RADIUS, color=colors[i], alpha=0.85, ec="black", lw=0.5)
        left.add_patch(patch)
        circles.append(patch)
    left.set_title("Mechanical robots (N=9)")

    xgrid, ygrid = grid.coordinates()
    right = axes[1]
    vmax = max(float(np.max(frame)) for frame in continuum)
    mesh = right.pcolormesh(xgrid, ygrid, continuum[0], shading="nearest",
                            cmap="magma", vmin=0.0, vmax=max(vmax, 1e-12))
    right.plot([MOUTH_X, DEAD_END_X], [LOWER_WALL_Y, LOWER_WALL_Y], color="cyan", lw=1.2)
    right.plot([MOUTH_X, DEAD_END_X], [UPPER_WALL_Y, UPPER_WALL_Y], color="cyan", lw=1.2)
    right.plot([DEAD_END_X, DEAD_END_X], [LOWER_WALL_Y, UPPER_WALL_Y], color="cyan", lw=1.2)
    right.set_title(f"Toner–Tu continuum (mass={CONTINUUM_INITIAL_MASS:g})")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(0, DOMAIN_WIDTH)
        ax.set_ylim(0, DOMAIN_HEIGHT)
        ax.set_xlabel("x / R")
        ax.set_ylabel("y / R")
        ax.grid(alpha=0.15)
    fig.colorbar(mesh, ax=right, label="Density")
    time_label = fig.suptitle(f"Simulation time: {times[0]:.2f}")
    fig.tight_layout()

    def update(frame):
        for patch, position in zip(circles, mechanical[frame]):
            patch.center = position
        mesh.set_array(continuum[frame].ravel())
        time_label.set_text(f"Simulation time: {times[frame]:.2f}")
        return [*circles, mesh, time_label]

    animation = FuncAnimation(fig, update, frames=len(times), interval=125,
                              blit=False, repeat=True)
    path = output / "dead_end_corridor_comparison.gif"
    animation.save(path, writer=PillowWriter(fps=8), dpi=90)
    plt.close(fig)
    print(f"Saved animation to {path}")

def save_outputs(output, times, mechanical, mechanical_velocities,
                 continuum, continuum_vx, continuum_vy, mechanical_rows,
                 continuum_rows, grid, solid_mask):
    output.mkdir(parents=True, exist_ok=True)

    # Full sampled state history: all GIFs can be regenerated without
    # rerunning either physical model.
    np.savez_compressed(
        output / "dead_end_corridor_history.npz",
        times=times,
        mechanical_positions=mechanical,
        mechanical_velocities=mechanical_velocities,
        continuum_rho=continuum,
        continuum_vx=continuum_vx,
        continuum_vy=continuum_vy,
        grid_nx=GRID_NX,
        grid_ny=GRID_NY,
        grid_lx=DOMAIN_WIDTH,
        grid_ly=DOMAIN_HEIGHT,
        solid_mask=solid_mask,
    )

    with (output / "dead_end_corridor_comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "time", "mechanical_x_centroid", "toner_tu_x_centroid",
            "mechanical_x_spread", "toner_tu_x_spread",
            "mechanical_fraction_near_dead_end",
            "toner_tu_fraction_near_dead_end",
            "mechanical_robot_count", "toner_tu_total_mass",
        ))
        for m, c in zip(mechanical_rows, continuum_rows):
            writer.writerow((
                m["time"], m["x_centroid"], c["x_centroid"],
                m["x_spread"], c["x_spread"],
                m["fraction_near_dead_end"], c["fraction_near_dead_end"],
                m["mass_or_robot_count"], c["mass_or_robot_count"],
            ))

    with (output / "dead_end_corridor_robot_trajectories.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("time", "robot_id", "free_running_speed", "x", "y"))
        for time, positions in zip(times, mechanical):
            for robot_id, (position, speed) in enumerate(zip(positions, SPEEDS), 1):
                writer.writerow((time, robot_id, speed, position[0], position[1]))

    # Compare both models at identical physical times.
    snapshot_indices = [0, len(times)//4, len(times)//2,
                        3*len(times)//4, len(times)-1]
    fig, axes = plt.subplots(2, len(snapshot_indices), figsize=(16, 6),
                             sharex=True, sharey=True)
    colors = plt.get_cmap("viridis")(
        np.linspace(0.08, 0.92, N_ROBOTS)
    )
    xgrid, ygrid = grid.coordinates()
    vmax = max(float(np.max(frame)) for frame in continuum)
    for column, index in enumerate(snapshot_indices):
        ax = axes[0, column]
        ax.plot([MOUTH_X, DEAD_END_X], [LOWER_WALL_Y, LOWER_WALL_Y], "k-", lw=2)
        ax.plot([MOUTH_X, DEAD_END_X], [UPPER_WALL_Y, UPPER_WALL_Y], "k-", lw=2)
        ax.plot([DEAD_END_X, DEAD_END_X], [LOWER_WALL_Y, UPPER_WALL_Y], "k-", lw=2)
        for robot_id, position in enumerate(mechanical[index]):
            ax.add_patch(Circle(position, RADIUS, color=colors[robot_id],
                                alpha=0.85, ec="black", lw=0.35))
        ax.set_title(f"Mechanical, t={times[index]:.2f}")
        ax.set_aspect("equal")
        ax.set_xlim(0, DOMAIN_WIDTH)
        ax.set_ylim(0, DOMAIN_HEIGHT)
        ax.grid(alpha=0.15)

        ax = axes[1, column]
        image = ax.pcolormesh(
            xgrid, ygrid, continuum[index], shading="nearest",
            vmin=0.0, vmax=vmax, cmap="magma",
        )
        ax.contour(xgrid, ygrid, solid_mask.astype(float),
                   levels=[0.5], colors="cyan", linewidths=0.5)
        ax.set_title(f"Toner–Tu, t={times[index]:.2f}")
        ax.set_aspect("equal")
        ax.set_xlim(0, DOMAIN_WIDTH)
        ax.set_ylim(0, DOMAIN_HEIGHT)
        ax.grid(alpha=0.15)
    axes[0, 0].set_ylabel("y / robot radii")
    axes[1, 0].set_ylabel("y / robot radii")
    for ax in axes[-1, :]:
        ax.set_xlabel("x / robot radii")
    fig.colorbar(image, ax=axes[1, :].tolist(), label="Continuum density")
    fig.suptitle(
        "Nine equal-speed robots in a dead-end corridor: mechanics vs Toner–Tu",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output / "dead_end_corridor_comparison.png",
                dpi=170, bbox_inches="tight")
    plt.close(fig)

    # A compact time-series comparison of centre-of-mass progress and queueing.
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(times, [r["x_centroid"] for r in mechanical_rows],
                 label="Mechanical")
    axes[0].plot(times, [r["x_centroid"] for r in continuum_rows],
                 label="Toner–Tu")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Density/particle-weighted x centroid")
    axes[0].legend()
    axes[1].plot(times, [r["fraction_near_dead_end"] for r in mechanical_rows],
                 label="Mechanical")
    axes[1].plot(times, [r["fraction_near_dead_end"] for r in continuum_rows],
                 label="Toner–Tu")
    axes[1].set_xlabel("Time")
    axes[1].set_ylabel("Fraction within 2R of dead end")
    axes[1].legend()
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output / "dead_end_corridor_metrics.png", dpi=170)
    plt.close(fig)

    # Encode the stored histories; the physical simulation is not rerun.
    save_comparison_animation(output, times, mechanical, continuum, grid)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/dead_end_corridor")
    parser.add_argument("--no-show", action="store_true",
                        help="Disable the live animation (for headless runs)")
    args = parser.parse_args()
    output = Path(args.output_dir)

    results = run_experiment(show_live=not args.no_show)
    save_outputs(output, *results)
    print(f"Saved dead-end corridor comparison to {output}")
    print("Mechanical initial condition: 9 spaced robots inside the corridor "
          "with distinct headings.")
    print(f"Toner–Tu initial condition: a coherent dense plug near the open "
          f"entrance, moving toward the dead end; integrated mass = "
          f"{CONTINUUM_INITIAL_MASS:g}.")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
