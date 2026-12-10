"""Create trajectory and speed GIFs from a saved dead-end corridor run.

This is a post-processing script: it reads the sampled state archive and does
not integrate either physical model again.
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import Normalize
from matplotlib.patches import Circle
from toner_tu.fields import Grid


RADIUS = 1.0
CORRIDOR_WIDTH = 10.0 * RADIUS
CORRIDOR_LENGTH = 40.0 * RADIUS
DOMAIN_WIDTH = 51.0 * RADIUS
DOMAIN_HEIGHT = 14.0 * RADIUS
MOUTH_X = 8.5 * RADIUS
DEAD_END_X = MOUTH_X + CORRIDOR_LENGTH
LOWER_WALL_Y = 2.0 * RADIUS
UPPER_WALL_Y = LOWER_WALL_Y + CORRIDOR_WIDTH
CENTRE_Y = 0.5 * (LOWER_WALL_Y + UPPER_WALL_Y)


def draw_corridor(ax):
    ax.plot([MOUTH_X, DEAD_END_X], [LOWER_WALL_Y, LOWER_WALL_Y],
            color="black", lw=2)
    ax.plot([MOUTH_X, DEAD_END_X], [UPPER_WALL_Y, UPPER_WALL_Y],
            color="black", lw=2)
    ax.plot([DEAD_END_X, DEAD_END_X], [LOWER_WALL_Y, UPPER_WALL_Y],
            color="black", lw=2)
    ax.set_xlim(0, DOMAIN_WIDTH)
    ax.set_ylim(0, DOMAIN_HEIGHT)
    ax.set_aspect("equal")
    ax.set_xlabel("x / R")
    ax.set_ylabel("y / R")
    ax.grid(alpha=0.15)


def density_centroid(rho_history, xgrid, dx, dy):
    masses = np.sum(rho_history, axis=(1, 2)) * dx * dy
    x_positions = np.full(len(masses), np.nan)
    y_positions = np.full(len(masses), np.nan)
    for k, mass in enumerate(masses):
        if mass > 0:
            weights = rho_history[k]
            x_positions[k] = np.sum(weights * xgrid) * dx * dy / mass
            y_positions[k] = np.sum(weights * YGRID) * dx * dy / mass
    return x_positions, y_positions


def make_trajectory_gif(path, times, positions, rho, grid):
    n_frames, n_robots, _ = positions.shape
    xgrid, ygrid = grid.coordinates()
    global YGRID
    YGRID = ygrid

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    left, right = axes
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, n_robots))

    draw_corridor(left)
    left.set_title("Mechanical robots: sampled trajectories")
    trails = []
    bodies = []
    for i in range(n_robots):
        line, = left.plot([], [], color=colors[i], lw=1.5, alpha=0.8)
        trails.append(line)
        body = Circle(positions[0, i], RADIUS, facecolor=colors[i],
                      edgecolor="black", lw=0.5, zorder=4)
        left.add_patch(body)
        bodies.append(body)

    draw_corridor(right)
    right.set_title("Toner–Tu: density and density-centroid path")
    rho_max = max(float(np.max(rho)), 1e-12)
    mesh = right.pcolormesh(xgrid, ygrid, rho[0], shading="nearest",
                            cmap="magma", vmin=0, vmax=rho_max)
    centroid_x = np.sum(rho * xgrid[None, :, :], axis=(1, 2))
    centroid_y = np.sum(rho * ygrid[None, :, :], axis=(1, 2))
    mass = np.sum(rho, axis=(1, 2))
    centroid_x = np.divide(centroid_x, mass, out=np.full_like(mass, np.nan),
                           where=mass > 0)
    centroid_y = np.divide(centroid_y, mass, out=np.full_like(mass, np.nan),
                           where=mass > 0)
    centroid_line, = right.plot([], [], color="cyan", lw=2,
                                label="density centroid")
    centroid_point, = right.plot([], [], "o", color="cyan", ms=5)
    right.legend(loc="upper left")
    fig.colorbar(mesh, ax=right, label="Density")
    time_label = fig.suptitle("t = 0")

    def update(frame):
        for i in range(n_robots):
            trails[i].set_data(positions[:frame + 1, i, 0],
                               positions[:frame + 1, i, 1])
            bodies[i].center = positions[frame, i]
        mesh.set_array(rho[frame].ravel())
        centroid_line.set_data(centroid_x[:frame + 1], centroid_y[:frame + 1])
        centroid_point.set_data([centroid_x[frame]], [centroid_y[frame]])
        time_label.set_text(f"Trajectory history — t = {times[frame]:.2f}")
        return [*trails, *bodies, mesh, centroid_line, centroid_point,
                time_label]

    animation = FuncAnimation(fig, update, frames=n_frames, interval=125,
                              blit=False, repeat=True, cache_frame_data=False)
    fig.tight_layout()
    animation.save(path, writer=PillowWriter(fps=8), dpi=100)
    plt.close(fig)


def make_speed_gif(path, times, positions, velocities, rho, vx, vy, grid):
    n_frames, n_robots, _ = positions.shape
    xgrid, ygrid = grid.coordinates()
    robot_speeds = np.linalg.norm(velocities, axis=2)
    continuum_speeds = np.hypot(vx, vy)
    vmax = max(float(np.max(robot_speeds)),
               float(np.max(continuum_speeds)), 1e-12)
    norm = Normalize(0, vmax)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    left, right = axes
    draw_corridor(left)
    draw_corridor(right)
    left.set_title("Mechanical robots: instantaneous velocity")
    right.set_title("Toner–Tu: local speed and velocity vectors")

    colors = plt.get_cmap("viridis")
    bodies = []
    for i in range(n_robots):
        body = Circle(positions[0, i], RADIUS,
                      facecolor=colors(norm(robot_speeds[0, i])),
                      edgecolor="black", lw=0.5, zorder=4)
        left.add_patch(body)
        bodies.append(body)
    robot_quiver = left.quiver(
        positions[0, :, 0], positions[0, :, 1],
        velocities[0, :, 0], velocities[0, :, 1],
        robot_speeds[0], cmap="viridis", norm=norm,
        angles="xy", scale_units="xy", scale=1, width=0.006,
        zorder=5,
    )

    stride = 8
    speed_mesh = right.pcolormesh(
        xgrid, ygrid, continuum_speeds[0], shading="nearest",
        cmap="viridis", norm=norm,
    )
    field_quiver = right.quiver(
        xgrid[::stride, ::stride], ygrid[::stride, ::stride],
        vx[0, ::stride, ::stride], vy[0, ::stride, ::stride],
        color="white", angles="xy", scale_units="xy", scale=None,
        width=0.003,
    )
    fig.colorbar(speed_mesh, ax=axes, label="Speed")
    time_label = fig.suptitle("Instantaneous speed — t = 0")

    def update(frame):
        for i, body in enumerate(bodies):
            body.center = positions[frame, i]
            body.set_facecolor(colors(norm(robot_speeds[frame, i])))
        robot_quiver.set_offsets(positions[frame])
        robot_quiver.set_UVC(velocities[frame, :, 0],
                             velocities[frame, :, 1],
                             robot_speeds[frame])
        speed_mesh.set_array(continuum_speeds[frame].ravel())
        field_quiver.set_UVC(vx[frame, ::stride, ::stride],
                             vy[frame, ::stride, ::stride])
        time_label.set_text(f"Instantaneous speed — t = {times[frame]:.2f}")
        return [*bodies, robot_quiver, speed_mesh, field_quiver, time_label]

    animation = FuncAnimation(fig, update, frames=n_frames, interval=125,
                              blit=False, repeat=True, cache_frame_data=False)
    fig.tight_layout()
    animation.save(path, writer=PillowWriter(fps=8), dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="results/dead_end_corridor/dead_end_corridor_history.npz",
    )
    parser.add_argument("--output-dir", default="results/dead_end_corridor")
    args = parser.parse_args()

    archive_path = Path(args.input)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    with np.load(archive_path) as data:
        times = data["times"]
        positions = data["mechanical_positions"]
        velocities = data["mechanical_velocities"]
        rho = data["continuum_rho"]
        vx = data["continuum_vx"]
        vy = data["continuum_vy"]
        grid = Grid(
            int(data["grid_nx"]), int(data["grid_ny"]),
            float(data["grid_lx"]), float(data["grid_ly"]),
        )

    expected = len(times)
    arrays = (positions, velocities, rho, vx, vy)
    if any(len(array) != expected for array in arrays):
        raise ValueError("Saved histories do not share the same time axis.")

    trajectories_path = output / "dead_end_corridor_trajectories.gif"
    speeds_path = output / "dead_end_corridor_speeds.gif"
    make_trajectory_gif(trajectories_path, times, positions, rho, grid)
    make_speed_gif(speeds_path, times, positions, velocities, rho, vx, vy, grid)
    print(f"Saved {trajectories_path}")
    print(f"Saved {speeds_path}")


if __name__ == "__main__":
    main()
