"""Run mechanical and Toner-Tu simulations for all rounded maze variants."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
import numpy as np

from bristlebots.contacts import ContactParameters
from bristlebots.geometry import CapsuleWall
from bristlebots.robot import Robot
from bristlebots.simulation import step_robots
from toner_tu.fields import Fields
from toner_tu.parameters import TonerTuParameters
from toner_tu.solver import integrate
from rounded_maze_variants import (
    DOMAIN_HEIGHT, DOMAIN_WIDTH, MAZE_VARIANTS, ROBOT_RADIUS,
    build_geometry, save_previews,
)

N_ROBOTS = 9
SPEED = 1.0
INITIAL_POSITIONS = np.array([
    (10., 16.), (10., 19.), (10., 22.),
    (13., 16.), (13., 19.), (13., 22.),
    (16., 16.), (16., 19.), (16., 22.),
])
HEADINGS = np.deg2rad([-12, -8, -4, 0, 4, 8, 12, 16, 20])
GOALS = {
    "straight": (48., 19.), "l_turn": (35., 29.),
    "s_bend": (40., 37.), "u_turn": (34., 25.),
    "t_junction": (48., 19.),
}


def make_mechanical_setup(geometry):
    walls = [CapsuleWall(o.start, o.end, o.radius) for o in geometry.obstacles]
    robots = []
    for pos, angle in zip(INITIAL_POSITIONS, HEADINGS):
        if geometry.signed_distance(pos[0], pos[1]) <= ROBOT_RADIUS:
            raise ValueError(f"Initial robot position {pos.tolist()} intersects a wall.")
        velocity = SPEED * np.array([np.cos(angle), np.sin(angle)])
        robots.append(Robot(
            position=pos, velocity=velocity, theta=float(angle),
            radius=ROBOT_RADIUS, mass=1.0, propulsion_force=SPEED,
            translational_drag=1.0, rotational_drag=0.2,
        ))
    contacts = ContactParameters(
        normal_stiffness=5000., normal_damping=20.,
        mu_static=0.4, mu_kinetic=0.3,
        tangential_stiffness=800., tangential_damping=1.,
    )
    return robots, walls, contacts


def make_continuum_setup(geometry, nx, ny):
    grid = geometry.grid(nx, ny)
    domain = geometry.operators(grid)
    x, y = grid.coordinates()
    solid = domain.solid_mask
    rho = np.exp(-0.5*((x-13.)/4.)**2 - 0.5*((y-19.)/3.2)**2)
    rho[solid] = 0.
    mass = float(np.sum(rho)*grid.dx*grid.dy)
    if mass <= 0:
        raise ValueError("Continuum initial plug is entirely inside solid geometry.")
    rho *= N_ROBOTS/mass
    fields = domain.mask_fields(Fields(rho, np.full_like(rho, SPEED),
                                       np.zeros_like(rho)))
    params = TonerTuParameters(alpha=SPEED**2, beta=1., sigma=0.12,
                               diffusion=0.025, lambda_=1.)
    return fields, grid, domain, params


def metrics_mechanical(robots, goal):
    p = np.asarray([r.position for r in robots])
    fraction = np.mean(np.linalg.norm(p-np.asarray(goal), axis=1) <= 4*ROBOT_RADIUS)
    return dict(x=float(np.mean(p[:, 0])), y=float(np.mean(p[:, 1])),
                goal_fraction=float(fraction), mass=float(len(robots)))


def metrics_continuum(fields, grid, solid, goal):
    rho = np.where(solid, 0., fields.rho)
    mass = float(np.sum(rho)*grid.dx*grid.dy)
    if mass <= 0:
        return dict(x=float("nan"), y=float("nan"), goal_fraction=0., mass=mass)
    x, y = grid.coordinates()
    goal_mask = ((x-goal[0])**2+(y-goal[1])**2) <= (4*ROBOT_RADIUS)**2
    return dict(
        x=float(np.sum(rho*x)*grid.dx*grid.dy/mass),
        y=float(np.sum(rho*y)*grid.dx*grid.dy/mass),
        goal_fraction=float(np.sum(rho[goal_mask])*grid.dx*grid.dy/mass),
        mass=mass,
    )


def draw_walls(ax, geometry):
    for o in geometry.obstacles:
        ax.plot([o.start[0], o.end[0]], [o.start[1], o.end[1]],
                color="black", linewidth=2+2*o.radius, solid_capstyle="round")


def save_results(out, key, geometry, times, mh, rh, mr, cr, grid, goal, gif):
    out.mkdir(parents=True, exist_ok=True)
    with (out/"metrics.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "mechanical_x", "mechanical_y", "mechanical_goal_fraction",
                    "mechanical_N", "toner_tu_x", "toner_tu_y",
                    "toner_tu_goal_fraction", "toner_tu_mass"])
        for t, m, c in zip(times, mr, cr):
            w.writerow([t, m["x"], m["y"], m["goal_fraction"], m["mass"],
                        c["x"], c["y"], c["goal_fraction"], c["mass"]])
    with (out/"robot_trajectories.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "robot_id", "x", "y", "theta"])
        for t, frame in zip(times, mh):
            for i, state in enumerate(frame):
                w.writerow([t, i, *state])

    x, y = grid.coordinates()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax in axes:
        draw_walls(ax, geometry)
        ax.add_patch(Circle(goal, 4*ROBOT_RADIUS, fill=False, ls="--", ec="green"))
        ax.set(xlim=(0, DOMAIN_WIDTH), ylim=(0, DOMAIN_HEIGHT))
        ax.set_aspect("equal")
    for state in mh[-1]:
        axes[0].add_patch(Circle(state[:2], ROBOT_RADIUS, color="tab:blue", ec="black"))
    mesh = axes[1].pcolormesh(x, y, rh[-1], shading="nearest", cmap="magma")
    axes[0].set_title("Mechanical robots")
    axes[1].set_title("Toner-Tu density")
    fig.colorbar(mesh, ax=axes[1], label="Density")
    fig.suptitle(f"{key}: final state, t={times[-1]:.2f}")
    fig.tight_layout()
    fig.savefig(out/"final_comparison.png", dpi=150)
    plt.close(fig)

    if gif:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        for ax in axes:
            draw_walls(ax, geometry)
            ax.add_patch(Circle(goal, 4*ROBOT_RADIUS, fill=False, ls="--", ec="green"))
            ax.set(xlim=(0, DOMAIN_WIDTH), ylim=(0, DOMAIN_HEIGHT))
            ax.set_aspect("equal")
        patches = [Circle(s[:2], ROBOT_RADIUS, color="tab:blue", ec="black")
                   for s in mh[0]]
        for p in patches:
            axes[0].add_patch(p)
        mesh = axes[1].pcolormesh(x, y, rh[0], shading="nearest", cmap="magma",
                                  vmin=0, vmax=max(float(np.max(rh)), 1e-12))
        label = fig.suptitle("")
        def update(i):
            for p, s in zip(patches, mh[i]):
                p.center = s[:2]
            mesh.set_array(rh[i].ravel())
            label.set_text(f"{key}, t={times[i]:.2f}")
            return [*patches, mesh, label]
        anim = FuncAnimation(fig, update, frames=len(times), interval=120)
        anim.save(out/"comparison.gif", writer=PillowWriter(fps=8), dpi=80)
        plt.close(fig)


def run_one(key, args):
    geometry = build_geometry(key)
    goal = GOALS[key]
    robots, walls, contacts = make_mechanical_setup(geometry)
    fields, grid, domain, params = make_continuum_setup(
        geometry, args.grid_nx, args.grid_ny)
    solid = domain.solid_mask
    times = [0.]
    mh = [[np.array([*r.position, r.theta]) for r in robots]]
    rh = [fields.rho.copy()]
    mr = [metrics_mechanical(robots, goal)]
    cr = [metrics_continuum(fields, grid, solid, goal)]
    n = int(np.ceil(args.final_time/args.sample_interval))
    for j in range(n):
        interval = min(args.sample_interval, args.final_time-j*args.sample_interval)
        steps = int(np.ceil(interval/args.mechanical_dt))
        dt = interval/steps
        for _ in range(steps):
            step_robots(robots, dt, walls=walls, contact_parameters=contacts)
        fields = integrate(fields, grid, params, interval, 1, domain=domain)
        times.append(min((j+1)*args.sample_interval, args.final_time))
        mh.append([np.array([*r.position, r.theta]) for r in robots])
        rh.append(fields.rho.copy())
        mr.append(metrics_mechanical(robots, goal))
        cr.append(metrics_continuum(fields, grid, solid, goal))
    save_results(Path(args.output_dir)/key, key, geometry, np.asarray(times),
                 np.asarray(mh), np.asarray(rh), mr, cr, grid, goal, not args.no_gif)
    print(f"{key}: mechanical goal fraction={mr[-1]['goal_fraction']:.3f}; "
          f"Toner-Tu goal fraction={cr[-1]['goal_fraction']:.3f}; "
          f"mass={cr[-1]['mass']:.6g}")
    return {"maze": key, "mechanical_goal_fraction": mr[-1]["goal_fraction"],
            "toner_tu_goal_fraction": cr[-1]["goal_fraction"],
            "toner_tu_final_mass": cr[-1]["mass"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", default=",".join(MAZE_VARIANTS))
    p.add_argument("--output-dir", default="results/maze_simulations")
    p.add_argument("--final-time", type=float, default=8.)
    p.add_argument("--mechanical-dt", type=float, default=0.001)
    p.add_argument("--sample-interval", type=float, default=0.1)
    p.add_argument("--grid-nx", type=int, default=180)
    p.add_argument("--grid-ny", type=int, default=150)
    p.add_argument("--no-gif", action="store_true")
    args = p.parse_args()
    if min(args.final_time, args.mechanical_dt, args.sample_interval) <= 0:
        p.error("time parameters must be positive")
    keys = [k.strip() for k in args.variants.split(",") if k.strip()]
    unknown = sorted(set(keys)-set(MAZE_VARIANTS))
    if not keys or unknown:
        p.error(f"invalid or empty variant list; unknown keys: {unknown}")
    save_previews(Path(args.output_dir)/"geometry")
    rows = [run_one(k, args) for k in keys]
    with (Path(args.output_dir)/"summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
