"""Common thin-wall, filleted maze geometries for both physical models."""
from dataclasses import dataclass
from pathlib import Path
import matplotlib.pyplot as plt
from mazes import MazeGeometry, ThinWallPolyline

ROBOT_RADIUS = 1.0
ROBOT_DIAMETER = 2.0 * ROBOT_RADIUS
CORNER_RADIUS = ROBOT_DIAMETER
MIN_CLEARANCE = 5.0 * ROBOT_DIAMETER
DOMAIN_WIDTH, DOMAIN_HEIGHT = 60.0, 50.0

@dataclass(frozen=True)
class MazeVariant:
    name: str
    description: str
    paths: tuple

MAZE_VARIANTS = {
    "straight": MazeVariant("Straight corridor", "Straight dead-end corridor.", (
        ((6, 12), (52, 12), (52, 26), (6, 26)),
    )),
    "l_turn": MazeVariant("L-turn", "One rounded right-angle turn.", (
        ((6, 12), (38, 12), (38, 40)),
        ((6, 26), (24, 26), (24, 40)),
    )),
    "s_bend": MazeVariant("S-bend", "Two opposite rounded turns.", (
        ((6, 12), (28, 12), (28, 34), (44, 34)),
        ((6, 26), (14, 26), (14, 48), (44, 48)),
    )),
    "u_turn": MazeVariant("U-turn", "A U-shaped return passage.", (
        ((6, 12), (44, 12), (44, 18), (28, 18),
         (28, 32), (44, 32), (44, 40), (6, 40)),
    )),
    "t_junction": MazeVariant("T-junction", "Main corridor with a side branch.", (
        ((6, 12), (52, 12), (52, 26), (38, 26), (38, 40)),
        ((6, 26), (24, 26), (24, 40)),
    )),
}

def build_geometry(variant):
    layout = MAZE_VARIANTS[variant] if isinstance(variant, str) else variant
    return MazeGeometry(DOMAIN_WIDTH, DOMAIN_HEIGHT, obstacles=tuple(
        ThinWallPolyline(path, CORNER_RADIUS) for path in layout.paths
    ))

def mechanical_wall_segments(geometry):
    """Approximate analytic curves by zero-thickness contact line segments."""
    from bristlebots.geometry import Wall
    return [Wall(a, b) for wall in geometry.obstacles
            if isinstance(wall, ThinWallPolyline)
            for a, b in zip(wall.sampled_points[:-1], wall.sampled_points[1:])]

def save_previews(output_dir="results/maze_variants", nx=360, ny=300):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for key, layout in MAZE_VARIANTS.items():
        geometry = build_geometry(key)
        grid = geometry.grid(nx, ny)
        mask = geometry.solid_mask(grid)
        x, y = grid.coordinates()
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.pcolormesh(x, y, mask.astype(float), shading="nearest", cmap="Greys", vmin=0, vmax=1)
        for wall in geometry.obstacles:
            p = wall.sampled_points
            ax.plot(p[:, 0], p[:, 1], color="black", linewidth=1.2)
        ax.set(title=f"{layout.name}: thin walls, fillet radius = D",
               xlabel="x / robot radii", ylabel="y / robot radii",
               aspect="equal", xlim=(0, DOMAIN_WIDTH), ylim=(0, DOMAIN_HEIGHT))
        fig.tight_layout()
        fig.savefig(output/f"{key}.png", dpi=160)
        plt.close(fig)

if __name__ == "__main__":
    save_previews()
