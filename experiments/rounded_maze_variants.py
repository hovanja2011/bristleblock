"""A small catalogue of rounded maze geometries for bristlebot experiments.

All lengths are expressed in robot radii.  Each wall is represented by a
RoundedSegment with a cap/rounding radius of 2R.  The segment union forms the
solid maze walls; the open left side is the entrance where applicable.

This module defines geometry only.  It deliberately does not choose robot
initial conditions or dynamics, so the same layouts can later be used by
mechanical and continuum experiments.
"""
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mazes import MazeGeometry, RoundedSegment


ROBOT_RADIUS = 1.0
CORNER_RADIUS = 2.0 * ROBOT_RADIUS
DOMAIN_WIDTH = 60.0 * ROBOT_RADIUS
DOMAIN_HEIGHT = 50.0 * ROBOT_RADIUS


@dataclass(frozen=True)
class MazeVariant:
    """One maze made from rounded wall-centreline segments."""

    name: str
    description: str
    segments: tuple[tuple[tuple[float, float], tuple[float, float]], ...]


# Coordinates are wall centrelines.  Every segment receives the same 2R
# rounding radius.  Layouts share a common domain for easy comparison.
MAZE_VARIANTS = {
    "straight": MazeVariant(
        name="Straight corridor",
        description="A straight dead-end corridor; baseline without turns.",
        segments=(
            ((6, 12), (52, 12)),
            ((6, 26), (52, 26)),
            ((52, 12), (52, 26)),
        ),
    ),
    "l_turn": MazeVariant(
        name="L-turn",
        description="One 90-degree turn followed by a short dead-end leg.",
        segments=(
            ((6, 12), (38, 12)),
            ((6, 26), (32, 26)),
            ((38, 12), (38, 32)),
            ((32, 26), (32, 32)),
            ((32, 32), (38, 32)),
        ),
    ),
    "s_bend": MazeVariant(
        name="S-bend",
        description="Two opposite 90-degree turns; no branching.",
        segments=(
            ((6, 12), (28, 12)),
            ((6, 26), (22, 26)),
            ((28, 12), (28, 34)),
            ((22, 26), (22, 40)),
            ((22, 40), (44, 40)),
            ((28, 34), (44, 34)),
            ((44, 34), (44, 40)),
        ),
    ),
    "u_turn": MazeVariant(
        name="U-turn",
        description="A U-shaped passage with a return leg and closed end.",
        segments=(
            ((6, 12), (42, 12)),
            ((6, 26), (42, 26)),
            ((42, 12), (42, 18)),
            ((42, 26), (42, 32)),
            ((42, 18), (30, 18)),
            ((42, 32), (30, 32)),
            ((30, 18), (30, 32)),
        ),
    ),
    "t_junction": MazeVariant(
        name="T-junction",
        description="A main corridor with a side branch; both ends are closed.",
        segments=(
            ((6, 12), (52, 12)),
            ((6, 26), (52, 26)),
            ((52, 12), (52, 26)),
            ((28, 26), (28, 40)),
            ((38, 26), (38, 40)),
            ((28, 40), (38, 40)),
        ),
    ),
}


def build_geometry(variant: str | MazeVariant) -> MazeGeometry:
    """Build a MazeGeometry; every wall segment has rounding radius 2R."""
    layout = MAZE_VARIANTS[variant] if isinstance(variant, str) else variant
    obstacles = tuple(
        RoundedSegment(start, end, CORNER_RADIUS)
        for start, end in layout.segments
    )
    return MazeGeometry(DOMAIN_WIDTH, DOMAIN_HEIGHT, obstacles=obstacles)


def save_previews(output_dir: str | Path = "results/maze_variants",
                  nx: int = 360, ny: int = 300) -> None:
    """Save one solid-mask preview per maze variant."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    for key, layout in MAZE_VARIANTS.items():
        geometry = build_geometry(key)
        grid = geometry.grid(nx, ny)
        solid = geometry.solid_mask(grid)
        x, y = grid.coordinates()

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.pcolormesh(x, y, solid.astype(float), shading="nearest",
                      cmap="Greys", vmin=0, vmax=1)
        ax.set_title(f"{layout.name} (rounding radius = 2R)")
        ax.set_xlabel("x / robot radii")
        ax.set_ylabel("y / robot radii")
        ax.set_aspect("equal")
        ax.set_xlim(0, DOMAIN_WIDTH)
        ax.set_ylim(0, DOMAIN_HEIGHT)
        fig.tight_layout()
        path = output / f"{key}.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        print(f"Saved {path}")


if __name__ == "__main__":
    save_previews()
