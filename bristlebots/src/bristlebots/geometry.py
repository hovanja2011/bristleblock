"""Geometric primitives used to represent fixed physical walls."""
import numpy as np


class Wall:
    """A finite, immobile line segment representing a zero-thickness wall."""
    def __init__(self, start, end):
        self.start = np.asarray(start, dtype=float)
        self.end = np.asarray(end, dtype=float)
        if (self.start.shape != (2,) or self.end.shape != (2,)
                or not np.all(np.isfinite(self.start))
                or not np.all(np.isfinite(self.end))):
            raise ValueError("Wall endpoints must be finite 2D vectors.")
        displacement = self.end - self.start
        self.length = float(np.linalg.norm(displacement))
        if not np.isfinite(self.length) or self.length <= 0.0:
            raise ValueError("Wall must have non-zero finite length.")
        self.direction = displacement / self.length

    def closest_point(self, point):
        point = np.asarray(point, dtype=float)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError("point must be a finite 2D vector.")
        projection = np.clip(np.dot(point - self.start, self.direction),
                             0.0, self.length)
        return self.start + projection * self.direction

    def contact_geometry(self, position, radius):
        position = np.asarray(position, dtype=float)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError("position must be a finite 2D vector.")
        if not np.isfinite(radius) or radius <= 0.0:
            raise ValueError("radius must be finite and positive.")
        displacement = position - self.closest_point(position)
        distance = float(np.linalg.norm(displacement))
        normal = (displacement / distance if distance > 1e-12
                  else np.array([-self.direction[1], self.direction[0]]))
        return distance, normal, max(radius - distance, 0.0)


class CapsuleWall(Wall):
    """Segment thickened by a disk of radius wall_radius (a capsule)."""
    def __init__(self, start, end, wall_radius):
        super().__init__(start, end)
        if not np.isfinite(wall_radius) or wall_radius <= 0.0:
            raise ValueError("wall_radius must be finite and positive.")
        self.wall_radius = float(wall_radius)

    def contact_geometry(self, position, radius):
        distance, normal, _ = super().contact_geometry(position, radius)
        return distance, normal, max(radius + self.wall_radius - distance, 0.0)
