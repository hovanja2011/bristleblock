"""Geometric primitives used to represent fixed, zero-thickness walls."""
import numpy as np

class Wall:
    """A finite, immobile, zero-thickness line segment."""
    def __init__(self, start, end):
        self.start = np.asarray(start, dtype=float)
        self.end = np.asarray(end, dtype=float)
        if (self.start.shape != (2,) or self.end.shape != (2,)
                or not np.all(np.isfinite(self.start))
                or not np.all(np.isfinite(self.end))):
            raise ValueError("Wall endpoints must be finite 2D vectors.")
        displacement = self.end-self.start
        self.length = float(np.linalg.norm(displacement))
        if not np.isfinite(self.length) or self.length <= 0:
            raise ValueError("Wall must have non-zero finite length.")
        self.direction = displacement/self.length

    def closest_point(self, point):
        point = np.asarray(point, dtype=float)
        if point.shape != (2,) or not np.all(np.isfinite(point)):
            raise ValueError("point must be a finite 2D vector.")
        projection = np.clip(np.dot(point-self.start, self.direction), 0.0, self.length)
        return self.start+projection*self.direction

    def contact_geometry(self, position, radius):
        position = np.asarray(position, dtype=float)
        if position.shape != (2,) or not np.all(np.isfinite(position)):
            raise ValueError("position must be a finite 2D vector.")
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be finite and positive.")
        displacement = position-self.closest_point(position)
        distance = float(np.linalg.norm(displacement))
        normal = (displacement/distance if distance > 1e-12
                  else np.array([-self.direction[1], self.direction[0]]))
        return distance, normal, max(radius-distance, 0.0)
