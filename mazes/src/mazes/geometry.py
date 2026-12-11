"""Analytic geometry for thin, filleted maze walls and solid obstacles."""
from dataclasses import dataclass
import numpy as np
from toner_tu.fields import Grid


def _point(value, name):
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError(f"{name} must be a finite 2D point.")
    return tuple(float(v) for v in point)


def fillet_polyline(points, radius, max_chord_error=0.02):
    """Return points on a polyline whose turns are replaced by tangent arcs.

    The returned polyline approximates circular fillets of the requested
    radius. Straight portions remain zero-thickness centre lines. The maximum
    sagitta of each arc chord is bounded by max_chord_error.
    """
    pts = np.asarray([_point(p, "polyline point") for p in points], dtype=float)
    if pts.ndim != 2 or len(pts) < 2:
        raise ValueError("A wall path needs at least two distinct points.")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("corner radius must be finite and positive.")
    if not np.isfinite(max_chord_error) or max_chord_error <= 0:
        raise ValueError("max_chord_error must be finite and positive.")
    if np.any(np.linalg.norm(np.diff(pts, axis=0), axis=1) <= 0):
        raise ValueError("Consecutive wall-path points must differ.")

    result = [pts[0]]
    for i in range(1, len(pts)-1):
        a, b, c = pts[i-1], pts[i], pts[i+1]
        d1, d2 = (b-a)/np.linalg.norm(b-a), (c-b)/np.linalg.norm(c-b)
        turn = float(np.arctan2(np.cross(d1, d2), np.dot(d1, d2)))
        if abs(turn) < 1e-10:
            result.append(b)
            continue
        if abs(abs(turn)-np.pi) < 1e-8:
            raise ValueError("A 180-degree reversal cannot be filleted.")
        tangent = radius*np.tan(abs(turn)/2)
        if tangent >= min(np.linalg.norm(b-a), np.linalg.norm(c-b)):
            raise ValueError("Segments are too short for the requested corner radius.")
        start, end = b-tangent*d1, b+tangent*d2
        left = np.array([-d1[1], d1[0]])
        center = start + np.sign(turn)*radius*left
        a0 = np.arctan2(start[1]-center[1], start[0]-center[0])
        count = max(2, int(np.ceil(abs(turn)/(
            2*np.arccos(max(-1.0, 1.0-max_chord_error/radius))
        ))))
        angles = a0 + np.linspace(0.0, turn, count+1)
        arc = center + radius*np.column_stack((np.cos(angles), np.sin(angles)))
        result.extend(arc)
    result.append(pts[-1])
    return np.asarray(result)


@dataclass(frozen=True)
class CircleObstacle:
    """Circular solid obstacle described by centre and radius."""
    center: tuple[float, float]
    radius: float
    def __post_init__(self):
        object.__setattr__(self, "center", _point(self.center, "center"))
        if not np.isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError("Obstacle radius must be finite and positive.")
    def signed_distance(self, x, y):
        return np.hypot(x-self.center[0], y-self.center[1])-self.radius


@dataclass(frozen=True)
class ThinWallPolyline:
    """Zero-thickness wall centreline with circularly filleted turns.

    corner_radius is the radius of curvature at turns, NOT wall thickness.
    The line is rasterized to a grid-dependent band only when constructing a
    Cartesian continuum mask; the physical geometry remains a curve.
    """
    points: tuple
    corner_radius: float
    max_chord_error: float = 0.02
    def __post_init__(self):
        raw = tuple(_point(p, "wall point") for p in self.points)
        sampled = fillet_polyline(raw, self.corner_radius, self.max_chord_error)
        object.__setattr__(self, "points", raw)
        object.__setattr__(self, "sampled_points", sampled)
    def signed_distance(self, x, y):
        distances = []
        for a, b in zip(self.sampled_points[:-1], self.sampled_points[1:]):
            dx, dy = b-a
            t = np.clip(((x-a[0])*dx+(y-a[1])*dy)/(dx*dx+dy*dy), 0.0, 1.0)
            distances.append(np.hypot(x-(a[0]+t*dx), y-(a[1]+t*dy)))
        return np.minimum.reduce(distances)


@dataclass(frozen=True)
class RoundedSegment:
    """Legacy finite-thickness capsule obstacle; not a thin maze wall."""
    start: tuple[float, float]
    end: tuple[float, float]
    radius: float
    def __post_init__(self):
        object.__setattr__(self, "start", _point(self.start, "start"))
        object.__setattr__(self, "end", _point(self.end, "end"))
        if not np.isfinite(self.radius) or self.radius <= 0.0:
            raise ValueError("Capsule radius must be finite and positive.")
        if np.linalg.norm(np.asarray(self.end)-np.asarray(self.start)) <= 0.0:
            raise ValueError("RoundedSegment endpoints must be distinct.")
    def signed_distance(self, x, y):
        a, b = np.asarray(self.start), np.asarray(self.end)
        d = b-a
        t = np.clip(((x-a[0])*d[0]+(y-a[1])*d[1])/np.dot(d,d), 0.0, 1.0)
        return np.hypot(x-(a[0]+t*d[0]), y-(a[1]+t*d[1]))-self.radius


@dataclass(frozen=True)
class RoundedPolyline:
    """Legacy thickened polyline obstacle; not a thin maze wall."""
    points: tuple
    radius: float
    def __post_init__(self):
        points = tuple(_point(p, "polyline point") for p in self.points)
        if len(points) < 2 or any(np.linalg.norm(np.asarray(b)-a) <= 0
                                  for a, b in zip(points[:-1], points[1:])):
            raise ValueError("RoundedPolyline requires distinct consecutive points.")
        if not np.isfinite(self.radius) or self.radius <= 0:
            raise ValueError("Capsule radius must be finite and positive.")
        object.__setattr__(self, "points", points)
    def signed_distance(self, x, y):
        ds = []
        for a, b in zip(self.points[:-1], self.points[1:]):
            a, b = np.asarray(a), np.asarray(b)
            d = b-a
            t = np.clip(((x-a[0])*d[0]+(y-a[1])*d[1])/np.dot(d,d), 0, 1)
            ds.append(np.hypot(x-(a[0]+t*d[0]), y-(a[1]+t*d[1])))
        return np.minimum.reduce(ds)-self.radius


@dataclass(frozen=True)
class MazeGeometry:
    """Rectangular container with analytic obstacles and thin wall curves."""
    width: float
    height: float
    obstacles: tuple = ()
    def __post_init__(self):
        dims = np.asarray([self.width, self.height], dtype=float)
        if not np.isfinite(dims).all() or np.any(dims <= 0):
            raise ValueError("Maze dimensions must be finite and positive.")
        object.__setattr__(self, "obstacles", tuple(self.obstacles))
        valid = (CircleObstacle, ThinWallPolyline, RoundedSegment, RoundedPolyline)
        if not all(isinstance(o, valid) for o in self.obstacles):
            raise TypeError("Unsupported obstacle geometry.")
    def grid(self, nx: int, ny: int) -> Grid:
        return Grid(nx=nx, ny=ny, lx=self.width, ly=self.height)
    def signed_distance(self, x, y):
        if not self.obstacles:
            return np.full_like(np.asarray(x, dtype=float), np.inf)
        return np.minimum.reduce([o.signed_distance(x, y) for o in self.obstacles])
    def solid_mask(self, grid: Grid):
        """Rasterize thin walls as a one-cell numerical band.

        This band is a discretization device, not physical wall thickness.
        Cell-centre samples within half a cell diagonal are marked solid.
        """
        x, y = grid.coordinates()
        distance = self.signed_distance(x, y)
        has_thin_wall = any(isinstance(o, ThinWallPolyline) for o in self.obstacles)
        tolerance = 0.5*np.hypot(grid.dx, grid.dy) if has_thin_wall else 0.0
        return distance <= tolerance
    def operators(self, grid: Grid):
        from mazes.operators import MazeDomainOperators
        return MazeDomainOperators(self, grid)
