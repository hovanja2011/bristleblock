import numpy as np
import pytest
from bristlebots.geometry import CapsuleWall


def test_capsule_wall_thickness_and_normal():
    wall = CapsuleWall((0.0, 0.0), (10.0, 0.0), 2.0)
    distance, normal, overlap = wall.contact_geometry((5.0, 2.5), 1.0)
    assert distance == pytest.approx(2.5)
    assert np.allclose(normal, (0.0, 1.0))
    assert overlap == pytest.approx(0.5)


def test_capsule_wall_round_end_cap():
    wall = CapsuleWall((0.0, 0.0), (10.0, 0.0), 2.0)
    distance, normal, overlap = wall.contact_geometry((-1.0, 0.0), 1.0)
    assert distance == pytest.approx(1.0)
    assert np.allclose(normal, (-1.0, 0.0))
    assert overlap == pytest.approx(2.0)


def test_capsule_wall_rejects_nonpositive_radius():
    with pytest.raises(ValueError):
        CapsuleWall((0.0, 0.0), (1.0, 0.0), 0.0)
