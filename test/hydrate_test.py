import numpy as np
import pytest

from meeko import Hydrate


# water with the oxygen at the origin and one hydrogen along the x axis, which is what
# Hydrate.orient_water expects
WATER = [[0.0, 0.0, 0.0], [0.9572, 0.0, 0.0], [-0.2399, 0.9266, 0.0]]

# the directions in which the water is turned, from the x axis to the opposite direction
ANCHOR_DIRECTIONS = [
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (-0.5, 0.8, 0.3),
    (-1.0, 0.3, 0.0),
    (-1.0, -0.05, 0.05),
    (-1.0, 0.0, 0.0),
]


def orient(anchor_direction, anchor_is_donor, distance=3.0, target=(5.0, -2.0, 1.0)):
    """orient a water at target, with the anchor at distance along anchor_direction"""
    target = np.array(target, dtype=float)
    direction = np.array(anchor_direction, dtype=float)
    direction /= np.sqrt(np.dot(direction, direction))
    coords = [list(xyz) for xyz in WATER]
    Hydrate.orient_water(coords, target, target + distance * direction, anchor_is_donor)
    return np.array(coords), direction


def rotation_from_coords(coords):
    """the rotation that was applied to the water, from its oxygen and hydrogens"""
    before, after = [], []
    for xyz in (WATER, coords - coords[0]):
        u = np.array(xyz[1], dtype=float)
        u /= np.sqrt(np.dot(u, u))
        w = np.cross(u, xyz[2])
        w /= np.sqrt(np.dot(w, w))
        before.append(np.array([u, np.cross(w, u), w]).T) if len(before) == 0 else after.append(
            np.array([u, np.cross(w, u), w]).T
        )
    return after[0] @ before[0].T


def hydrogen_bond_axis(anchor_is_donor):
    """the direction that orient_water points at the anchor, in the frame of WATER"""
    if not anchor_is_donor:
        return np.array([1.0, 0.0, 0.0])
    ang_hoh = np.radians(104.52)
    ang_lp = np.radians(109.5)
    return np.array(
        [
            np.cos(np.pi - ang_hoh / 2) * np.cos(ang_lp / 2),
            -np.sin(np.pi - ang_hoh / 2) * np.cos(ang_lp / 2),
            np.sin(ang_lp / 2),
        ]
    )


@pytest.mark.parametrize("anchor_direction", ANCHOR_DIRECTIONS)
@pytest.mark.parametrize("anchor_is_donor", [False, True])
def test_orient_water_points_at_the_anchor(anchor_direction, anchor_is_donor):
    coords, direction = orient(anchor_direction, anchor_is_donor)
    rotated_axis = rotation_from_coords(coords) @ hydrogen_bond_axis(anchor_is_donor)
    assert np.dot(rotated_axis, direction) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("anchor_direction", ANCHOR_DIRECTIONS)
@pytest.mark.parametrize("anchor_is_donor", [False, True])
def test_orient_water_keeps_the_water_rigid(anchor_direction, anchor_is_donor):
    coords, _ = orient(anchor_direction, anchor_is_donor, target=(5.0, -2.0, 1.0))
    assert coords[0] == pytest.approx([5.0, -2.0, 1.0])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        expected = np.linalg.norm(np.array(WATER[i]) - np.array(WATER[j]))
        assert np.linalg.norm(coords[i] - coords[j]) == pytest.approx(expected)
