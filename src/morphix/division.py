"""Morphologies of the daughters of a dividing cell."""

from functools import cache
from math import pi, sqrt

import jax
import jax.numpy as jnp
import numpy as np

from . import harmonics

# sum_m c_1m Y_1m(u) = Y_1 * (c_11, c_1-1, c_10) . u
Y_1 = sqrt(3.0 / (4.0 * pi))

# The center of a daughter is placed at this multiple of the distance of the
# centroid of its part of the mother from the mother's center (for a sphere,
# this is where the coefficients of degree 1 of the daughter vanish).
CENTER_OFFSET = 1.12

# How much of the remaining coefficients of degree 1 to turn into a shift of
# the center (the surface of a daughter is not smooth, a full step would
# overshoot).
CENTER_CORRECTION = 0.5

# Number of fixed-point iterations to find the surface of the mother as seen
# from the center of a daughter.
NUM_ITERATIONS = 2


@cache
def _directions(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Directions and weights to project a radial function onto harmonics.

    Returns:
        A tuple `(directions, projection)` of numpy arrays with shapes `(k,
        3)` and `(k, (degree + 1)**2)`, such that `radii @ projection` are the
        coefficients of a function with values `radii` in `directions`.
    """
    # (the surfaces of daughters are not band-limited, at least as many
    # directions as for degree 4 are used)
    directions, weights, _ = harmonics.quadrature(max(degree, 4))
    values = harmonics._real_sph_harm(np, directions, degree)
    return directions, (values * weights[:, None]).astype(np.float32)


def _part_extent(morphology, center, normal, plane_offset, side, directions):
    """Radial extent of one part of a cell cut by a plane, around `center`.

    The part is the one on the `side` (+1 or -1) of the plane with the given
    `normal` and `plane_offset` (along the normal, relative to the position
    of the cell). `center` is a point in this part, relative to the position
    of the cell.
    """
    # distance to the surface of the cell: |center + t * w| = r(direction of
    # center + t * w), solved for t with a fixed-point iteration on the
    # right-hand side (which converges quickly for mild deformations)
    b = directions @ center
    cc = center @ center
    radius = harmonics.mean_radius(morphology) * jnp.ones_like(b)
    for _ in range(NUM_ITERATIONS):
        t = -b + jnp.sqrt(jnp.maximum(b * b - cc + radius * radius, 1e-12))
        points = center + t[:, None] * directions
        points = points / jnp.clip(
            jnp.linalg.norm(points, axis=-1, keepdims=True), min=1e-10
        )
        radius = harmonics.radial_extent(morphology, points)
    to_surface = -b + jnp.sqrt(jnp.maximum(b * b - cc + radius * radius, 1e-12))

    # distance to the plane
    towards_plane = -side * (directions @ normal)
    distance = side * (center @ normal - plane_offset)
    to_plane = jnp.where(
        towards_plane > 1e-6, distance / jnp.maximum(towards_plane, 1e-6), jnp.inf
    )

    return jnp.minimum(to_surface, to_plane)


def divide_morphology(morphology: jax.Array, normal: jax.Array, volume_ratio):
    """Divide a cell into two daughters that together fill its place.

    The cell is cut by a plane with the given `normal`. The morphology of
    each daughter is the radial extent of its part of the cell around a
    center inside this part, projected onto the spherical harmonics (the
    flat face between the daughters and the edge around it are therefore
    rounded). The volumes of the daughters add up to the volume of the cell
    exactly.

    Args:
        morphology:

            Array of shape `((L + 1)**2,)`, the coefficients of the cell.

        normal:

            Array of shape `(3,)`, the unit normal of the division plane.

        volume_ratio:

            The fraction of the volume of the cell that the first daughter
            (the one in the direction of `normal`) gets.

    Returns:
        A tuple `(morphology_a, offset_a, morphology_b, offset_b)` with the
        coefficients of the daughters and their positions relative to the
        position of the cell.
    """
    degree = harmonics.degree_of(morphology)
    directions, projection = _directions(degree)
    radius = harmonics.mean_radius(morphology)
    volume = harmonics.volume(morphology)

    # the position of the plane and the centroids of both parts are the ones
    # of a sphere with the same mean radius (differences in volume are
    # corrected below)
    # (fraction of a sphere above height h * radius: (2 - 3h + h^3) / 4)
    h = 2.0 * jnp.cos((2.0 * jnp.pi - jnp.arccos(2.0 * volume_ratio - 1.0)) / 3.0)
    plane_offset = h * radius

    daughters = []
    for side, fraction in ((1.0, volume_ratio), (-1.0, 1.0 - volume_ratio)):
        # centroid of a spherical cap
        height = radius * (1.0 - side * h)
        centroid = 3.0 * (2.0 * radius - height) ** 2 / (4.0 * (3.0 * radius - height))
        center = side * CENTER_OFFSET * centroid * normal

        extent = _part_extent(
            morphology, center, normal, plane_offset, side, directions
        )
        daughter = extent @ projection

        if degree >= 1:
            # coefficients of degree 1 are kept at zero, to first order they
            # are a shift of the center
            shift = Y_1 * jnp.stack([daughter[3], daughter[1], daughter[2]])
            center = center + CENTER_CORRECTION * shift
            daughter = daughter.at[1:4].set(0.0)

        daughter = harmonics.with_volume(daughter, fraction * volume)
        daughters.append((daughter, center))

    (morphology_a, offset_a), (morphology_b, offset_b) = daughters
    return morphology_a, offset_a, morphology_b, offset_b
