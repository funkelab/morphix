"""Real spherical harmonics to describe star-shaped cell morphologies.

A cell morphology is the radial function

    r(u) = sum_{l=0}^{L} sum_{m=-l}^{l} c_lm Y_lm(u)

that gives the distance of the cell surface from the cell position in the
(unit) direction `u`. The `Y_lm` are orthonormal real spherical harmonics, the
coefficients `c_lm` are stored in a flat array of size `(L + 1)**2` at index
`l**2 + l + m`.

Coefficients are expressed in the world frame, i.e., there is no separate cell
orientation: rotating a cell changes its coefficients.
"""

from functools import cache
from math import factorial, pi, sqrt

import jax
import jax.numpy as jnp
import numpy as np

Y_00 = 1.0 / sqrt(4.0 * pi)
"""Value of the constant harmonic `Y_00`."""


def num_coefficients(degree: int) -> int:
    """The number of coefficients for harmonics up to (including) `degree`."""
    return (degree + 1) ** 2


def degree_of(morphology) -> int:
    """The maximal degree `L` of an array of coefficients."""
    n = morphology.shape[-1]
    degree = round(sqrt(n)) - 1
    if num_coefficients(degree) != n:
        raise ValueError(
            f"{n} is not a valid number of spherical harmonics coefficients"
        )
    return degree


def _real_sph_harm_list(xp, directions, degree: int) -> list:
    """Evaluate all real spherical harmonics, using array module `xp`.

    Returns a list with one array (of the shape of `directions` without the
    last dimension) per harmonic.

    The harmonics are evaluated as polynomials in the cartesian coordinates
    of `directions`, which avoids singularities at the poles and keeps them
    differentiable everywhere.
    """
    x = directions[..., 0]
    y = directions[..., 1]
    z = directions[..., 2]

    # real and imaginary part of (x + iy)^m
    cos_m = [xp.ones_like(x)]
    sin_m = [xp.zeros_like(x)]
    for _ in range(degree):
        c, s = cos_m[-1], sin_m[-1]
        cos_m.append(c * x - s * y)
        sin_m.append(c * y + s * x)

    # q[(l, m)] = P_l^m(z) / sin(theta)^m (without Condon-Shortley phase)
    q = {}
    for m in range(degree + 1):
        double_factorial = 1.0
        for k in range(1, 2 * m, 2):
            double_factorial *= k
        q[(m, m)] = double_factorial * xp.ones_like(z)
        if m + 1 <= degree:
            q[(m + 1, m)] = (2 * m + 1) * z * q[(m, m)]
        for ell in range(m + 2, degree + 1):
            q[(ell, m)] = (
                (2 * ell - 1) * z * q[(ell - 1, m)] - (ell + m - 1) * q[(ell - 2, m)]
            ) / (ell - m)

    harmonics = []
    for ell in range(degree + 1):
        for m in range(-ell, ell + 1):
            am = abs(m)
            norm = sqrt(
                (2 * ell + 1) / (4.0 * pi) * factorial(ell - am) / factorial(ell + am)
            )
            if m == 0:
                harmonics.append(norm * q[(ell, 0)])
            elif m > 0:
                harmonics.append(sqrt(2.0) * norm * q[(ell, am)] * cos_m[am])
            else:
                harmonics.append(sqrt(2.0) * norm * q[(ell, am)] * sin_m[am])

    return harmonics


def _real_sph_harm(xp, directions, degree: int):
    """Evaluate all real spherical harmonics, stacked along the last axis."""
    return xp.stack(_real_sph_harm_list(xp, directions, degree), axis=-1)


def real_sph_harm(directions: jax.Array, degree: int) -> jax.Array:
    """Evaluate all real spherical harmonics up to `degree`.

    Args:
        directions:

            Array of shape `(..., 3)` of unit vectors.

        degree:

            The maximal degree `L`.

    Returns:
        Array of shape `(..., (L + 1)**2)`.
    """
    return _real_sph_harm(jnp, directions, degree)


@cache
def degrees(degree: int) -> np.ndarray:
    """The degree `l` of each coefficient, as a float array."""
    return np.array(
        [ell for ell in range(degree + 1) for _ in range(2 * ell + 1)], dtype=np.float32
    )


@cache
def parities(degree: int) -> np.ndarray:
    """The parity `(-1)^l` of each harmonic, i.e., `Y_lm(-u) = (-1)^l Y_lm(u)`."""
    return (1.0 - 2.0 * (degrees(degree) % 2)).astype(np.float32)


@cache
def quadrature(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quadrature rule on the sphere for morphologies of the given degree.

    The rule (Gauss-Legendre in `z`, equidistant in the azimuth) integrates
    polynomials up to degree `3 * degree` exactly, which is what is needed to
    compute the volume of a morphology.

    Returns:
        A tuple `(directions, weights, harmonics)` of numpy arrays with shapes
        `(k, 3)`, `(k,)`, and `(k, (degree + 1)**2)`.
    """
    max_poly_degree = 3 * degree
    num_z = max_poly_degree // 2 + 1
    num_phi = max_poly_degree + 1

    z, weights_z = np.polynomial.legendre.leggauss(num_z)
    phi = np.arange(num_phi) * (2.0 * np.pi / num_phi)

    z, phi = np.meshgrid(z, phi, indexing="ij")
    rho = np.sqrt(1.0 - z**2)
    directions = np.stack((rho * np.cos(phi), rho * np.sin(phi), z), axis=-1)
    directions = directions.reshape(-1, 3)
    weights = np.repeat(weights_z * (2.0 * np.pi / num_phi), num_phi)
    harmonics = _real_sph_harm(np, directions, degree)

    return (
        directions.astype(np.float32),
        weights.astype(np.float32),
        harmonics.astype(np.float32),
    )


@cache
def surface_samples(degree: int, num_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Evenly distributed directions (a Fibonacci lattice) and their harmonics.

    Returns:
        A tuple `(directions, harmonics)` of numpy arrays with shapes
        `(num_samples, 3)` and `(num_samples, (degree + 1)**2)`.
    """
    k = np.arange(num_samples) + 0.5
    z = 1.0 - 2.0 * k / num_samples
    phi = k * (np.pi * (3.0 - np.sqrt(5.0)))
    rho = np.sqrt(1.0 - z**2)
    directions = np.stack((rho * np.cos(phi), rho * np.sin(phi), z), axis=-1)
    harmonics = _real_sph_harm(np, directions, degree)
    return directions.astype(np.float32), harmonics.astype(np.float32)


def sphere(radius, degree: int) -> jax.Array:
    """Coefficients of spheres with the given radii.

    Args:
        radius:

            Array of shape `(...)`.

        degree:

            The maximal degree `L` of the returned coefficients.

    Returns:
        Array of shape `(..., (L + 1)**2)`.
    """
    radius = jnp.asarray(radius, dtype=jnp.float32)
    unit = np.zeros((num_coefficients(degree),), dtype=np.float32)
    unit[0] = 1.0 / Y_00
    return radius[..., None] * unit


def mean_radius(morphology: jax.Array) -> jax.Array:
    """The radius of a morphology, averaged over all directions."""
    return morphology[..., 0] * Y_00


def radial_extent(morphology: jax.Array, directions: jax.Array) -> jax.Array:
    """Distance `r(u)` of the surface from the center in direction `u`.

    `morphology` (shape `(..., n)`) and `directions` (shape `(..., 3)`) are
    matched one-to-one (with broadcasting of leading dimensions).
    """
    harmonics = _real_sph_harm_list(jnp, directions, degree_of(morphology))
    # accumulate term by term instead of stacking all harmonics, which needs
    # much less memory (and time) for many directions
    extent = morphology[..., 0] * harmonics[0]
    for index in range(1, len(harmonics)):
        extent = extent + morphology[..., index] * harmonics[index]
    return extent


def volume(morphology: jax.Array) -> jax.Array:
    """The volume enclosed by a morphology.

    Computes `1/3 * int r(u)^3 du` with a quadrature rule that is exact for the
    degree of the morphology.
    """
    _, weights, harmonics = quadrature(degree_of(morphology))
    radii = morphology @ harmonics.T
    return (radii**3 * weights).sum(-1) / 3.0


def with_volume(morphology: jax.Array, target_volume: jax.Array) -> jax.Array:
    """Uniformly scale a morphology to have the given volume."""
    scale = jnp.cbrt(target_volume / volume(morphology))
    return morphology * scale[..., None]


def deformation(morphology: jax.Array) -> jax.Array:
    """The relative root-mean-square deviation of a morphology from a sphere.

    This is the norm of the anisotropic coefficients (`l >= 1`) divided by the
    isotropic one, i.e., `sqrt(<(r(u) - r_mean)^2>) / r_mean`.
    """
    return jnp.sqrt((morphology[..., 1:] ** 2).sum(-1)) / morphology[..., 0]
