import jax
import jax.numpy as jnp
import numpy as np
import pytest
from morphix import harmonics
from scipy.special import sph_harm_y


def random_directions(n, seed=0):
    d = np.random.default_rng(seed).normal(size=(n, 3))
    return (d / np.linalg.norm(d, axis=-1, keepdims=True)).astype(np.float32)


@pytest.mark.parametrize("degree", [0, 1, 2, 4, 6])
def test_orthonormal(degree):
    # the product of two harmonics is a polynomial of degree 2L <= 3L
    _, weights, basis = harmonics.quadrature(degree)
    gram = (basis * weights[:, None]).T @ basis
    np.testing.assert_allclose(gram, np.eye(gram.shape[0]), atol=1e-5)


def test_matches_scipy():
    degree = 5
    u = random_directions(50)
    theta = np.arccos(u[:, 2])
    phi = np.arctan2(u[:, 1], u[:, 0])
    ours = np.array(harmonics.real_sph_harm(jnp.array(u), degree))
    for ell in range(degree + 1):
        for m in range(-ell, ell + 1):
            y = sph_harm_y(ell, abs(m), theta, phi)
            # scipy includes the Condon-Shortley phase, we do not
            if m == 0:
                expected = y.real
            elif m > 0:
                expected = np.sqrt(2) * (-1) ** m * y.real
            else:
                expected = np.sqrt(2) * (-1) ** m * y.imag
            np.testing.assert_allclose(
                ours[:, ell * ell + ell + m],
                expected,
                atol=2e-5,
                err_msg=f"{ell=}, {m=}",
            )


def test_parity():
    degree = 4
    u = jnp.array(random_directions(20))
    np.testing.assert_allclose(
        harmonics.real_sph_harm(-u, degree),
        harmonics.real_sph_harm(u, degree) * harmonics.parities(degree),
        atol=1e-6,
    )


def test_sphere():
    radius = jnp.array([0.5, 1.0, 2.0])
    morphology = harmonics.sphere(radius, 4)
    u = jnp.array(random_directions(3))
    np.testing.assert_allclose(harmonics.mean_radius(morphology), radius, rtol=1e-6)
    np.testing.assert_allclose(
        harmonics.radial_extent(morphology, u), radius, rtol=1e-6
    )
    np.testing.assert_allclose(
        harmonics.volume(morphology), 4.0 / 3 * np.pi * radius**3, rtol=1e-5
    )


def test_ellipsoid_volume():
    # fit an ellipsoid by projecting its radial function on the harmonics,
    # using a much finer quadrature than needed
    a, b, c = 1.0, 1.2, 0.8
    degree = 8
    directions, weights, basis = harmonics.quadrature(3 * degree)
    radii = 1.0 / np.sqrt(
        (directions[:, 0] / a) ** 2
        + (directions[:, 1] / b) ** 2
        + (directions[:, 2] / c) ** 2
    )
    coefficients = (basis * (weights * radii)[:, None]).sum(0)
    morphology = jnp.array(coefficients[: harmonics.num_coefficients(degree)])
    np.testing.assert_allclose(
        harmonics.volume(morphology), 4.0 / 3 * np.pi * a * b * c, rtol=1e-3
    )


def test_with_volume():
    key = jax.random.key(0)
    morphology = harmonics.sphere(jnp.ones((5,)), 4)
    morphology = morphology + 0.1 * jax.random.normal(key, morphology.shape)
    target = jnp.linspace(0.5, 3.0, 5)
    np.testing.assert_allclose(
        harmonics.volume(harmonics.with_volume(morphology, target)),
        target,
        rtol=1e-5,
    )
