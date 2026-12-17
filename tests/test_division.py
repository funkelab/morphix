import jax
import jax.numpy as jnp
import numpy as np
import pytest
from morphix import harmonics
from morphix.division import divide_morphology


def random_morphology(key, degree, deformation):
    """A cell with mean radius 1 and the given (root-mean-square) deformation."""
    n = harmonics.num_coefficients(degree)
    noise = jax.random.normal(key, (n,)).at[:4].set(0.0)
    noise = noise / jnp.linalg.norm(noise) * deformation
    return noise.at[0].set(1.0) / harmonics.Y_00


def _inside(morphology, center, points):
    offsets = points - center
    distances = jnp.linalg.norm(offsets, axis=-1)
    return distances <= harmonics.radial_extent(
        morphology, offsets / distances[:, None]
    )


@pytest.mark.parametrize("deformation", [0.0, 0.1, 0.18])
def test_daughters_fill_mother(deformation):
    key1, key2, key3 = jax.random.split(jax.random.key(11), 3)
    morphology = random_morphology(key1, 4, deformation)
    normal = jax.random.normal(key2, (3,))
    normal = normal / jnp.linalg.norm(normal)
    volume_ratio = 0.42

    morphology_a, offset_a, morphology_b, offset_b = divide_morphology(
        morphology, normal, volume_ratio
    )

    # volume is conserved and split as requested
    volume = harmonics.volume(morphology)
    np.testing.assert_allclose(
        harmonics.volume(morphology_a), volume_ratio * volume, rtol=1e-5
    )
    np.testing.assert_allclose(
        harmonics.volume(morphology_b), (1 - volume_ratio) * volume, rtol=1e-5
    )
    # no translation in the shape
    np.testing.assert_allclose(morphology_a[1:4], 0.0)
    np.testing.assert_allclose(morphology_b[1:4], 0.0)
    # the first daughter is the one in the direction of the normal
    assert offset_a @ normal > 0 > offset_b @ normal

    # the union of the daughters is the mother (as far as their degree allows)
    points = jax.random.uniform(key3, (50_000, 3), minval=-2.0, maxval=2.0)
    mother = _inside(morphology, 0.0, points)
    in_a = _inside(morphology_a, offset_a, points)
    in_b = _inside(morphology_b, offset_b, points)
    union = in_a | in_b
    assert (mother & union).sum() / (mother | union).sum() > 0.8
    # the daughters hardly overlap
    assert (in_a & in_b).sum() / mother.sum() < 0.06

    # for comparison: daughters with the shape of the mother that touch
    scaled_a = morphology * volume_ratio ** (1 / 3)
    scaled_b = morphology * (1 - volume_ratio) ** (1 / 3)
    union = _inside(
        scaled_a, normal * harmonics.radial_extent(scaled_b, normal), points
    ) | _inside(scaled_b, -normal * harmonics.radial_extent(scaled_a, -normal), points)
    assert (mother & union).sum() / (mother | union).sum() < 0.5


def test_division_of_a_sphere():
    normal = jnp.array([0.0, 0.6, 0.8])
    for degree in (0, 2, 4):
        sphere = harmonics.sphere(jnp.array(1.5), degree)
        morphology_a, offset_a, morphology_b, offset_b = divide_morphology(
            sphere, normal, 0.5
        )
        # symmetric (up to the discretization of the surface of the parts)
        np.testing.assert_allclose(offset_a, -offset_b, atol=5e-3)
        np.testing.assert_allclose(
            morphology_a, morphology_b * harmonics.parities(degree), atol=2e-2
        )
        # centers are on the normal, inside the sphere
        distance = offset_a @ normal
        np.testing.assert_allclose(offset_a, distance * normal, atol=5e-3)
        assert 0.3 * 1.5 < distance < 0.6 * 1.5
        if degree >= 2:
            # daughters are flattened along the normal
            assert harmonics.radial_extent(
                morphology_a, -normal
            ) < 0.8 * harmonics.mean_radius(morphology_a)


def test_division_is_differentiable():
    morphology = random_morphology(jax.random.key(5), 4, 0.1)
    normal = jnp.array([1.0, 0.0, 0.0])

    def f(morphology, normal, volume_ratio):
        normal = normal / jnp.linalg.norm(normal)
        return sum(
            (x**2).sum() for x in divide_morphology(morphology, normal, volume_ratio)
        )

    grads = jax.grad(f, argnums=(0, 1, 2))(morphology, normal, 0.45)
    for grad in grads:
        assert jnp.all(jnp.isfinite(grad))
    assert jnp.abs(grads[2]) > 0
