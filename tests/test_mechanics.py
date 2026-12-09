import jax
import jax.numpy as jnp
import morphix as mx
import numpy as np
import pytest
from morphix import harmonics
from morphix.mechanics import (
    contact_gaps,
    harmonic_morse_force,
    harmonic_morse_potential,
    morse_force,
    relax_morphology,
)

WIDTH = 0.5
DEPTH = 0.1


def random_cells(n, degree, key, deformation=0.05):
    key1, key2, key3 = jax.random.split(key, 3)
    positions = 1.5 * jax.random.normal(key1, (n, 3))
    radii = jax.random.uniform(key2, (n,), minval=0.5, maxval=1.5)
    morphologies = harmonics.sphere(radii, degree)
    noise = deformation * jax.random.normal(key3, morphologies.shape)
    morphologies = morphologies + noise.at[:, :4].set(0.0) * radii[:, None]
    active = jnp.arange(n) < n - 2
    return positions, radii, morphologies, active


@pytest.mark.parametrize("degree", [0, 4])
def test_reduces_to_morse_for_spheres(degree):
    positions, radii, _, active = random_cells(8, degree, jax.random.key(1))
    morphologies = harmonics.sphere(radii, degree)

    expected = morse_force(positions, radii, active, WIDTH, DEPTH)
    forces, morphology_forces = harmonic_morse_force(
        positions, morphologies, active, WIDTH, DEPTH
    )

    np.testing.assert_allclose(forces, expected, atol=1e-5)
    assert morphology_forces.shape == morphologies.shape
    # no forces on inactive cells
    assert jnp.all(forces[~active] == 0)
    assert jnp.all(morphology_forces[~active] == 0)


def test_analytic_forces():
    """Compare autodiff forces against the expressions in FORCES.md."""
    degree = 4
    positions, _, morphologies, _ = random_cells(2, degree, jax.random.key(2))
    active = jnp.array([True, True])

    # without surface samples, the gap is measured along the center line
    forces, morphology_forces = harmonic_morse_force(
        positions, morphologies, active, WIDTH, DEPTH, num_samples=0
    )

    offset = positions[1] - positions[0]
    distance = jnp.linalg.norm(offset)
    u = offset / distance

    def extent(morphology, direction):
        # degree-0 homogeneous extension of r(u), its gradient is tangential
        return harmonics.radial_extent(
            morphology, direction / jnp.linalg.norm(direction)
        )

    gap = distance - extent(morphologies[0], u) - extent(morphologies[1], -u)
    np.testing.assert_allclose(
        contact_gaps(positions, morphologies, num_samples=0)[0], gap, rtol=1e-5
    )

    e = jnp.exp(-gap / WIDTH)
    dv_dh = 2 * DEPTH / WIDTH * e * (1 - e)
    grad_i = jax.grad(extent, argnums=1)(morphologies[0], u)
    grad_j = jax.grad(extent, argnums=1)(morphologies[1], -u)
    force_j = -dv_dh * (u - (grad_i - grad_j) / distance)

    np.testing.assert_allclose(forces[1], force_j, rtol=1e-4)
    np.testing.assert_allclose(forces[0], -force_j, rtol=1e-4)

    basis = harmonics.real_sph_harm(u, degree)
    np.testing.assert_allclose(
        morphology_forces[0], dv_dh * basis, rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        morphology_forces[1],
        dv_dh * basis * harmonics.parities(degree),
        rtol=1e-4,
        atol=1e-5,
    )


def test_detects_overlap_off_center_line():
    """Two parallel rods overlap at their ends, but not between their centers."""
    degree = 4
    # prolate cells along z: r(u) = 1 + 0.5 * P_2(z)
    morphology = harmonics.sphere(jnp.ones(()), degree)
    morphology = morphology.at[6].set(0.5 / np.sqrt(5.0 / (4.0 * np.pi)))
    z = jnp.array([0.0, 0.0, 1.0])
    x = jnp.array([1.0, 0.0, 0.0])
    np.testing.assert_allclose(harmonics.radial_extent(morphology, z), 1.5, rtol=1e-5)
    np.testing.assert_allclose(harmonics.radial_extent(morphology, x), 0.75, rtol=1e-5)

    # tilt one of them such that the tips cross
    tilted = morphology.at[5].set(0.3).at[7].set(0.3)
    morphologies = jnp.stack((morphology, tilted))
    positions = jnp.array([[0.0, 0.0, 0.0], [1.7, 0.0, 0.0]])

    centerline = contact_gaps(positions, morphologies, num_samples=0)[0]
    gap = contact_gaps(positions, morphologies)[0]

    # find the true gap by brute force
    directions, basis = harmonics.surface_samples(degree, 20_000)
    points = positions[0] + (basis @ morphologies[0])[:, None] * directions
    offsets = points - positions[1]
    distances = jnp.linalg.norm(offsets, axis=-1)
    true_gap = (
        distances
        - harmonics.real_sph_harm(offsets / distances[:, None], degree)
        @ morphologies[1]
    ).min()

    assert centerline > 0.1
    assert true_gap < -0.05
    np.testing.assert_allclose(gap, true_gap, atol=0.05)


def test_forces_are_gradients():
    """Forces match finite differences of the potential."""
    positions, _, morphologies, active = random_cells(5, 4, jax.random.key(6))
    positions = 1.5 * positions

    def potential(p, m):
        return harmonic_morse_potential(p, m, active, WIDTH, DEPTH)

    forces, morphology_forces = harmonic_morse_force(
        positions, morphologies, active, WIDTH, DEPTH
    )
    eps = 1e-2
    key1, key2 = jax.random.split(jax.random.key(7))
    dp = jax.random.normal(key1, positions.shape)
    dm = jax.random.normal(key2, morphologies.shape)
    dp, dm = dp / jnp.linalg.norm(dp), dm / jnp.linalg.norm(dm)
    numeric = (
        potential(positions + eps * dp, morphologies + eps * dm)
        - potential(positions - eps * dp, morphologies - eps * dm)
    ) / (2 * eps)
    analytic = -(forces * dp).sum() - (morphology_forces * dm).sum()
    np.testing.assert_allclose(analytic, numeric, rtol=5e-2, atol=1e-4)


def test_translation_invariance():
    """Only the relative arrangement of cells matters."""
    positions, _, morphologies, active = random_cells(6, 4, jax.random.key(3))
    energy = harmonic_morse_potential(positions, morphologies, active, WIDTH, DEPTH)
    shifted = harmonic_morse_potential(
        positions + jnp.array([1.0, -2.0, 3.0]), morphologies, active, WIDTH, DEPTH
    )
    np.testing.assert_allclose(energy, shifted, rtol=1e-4)

    # total force vanishes
    forces, _ = harmonic_morse_force(positions, morphologies, active, WIDTH, DEPTH)
    np.testing.assert_allclose(forces.sum(0), 0.0, atol=1e-5)


def test_overlap_indents_cells():
    """Two overlapping spheres get flatter towards each other."""
    degree = 4
    positions = jnp.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    morphologies = harmonics.sphere(jnp.ones((2,)), degree)
    active = jnp.array([True, True])

    _, morphology_forces = harmonic_morse_force(
        positions, morphologies, active, WIDTH, DEPTH
    )
    relaxed = relax_morphology(
        morphologies,
        morphology_forces,
        jnp.zeros_like(morphologies),
        delta_t=1.0,
        mobility=1.0,
        stiffness=0.1,
        max_deformation=0.9,
    )

    x = jnp.array([1.0, 0.0, 0.0])
    y = jnp.array([0.0, 1.0, 0.0])
    # indented at the contact, bulging out on the sides, same volume
    assert harmonics.radial_extent(relaxed[0], x) < 1.0
    assert harmonics.radial_extent(relaxed[1], -x) < 1.0
    assert harmonics.radial_extent(relaxed[0], y) > 1.0
    np.testing.assert_allclose(
        harmonics.volume(relaxed), harmonics.volume(morphologies), rtol=1e-5
    )
    # no degree-1 components
    np.testing.assert_allclose(relaxed[:, 1:4], 0.0, atol=1e-7)


def test_relaxes_to_rest_shape():
    degree = 4
    n = 3
    morphologies = harmonics.sphere(jnp.array([0.5, 1.0, 2.0]), degree)
    rest = 0.03 * jax.random.normal(jax.random.key(4), morphologies.shape)
    rest = rest.at[:, :4].set(0.0)
    initial_volume = harmonics.volume(morphologies)

    for _ in range(200):
        morphologies = relax_morphology(
            morphologies,
            jnp.zeros_like(morphologies),
            rest,
            delta_t=1.0,
            mobility=1.0,
            stiffness=10.0,  # stiff, but stable due to implicit integration
            max_deformation=0.9,
        )

    assert morphologies.shape == (n, harmonics.num_coefficients(degree))
    np.testing.assert_allclose(
        morphologies / morphologies[:, :1],
        rest.at[:, 0].set(1.0),
        atol=1e-4,
    )
    np.testing.assert_allclose(
        harmonics.volume(morphologies), initial_volume, rtol=1e-4
    )


def test_deformation_is_limited():
    degree = 4
    max_deformation = 0.5
    morphologies = harmonics.sphere(jnp.ones((4,)), degree)
    forces = 100.0 * jax.random.normal(jax.random.key(5), morphologies.shape)

    relaxed = relax_morphology(
        morphologies,
        forces,
        jnp.zeros_like(morphologies),
        delta_t=1.0,
        mobility=1.0,
        stiffness=0.0,
        max_deformation=max_deformation,
    )

    directions = jnp.array(harmonics.quadrature(8)[0])
    radii = harmonics.real_sph_harm(directions, degree) @ relaxed.T
    mean = harmonics.mean_radius(relaxed)
    assert jnp.all(radii > (1 - max_deformation) * mean - 1e-5)
    assert jnp.all(radii < (1 + max_deformation) * mean + 1e-5)
    np.testing.assert_allclose(
        harmonics.volume(relaxed), harmonics.volume(morphologies), rtol=1e-5
    )


@pytest.mark.parametrize("sh_degree", [0, 2, 4])
def test_simulation(sh_degree):
    model = mx.create_model(
        jax.random.key(0),
        max_num_cells=8,
        cell_state_dims=16,
        num_molecules=3,
        delta_t=1.0,
        morse_well_width=0.5,
        morse_well_depth=0.01,
        morphology_stiffness=0.05,
        sh_degree=sh_degree,
    )
    trajectory = mx.simulate(model, 20, jax.random.key(1), extended_attributes=True)

    n = harmonics.num_coefficients(sh_degree)
    assert trajectory.morphology.shape == (20, 8, n)
    for leaf in jax.tree.leaves(trajectory):
        assert jnp.all(jnp.isfinite(leaf))

    # volume is only redistributed in divisions (as long as there are free
    # slots for both daughters, otherwise one of them is dropped)
    volume = (trajectory.volume * trajectory.active).sum(-1)
    not_full = trajectory.active.sum(-1) < 8
    assert not_full.sum() > 2
    np.testing.assert_allclose(volume[not_full], 4.0 / 3 * np.pi, rtol=1e-3)

    # gradients wrt model parameters are finite
    params, static = model.partition()

    def loss(params):
        import equinox as eqx

        trajectory = mx.simulate(eqx.combine(params, static), 10, jax.random.key(1))
        return (trajectory.position**2).sum() + (trajectory.morphology**2).sum()

    grads = jax.grad(loss)(params)
    for leaf in jax.tree.leaves(grads):
        assert jnp.all(jnp.isfinite(leaf))


def test_save_and_load(tmp_path):
    model = mx.create_model(
        jax.random.key(0),
        max_num_cells=4,
        cell_state_dims=8,
        num_molecules=2,
        delta_t=1.0,
        sh_degree=3,
        max_deformation=0.7,
    )
    filename = str(tmp_path / "models" / "model.mx")
    mx.save_model(filename, model)
    loaded = mx.load_model(filename)
    assert loaded.sh_degree == 3
    assert loaded.mechanics_model.max_deformation == pytest.approx(0.7)
    a = mx.simulate(model, 5, jax.random.key(1))
    b = mx.simulate(loaded, 5, jax.random.key(1))
    np.testing.assert_allclose(a.morphology, b.morphology)


def test_analytic_sample_gap_gradients():
    """Compare gradients of surface sample gaps against FORCES.md."""
    from morphix.mechanics import surface_gaps

    degree = 4
    num_samples = 16
    k = 5
    positions, _, morphologies, _ = random_cells(2, degree, jax.random.key(8))

    def gap(positions, morphologies):
        # sample k of cell 0 against cell 1
        return surface_gaps(positions, morphologies, num_samples)[0, 1, k]

    grad_positions, grad_morphologies = jax.grad(gap, argnums=(0, 1))(
        positions, morphologies
    )

    directions, basis = harmonics.surface_samples(degree, num_samples)
    u = directions[k]
    q = positions[0] + (basis[k] @ morphologies[0]) * u - positions[1]
    s = jnp.linalg.norm(q)
    v = q / s

    def extent(direction):
        return harmonics.radial_extent(
            morphologies[1], direction / jnp.linalg.norm(direction)
        )

    n = v - jax.grad(extent)(v) / s

    np.testing.assert_allclose(grad_positions[0], n, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(grad_positions[1], -n, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(
        grad_morphologies[0], (n @ u) * basis[k], rtol=1e-4, atol=1e-5
    )
    np.testing.assert_allclose(
        grad_morphologies[1],
        -harmonics.real_sph_harm(v, degree),
        rtol=1e-4,
        atol=1e-5,
    )
