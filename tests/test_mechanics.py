import equinox as eqx
import jax
import jax.numpy as jnp
import morphix as mx
import numpy as np
import pytest
from morphix import harmonics
from morphix.mechanics import (
    cap_gaps,
    cap_weights,
    centerline_gaps,
    contact_force,
    contact_potential,
    relax_morphology,
)

STIFFNESS = 0.05
ADHESION = 0.004
RANGE = 0.3
ANGLE = 0.75


def random_cells(n, degree, key, deformation=0.05):
    key1, key2, key3 = jax.random.split(key, 3)
    positions = 1.5 * jax.random.normal(key1, (n, 3))
    radii = jax.random.uniform(key2, (n,), minval=0.5, maxval=1.5)
    morphologies = harmonics.sphere(radii, degree)
    noise = deformation * jax.random.normal(key3, morphologies.shape)
    morphologies = morphologies + noise.at[:, :4].set(0.0) * radii[:, None]
    active = jnp.arange(n) < n - 2
    return positions, radii, morphologies, active


def test_cap_weights():
    """Averaging over a cap is a factor per degree."""
    _, _, morphologies, _ = random_cells(1, 4, jax.random.key(3), deformation=0.1)
    morphology = morphologies[0]
    u = np.array([0.3, -0.5, 0.8])
    u = u / np.linalg.norm(u)
    angle = 0.6

    rng = np.random.default_rng(0)
    v = rng.normal(size=(400_000, 3))
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    v = jnp.array(v[v @ u > np.cos(angle)], dtype=jnp.float32)
    expected = harmonics.radial_extent(morphology[None], v).mean()

    weights = cap_weights(4, angle)
    actual = harmonics.radial_extent(morphology * weights, jnp.array(u, jnp.float32))
    np.testing.assert_allclose(actual, expected, rtol=5e-3)
    # no averaging for an angle of zero
    np.testing.assert_allclose(cap_weights(4, 0.0), 1.0)


def test_cap_gaps():
    positions, radii, morphologies, _ = random_cells(5, 4, jax.random.key(1))
    index_i, index_j = jnp.triu_indices(5, k=1)
    distances = jnp.linalg.norm(positions[index_j] - positions[index_i], axis=-1)

    # spheres: distance between the surfaces, for any angle
    spheres = harmonics.sphere(radii, 4)
    np.testing.assert_allclose(
        cap_gaps(positions, spheres, ANGLE),
        distances - radii[index_i] - radii[index_j],
        atol=1e-4,
    )
    # no averaging: the gap on the center line
    np.testing.assert_allclose(
        cap_gaps(positions, morphologies, 0.0),
        centerline_gaps(positions, morphologies),
        atol=1e-6,
    )

    # A dent towards the other cell with a bulge around it (zonal harmonic of
    # degree 4 around the center line) opens the gap on the center line, but
    # hardly changes the gap averaged over the caps.
    positions = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.9]])
    spheres = harmonics.sphere(jnp.ones((2,)), 4)
    dented = spheres.at[:, 20].set(-0.15)
    opened_center = centerline_gaps(positions, dented) - centerline_gaps(
        positions, spheres
    )
    opened_caps = cap_gaps(positions, dented, 1.0) - cap_gaps(positions, spheres, 1.0)
    assert opened_center[0] > 0.2
    assert abs(opened_caps[0]) < 0.1 * opened_center[0]


def test_forces_between_spheres():
    """Forces between two spheres as a function of their distance."""
    radii = jnp.array([1.0, 0.6])
    reduced = 1.0 * 0.6 / 1.6
    pull = 2 * np.pi * reduced * ADHESION

    def force_on_second(distance, degree):
        positions = jnp.array([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]])
        forces, morphology_forces = contact_force(
            positions,
            harmonics.sphere(radii, degree),
            jnp.ones((2,), dtype=bool),
            STIFFNESS,
            ADHESION,
            RANGE,
        )
        np.testing.assert_allclose(forces[0], -forces[1], atol=1e-9)
        np.testing.assert_allclose(forces[:, 1:], 0.0, atol=1e-9)
        return forces[1, 0]

    for degree in (0, 4):
        # no interaction beyond the range of the adhesion
        np.testing.assert_allclose(force_on_second(1.6 + 0.31, degree), 0.0, atol=1e-9)
        # attraction sets in linearly
        np.testing.assert_allclose(
            force_on_second(1.6 + 0.15, degree), -0.5 * pull, rtol=1e-3
        )
        # in contact: constant adhesion, repulsion proportional to the
        # indentation
        np.testing.assert_allclose(
            force_on_second(1.6 - 0.2, degree),
            -pull + 2 * np.pi * reduced * STIFFNESS * 0.2,
            rtol=1e-3,
        )
        # equilibrium at an indentation of adhesion / stiffness
        np.testing.assert_allclose(
            force_on_second(1.6 - ADHESION / STIFFNESS, degree), 0.0, atol=1e-7
        )


def test_analytic_forces():
    """Compare autodiff forces against the expressions in FORCES.md."""
    degree = 4
    positions, _, morphologies, _ = random_cells(2, degree, jax.random.key(2))
    # make sure the cells are in contact
    positions = jnp.array([[0.0, 0.0, 0.0], [0.9, 0.5, -0.4]])
    active = jnp.array([True, True])

    forces, morphology_forces = contact_force(
        positions, morphologies, active, STIFFNESS, ADHESION, RANGE, ANGLE
    )

    weights = cap_weights(degree, ANGLE)
    offset = positions[1] - positions[0]
    distance = jnp.linalg.norm(offset)
    u = offset / distance

    def extent(morphology, direction):
        # averaged over the cap around the direction; extended to all of R^3
        # such that it does not change along rays, its gradient is tangential
        return harmonics.radial_extent(
            morphology * weights, direction / jnp.linalg.norm(direction)
        )

    gap = distance - extent(morphologies[0], u) - extent(morphologies[1], -u)
    assert gap < 0
    np.testing.assert_allclose(
        cap_gaps(positions, morphologies, ANGLE)[0], gap, rtol=1e-4
    )

    radii = harmonics.mean_radius(morphologies)
    reduced = radii[0] * radii[1] / (radii[0] + radii[1])
    # derivative of the energy with respect to the gap (in contact)
    de_dh = 2 * np.pi * reduced * (STIFFNESS * gap + ADHESION)

    grad_i = jax.grad(extent, argnums=1)(morphologies[0], u)
    grad_j = jax.grad(extent, argnums=1)(morphologies[1], -u)
    force_j = -de_dh * (u - (grad_i - grad_j) / distance)
    np.testing.assert_allclose(forces[1], force_j, rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(forces[0], -force_j, rtol=1e-3, atol=1e-6)

    # degrees 1 and higher (the coefficient of degree 0 sets the mean radius,
    # which the energy depends on as well)
    basis = harmonics.real_sph_harm(u, degree) * weights
    np.testing.assert_allclose(
        morphology_forces[0, 1:], de_dh * basis[1:], rtol=1e-3, atol=1e-6
    )
    np.testing.assert_allclose(
        morphology_forces[1, 1:],
        (de_dh * basis * harmonics.parities(degree))[1:],
        rtol=1e-3,
        atol=1e-6,
    )


def test_forces_are_gradients():
    """Forces match finite differences of the potential."""
    positions, _, morphologies, active = random_cells(5, 4, jax.random.key(6))
    # closer together, such that cells are in contact
    positions = 0.5 * positions

    def potential(p, m):
        return contact_potential(p, m, active, STIFFNESS, ADHESION, RANGE)

    forces, morphology_forces = contact_force(
        positions, morphologies, active, STIFFNESS, ADHESION, RANGE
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
    assert abs(analytic) > 1e-3
    np.testing.assert_allclose(analytic, numeric, rtol=5e-2, atol=1e-5)


def test_translation_invariance_and_inactive_cells():
    """Only the relative arrangement of active cells matters."""
    positions, _, morphologies, active = random_cells(6, 4, jax.random.key(3))
    # closer together, such that cells are in contact; inactive cells are all
    # at the same position
    positions = jnp.where(active[:, None], 0.4 * positions, 0.0)

    def potential(p):
        return contact_potential(p, morphologies, active, STIFFNESS, ADHESION, RANGE)

    np.testing.assert_allclose(
        potential(positions),
        potential(positions + jnp.array([1.0, -2.0, 3.0])),
        rtol=1e-4,
        atol=1e-7,
    )

    forces, morphology_forces = contact_force(
        positions, morphologies, active, STIFFNESS, ADHESION, RANGE
    )
    assert jnp.all(jnp.isfinite(forces))
    assert jnp.all(jnp.isfinite(morphology_forces))
    assert jnp.abs(forces).max() > 1e-3
    # total force vanishes, no forces on inactive cells
    np.testing.assert_allclose(forces.sum(0), 0.0, atol=1e-6)
    assert jnp.all(forces[~active] == 0)
    assert jnp.all(morphology_forces[~active] == 0)


def test_overlap_indents_cells():
    """Two overlapping spheres get flatter towards each other."""
    degree = 4
    positions = jnp.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]])
    morphologies = harmonics.sphere(jnp.ones((2,)), degree)
    active = jnp.array([True, True])

    _, morphology_forces = contact_force(
        positions, morphologies, active, STIFFNESS, ADHESION, RANGE
    )
    relaxed = relax_morphology(
        morphologies,
        morphology_forces,
        jnp.zeros_like(morphologies),
        delta_t=1.0,
        mobility=1.0,
        stiffness=0.02,
        max_deformation=0.9,
    )

    x = jnp.array([1.0, 0.0, 0.0])
    y = jnp.array([0.0, 1.0, 0.0])
    # indented at the contact, bulging out on the sides, same volume
    assert harmonics.radial_extent(relaxed[0], x) < 0.99
    assert harmonics.radial_extent(relaxed[1], -x) < 0.99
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
        contact_stiffness=0.05,
        contact_adhesion=0.003,
        adhesion_range=0.5,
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
        contact_stiffness=0.07,
        contact_angle=0.5,
    )
    filename = str(tmp_path / "models" / "model.mx")
    mx.save_model(filename, model)
    loaded = mx.load_model(filename)
    assert loaded.sh_degree == 3
    assert loaded.mechanics_model.max_deformation == pytest.approx(0.7)
    assert loaded.mechanics_model.contact_stiffness == pytest.approx(0.07)
    assert loaded.mechanics_model.contact_angle == pytest.approx(0.5)
    a = mx.simulate(model, 5, jax.random.key(1))
    b = mx.simulate(loaded, 5, jax.random.key(1))
    np.testing.assert_allclose(a.morphology, b.morphology)
