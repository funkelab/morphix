import jax
import jax.numpy as jnp

from . import harmonics


def morse_force(positions, radii, active, well_width, well_depth):
    """Morse forces between spherical cells.

    Kept as a reference, the simulation uses `harmonic_morse_force`, which is
    identical to this function for morphologies of degree 0.
    """

    def potential_function(p):
        # we are only interested in the upper triangular pairs
        trui_indices = jnp.triu_indices(p.shape[0], k=1)

        # compute pairwise distances (eps before sqrt for finite gradients)
        distances = jnp.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1) + 1e-8)
        distances = distances[trui_indices]

        # compute pairwise equilibrium distances
        equilibrium_distances = radii[:, None] + radii[None, :]
        equilibrium_distances = equilibrium_distances[trui_indices]

        # find pairs of active cells
        active_pairs = active[:, None] * active[None, :]
        active_pairs = active_pairs[trui_indices]

        # compute morse potential
        potentials = (
            well_depth
            * (1 - jnp.exp(-1.0 / well_width * (distances - equilibrium_distances)))
            ** 2
        )

        # zero-out potentials from inactive cells
        potentials = potentials * active_pairs

        # discard duplicates and diagonal entries
        return potentials.sum()

    # compute gradient of morse potential wrt to positions
    grad = jax.grad(potential_function)(positions)

    # forces are negative gradients of potential function
    forces = -grad

    return forces


def centerline_gaps(positions, morphologies):
    """Compute the gaps between cell surfaces along the line connecting them.

    For cells `i` and `j`, this is

        h_ij = |x_j - x_i| - r_i(u_ij) - r_j(-u_ij)

    where `u_ij` is the unit vector pointing from `i` to `j` and `r_i(u)` is
    the radial extent of the morphology of cell `i` in direction `u`.

    Returns:
        The gaps for each pair `i < j`, as an array of shape `(n(n - 1)/2,)`,
        ordered like `jnp.triu_indices(n, k=1)`.
    """
    degree = harmonics.degree_of(morphologies)
    index_i, index_j = jnp.triu_indices(positions.shape[0], k=1)

    # center distances (eps before sqrt for finite gradients)
    offsets = positions[index_j] - positions[index_i]
    distances = jnp.sqrt((offsets**2).sum(-1) + 1e-8)
    directions = offsets / distances[:, None]

    # radial extent of each cell towards the other one, using the parity of
    # the harmonics to evaluate them in the opposite direction
    basis = harmonics.real_sph_harm(directions, degree)
    extents_i = (morphologies[index_i] * basis).sum(-1)
    extents_j = (morphologies[index_j] * basis * harmonics.parities(degree)).sum(-1)

    return distances - extents_i - extents_j


def surface_gaps(positions, morphologies, num_samples):
    """Compute how far sample points on each cell surface are from other cells.

    For a sample point `p` on the surface of cell `i`, the gap to cell `j` is
    measured along the ray from the center of `j` through `p`:

        g = |p - x_j| - r_j((p - x_j) / |p - x_j|)

    which is negative if (and only if) `p` is inside of cell `j`.

    Returns:
        Array of shape `(n, n, num_samples)`, where element `[i, j, k]` is the
        gap of sample `k` of cell `i` to cell `j`.
    """
    degree = harmonics.degree_of(morphologies)
    directions, basis = harmonics.surface_samples(degree, num_samples)

    # (n, k, 3): sample points on the surface of each cell
    radii = morphologies @ basis.T
    points = positions[:, None, :] + radii[:, :, None] * directions

    # (n, n, k, 3): sample points of cell i relative to the center of cell j
    offsets = points[:, None, :, :] - positions[None, :, None, :]
    distances = jnp.sqrt((offsets**2).sum(-1) + 1e-8)

    if degree == 0:
        extents = radii[None, :, :1]
    else:
        extents = jnp.einsum(
            "ijkc,jc->ijk",
            harmonics.real_sph_harm(offsets / distances[..., None], degree),
            morphologies,
        )

    return distances - extents


def _soft_min_gaps(positions, morphologies, num_samples, temperatures):
    """Soft minimum over the center line gap and all surface sample gaps."""
    index_i, index_j = jnp.triu_indices(positions.shape[0], k=1)
    sample_gaps = surface_gaps(positions, morphologies, num_samples)
    gaps = jnp.concatenate(
        (
            centerline_gaps(positions, morphologies)[:, None],
            sample_gaps[index_i, index_j],
            sample_gaps[index_j, index_i],
        ),
        axis=-1,
    )
    return -temperatures * jax.nn.logsumexp(-gaps / temperatures[:, None], axis=-1)


def contact_gaps(positions, morphologies, num_samples=128, smoothness=0.05):
    """Compute the gaps between the surfaces of all pairs of cells.

    The gap between two cells is the smallest (radial) distance between their
    surfaces, which is negative if the cells overlap. For spheres, this is the
    gap along the line connecting the cell centers (see `centerline_gaps`).
    For other shapes, cells can touch or overlap away from the center line. To
    detect that, the gaps of `num_samples` points on the surface of either
    cell to the other cell are considered as well (see `surface_gaps`). The
    gap is then

        h_ij = d_ij - R_i - R_j + s_ij(morphologies) - s_ij(spheres)

    where `d_ij` is the distance between the cell centers, `R_i` is the mean
    radius of cell `i`, and `s_ij` is the soft minimum

        s_ij = -t * log(sum_c exp(-g_c / t))

    over the center line gap and all surface sample gaps `g_c` between `i` and
    `j`, with temperature `t = smoothness * (R_i + R_j) / 2`. The soft minimum
    is evaluated once for the actual morphologies, and once for spheres with
    the same mean radii. The latter removes the bias of the soft minimum,
    such that `h_ij` is exactly `d_ij - R_i - R_j` for spherical cells.

    The soft (instead of a hard) minimum ensures that forces derived from the
    gaps vary smoothly and are distributed over the area of a contact.

    Args:
        positions:

            Array of shape `(n, 3)`.

        morphologies:

            Array of shape `(n, (L + 1)**2)` of spherical harmonics
            coefficients.

        num_samples:

            The number of sample points per cell surface. If 0 (or if the
            morphologies are spheres, i.e., `L = 0`), only the gap along the
            center line is used.

        smoothness:

            The temperature of the soft minimum, relative to the mean radius
            of two cells. Should not be much smaller than the (angular)
            distance between sample points, i.e., `sqrt(4 * pi / num_samples)`
            times the curvature of the gap, to keep forces smooth.

    Returns:
        The gaps for each pair `i < j`, as an array of shape `(n(n - 1)/2,)`,
        ordered like `jnp.triu_indices(n, k=1)`.
    """
    if num_samples <= 0 or harmonics.degree_of(morphologies) == 0:
        return centerline_gaps(positions, morphologies)

    index_i, index_j = jnp.triu_indices(positions.shape[0], k=1)

    # spheres with the same mean radii
    spheres = morphologies[:, :1]
    radii = harmonics.mean_radius(morphologies)
    temperatures = smoothness * 0.5 * (radii[index_i] + radii[index_j])

    return (
        centerline_gaps(positions, spheres)
        + _soft_min_gaps(positions, morphologies, num_samples, temperatures)
        - _soft_min_gaps(positions, spheres, num_samples, temperatures)
    )


def harmonic_morse_potential(
    positions,
    morphologies,
    active,
    well_width,
    well_depth,
    num_samples=128,
    smoothness=0.05,
):
    """The total Morse potential between cells with harmonic morphologies.

    This is the Morse potential evaluated on the gap between the surfaces of
    each pair of cells (see `contact_gaps`):

        E = sum_{i<j} D * (1 - exp(-h_ij / w))^2
    """
    index_i, index_j = jnp.triu_indices(positions.shape[0], k=1)
    gaps = contact_gaps(positions, morphologies, num_samples, smoothness)
    potentials = well_depth * (1 - jnp.exp(-gaps / well_width)) ** 2

    # zero-out potentials from inactive cells
    return (potentials * active[index_i] * active[index_j]).sum()


def harmonic_morse_force(
    positions,
    morphologies,
    active,
    well_width,
    well_depth,
    num_samples=128,
    smoothness=0.05,
):
    """Forces between cells with morphologies given by spherical harmonics.

    Returns:
        A tuple `(forces, morphology_forces)`: the negative gradients of
        `harmonic_morse_potential` with respect to the positions (shape `(n,
        3)`) and with respect to the spherical harmonics coefficients (shape
        `(n, (L + 1)**2)`). The latter are the generalized forces that deform
        the cells.
    """
    grad_positions, grad_morphologies = jax.grad(
        harmonic_morse_potential, argnums=(0, 1)
    )(positions, morphologies, active, well_width, well_depth, num_samples, smoothness)

    return -grad_positions, -grad_morphologies


def deformation_limit(degree: int, max_deformation: float) -> float:
    """Upper bound on the anisotropic coefficients relative to the isotropic one.

    A morphology with `|c_aniso| <= limit * c_00` is guaranteed to have a
    radial extent within `(1 +- max_deformation)` times its mean radius.
    """
    num_modes = harmonics.num_coefficients(degree) - 4
    if num_modes <= 0:
        return 0.0
    return max_deformation / num_modes**0.5


def relax_morphology(
    morphologies,
    morphology_forces,
    rest_morphologies,
    delta_t,
    mobility,
    stiffness,
    max_deformation,
):
    """Update morphologies given generalized forces on their coefficients.

    Performs one step of the overdamped dynamics

        d/dt c_lm = mobility * (G_lm - stiffness * k_l * (c_lm - c_00 * a_lm))

    for all `l >= 2`, where `G_lm` are the generalized forces from cell-cell
    interactions, `a_lm` is the (dimensionless) rest morphology, and `k_l =
    (l - 1)(l + 2)` is the stiffness of a surface under tension against a
    deformation of degree `l`. The elastic term is integrated implicitly, such
    that the update is stable for any stiffness.

    Afterwards, the deformation is limited to `max_deformation` and the
    morphology is rescaled to preserve the volume of each cell exactly.

    Coefficients of degree 1 are kept at zero: to first order they translate
    the cell, which is what the position of a cell is for.

    Args:
        morphologies:

            Array of shape `(n, (L + 1)**2)`, the current coefficients.

        morphology_forces:

            Array of the same shape, generalized forces on the coefficients.

        rest_morphologies:

            Array of the same shape, the rest shape each cell relaxes to in the
            absence of forces, relative to the isotropic coefficient (i.e., all
            zeros for a sphere).

        delta_t:

            The time step.

        mobility:

            How quickly the morphology follows the generalized forces.

        stiffness:

            Strength of the elastic forces that pull a cell to its rest shape.

        max_deformation:

            Maximal relative deviation of the radial extent from the mean
            radius, in `[0, 1)`.
    """
    degree = harmonics.degree_of(morphologies)
    if degree < 2:
        return morphologies

    degrees = harmonics.degrees(degree)
    free = degrees >= 2
    mode_stiffness = stiffness * (degrees - 1) * (degrees + 2) * free

    target_volume = harmonics.volume(morphologies)
    isotropic = morphologies[:, :1]

    # semi-implicit Euler: explicit in the interaction forces, implicit in the
    # elastic forces
    drive = morphology_forces + mode_stiffness * isotropic * rest_morphologies
    anisotropic = (morphologies + delta_t * mobility * drive) / (
        1.0 + delta_t * mobility * mode_stiffness
    )
    anisotropic = anisotropic * free

    # limit the deformation
    limit = deformation_limit(degree, max_deformation) * isotropic
    norm = jnp.sqrt((anisotropic**2).sum(-1, keepdims=True) + 1e-12)
    anisotropic = anisotropic * jnp.minimum(1.0, limit / norm)

    # isotropic coefficient is at index 0, where `anisotropic` is zero
    morphologies = anisotropic.at[:, 0].set(isotropic[:, 0])

    return harmonics.with_volume(morphologies, target_volume)
