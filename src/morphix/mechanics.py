from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from . import harmonics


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


@cache
def cap_weights(degree: int, angle: float) -> np.ndarray:
    """Weights that average a spherical harmonics expansion over caps.

    The mean of `r(v) = sum_lm c_lm Y_lm(v)` over the spherical cap of
    half-angle `angle` (in radians) around a direction `u` is

        sum_lm k_l c_lm Y_lm(u)

        k_l = (P_{l-1}(cos(angle)) - P_{l+1}(cos(angle)))
              / ((2l + 1) * (1 - cos(angle)))

        k_0 = 1

    with the Legendre polynomials `P_l` (Funk-Hecke theorem), i.e., averaging
    amounts to a factor per degree.

    Returns:
        The weights `k_l` for each coefficient, shape `((degree + 1)**2,)`.
    """
    x = np.cos(angle)
    legendre = [1.0, x]
    for ell in range(1, degree + 1):
        legendre.append(
            ((2 * ell + 1) * x * legendre[ell] - ell * legendre[ell - 1]) / (ell + 1)
        )
    weights = [1.0]
    for ell in range(1, degree + 1):
        if angle < 1e-4:
            weights.append(1.0)
        else:
            weights.append(
                (legendre[ell - 1] - legendre[ell + 1]) / ((2 * ell + 1) * (1.0 - x))
            )
    return np.array(weights, dtype=np.float32)[harmonics.degrees(degree).astype(int)]


def cap_gaps(positions, morphologies, angle):
    """Gaps between cell surfaces, averaged over the caps facing each other.

    Like `centerline_gaps`, but the radial extents of the two cells are
    averaged over the caps of half-angle `angle` around the line connecting
    the cells, instead of evaluated on this line:

        h_ij = |x_j - x_i| - <r_i>(u_ij) - <r_j>(-u_ij)

    In contrast to the gap on the center line, this gap can not be increased
    by a dent in the direction of another cell that is compensated by a bulge
    around it. To first order in the deformation of the cells, the volume of
    the overlap of two cells is the overlap of two spheres with this gap, if
    `angle` is the half-angle of the overlap as seen from the cell centers.

    Averaging is a factor per coefficient (see `cap_weights`), i.e., this
    is the gap on the center line for other coefficients.

    Returns:
        The gaps for each pair `i < j`, as an array of shape `(n(n - 1)/2,)`,
        ordered like `jnp.triu_indices(n, k=1)`.
    """
    weights = cap_weights(harmonics.degree_of(morphologies), float(angle))
    return centerline_gaps(positions, morphologies * weights)


def contact_potential(
    positions,
    morphologies,
    active,
    stiffness,
    adhesion,
    adhesion_range,
    angle=0.75,
):
    """Repulsion and adhesion between cells in contact.

    With the gap `h` between two cells (see `cap_gaps`), their indentation
    `delta = max(-h, 0)`, and `R = R_i R_j / (R_i + R_j)` for mean radii `R_i`
    and `R_j`:

    * Repulsion: cells are incompressible, the energy is proportional to the
      volume of their overlap (which is `pi R delta^2` for spheres):

          E_r = stiffness * pi * R * delta^2

    * Adhesion: the energy is proportional to the area of the contact (`2 pi
      R delta` for spheres), i.e., cells in contact are pulled together with
      the constant force `F = 2 pi R * adhesion`. This force sets in linearly
      over a distance of `adhesion_range` before cells touch:

          E_a = -F * (adhesion_range / 2 - h)                      if h <= 0
                -F * (adhesion_range - h)^2 / (2 * adhesion_range)  if 0 < h < range
                0                                                  otherwise

    Forces are continuous, piecewise linear in `h`, and zero beyond
    `adhesion_range`. Two cells are in equilibrium at an indentation of
    `adhesion / stiffness`.

    Args:
        positions:

            Array of shape `(n, 3)`.

        morphologies:

            Array of shape `(n, (L + 1)**2)` of spherical harmonics
            coefficients.

        active:

            Array of shape `(n,)`, inactive cells do not interact.

        stiffness:

            The energy per volume of the overlap of two cells.

        adhesion:

            The energy per area of the contact between two cells.

        adhesion_range:

            The gap from which on cells attract each other.

        angle:

            The half-angle (in radians) of the caps over which cell surfaces
            are averaged to measure the gap between two cells.

    Returns:
        The sum of `E_r + E_a` over all pairs of active cells.
    """
    index_i, index_j = jnp.triu_indices(positions.shape[0], k=1)
    gaps = cap_gaps(positions, morphologies, angle)
    radii = harmonics.mean_radius(morphologies)
    reduced_radii = radii[index_i] * radii[index_j] / (radii[index_i] + radii[index_j])

    indentation = jax.nn.relu(-gaps)
    repulsion = stiffness * jnp.pi * reduced_radii * indentation**2

    force = 2.0 * jnp.pi * reduced_radii * adhesion
    approaching = jax.nn.relu(adhesion_range - jax.nn.relu(gaps))
    adhesion_energy = -force * (approaching**2 / (2.0 * adhesion_range) + indentation)

    potentials = repulsion + adhesion_energy

    # zero-out potentials from inactive cells
    return (potentials * active[index_i] * active[index_j]).sum()


def contact_force(
    positions,
    morphologies,
    active,
    stiffness,
    adhesion,
    adhesion_range,
    angle=0.75,
):
    """Forces between cells with morphologies given by spherical harmonics.

    Returns:
        A tuple `(forces, morphology_forces)`: the negative gradients of
        `contact_potential` with respect to the positions (shape `(n, 3)`)
        and with respect to the spherical harmonics coefficients (shape `(n,
        (L + 1)**2)`). The latter are the generalized forces that deform the
        cells.
    """
    grad_positions, grad_morphologies = jax.grad(contact_potential, argnums=(0, 1))(
        positions, morphologies, active, stiffness, adhesion, adhesion_range, angle
    )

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
