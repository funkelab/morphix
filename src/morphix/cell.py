import equinox as eqx
import jax

from . import harmonics


class Cell(eqx.Module):
    """Data class to represent a cell (or a collection of cells)."""

    position: jax.Array
    # spherical harmonics coefficients of the radial extent of the cell around
    # its position, shape (..., (L + 1)**2) for harmonics up to degree L (see
    # `morphix.harmonics`)
    morphology: jax.Array
    state: jax.Array
    secretion: jax.Array
    concentration: jax.Array
    parent: jax.Array  # -1 if not active, otherwise index into previous state
    p_split: jax.Array
    split: jax.Array
    motility_force: jax.Array
    mechanical_force: jax.Array
    # generalized mechanical forces on the morphology coefficients
    morphology_force: jax.Array | None = None
    # the shape a cell relaxes to, relative to its isotropic coefficient
    rest_morphology: jax.Array | None = None

    # extended attributes
    volume_ratio: jax.Array | None = None
    division_plane: jax.Array | None = None

    @property
    def num_samples(self) -> int:
        # parent: (s, t, n) for s samples, t timesteps, n cells
        #            (t, n) for t timesteps, n cells
        #              (n,) for n cells
        #               (,) for a single cell
        if len(self.parent.shape) <= 2:
            return 0
        else:
            return self.parent.shape[-3]

    @property
    def num_timesteps(self) -> int:
        if len(self.parent.shape) <= 1:
            return 0
        else:
            return self.parent.shape[-2]

    @property
    def num_cells(self) -> int:
        if len(self.parent.shape) == 0:
            return 1
        else:
            return self.parent.shape[-1]

    @property
    def active(self):
        return self.parent >= 0

    @property
    def radius(self) -> jax.Array:
        """The mean radius of the cell (over all directions)."""
        return harmonics.mean_radius(self.morphology)

    @property
    def volume(self) -> jax.Array:
        return harmonics.volume(self.morphology)

    def replace(
        self,
        **kwargs,
    ):
        """Replace fields of the cell(s).

        For convenience, `radius` can be given to uniformly scale the
        morphology to the given mean radius.
        """
        if "radius" in kwargs:
            radius = kwargs.pop("radius")
            if "morphology" in kwargs:
                raise ValueError("Give either 'radius' or 'morphology', not both")
            kwargs["morphology"] = self.morphology * (radius / self.radius)[..., None]
        return eqx.tree_at(
            lambda c: tuple(getattr(c, name) for name in kwargs.keys()),
            self,
            tuple(kwargs.values()),
        )
