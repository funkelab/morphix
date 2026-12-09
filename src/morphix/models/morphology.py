import equinox as eqx
import jax
import jax.numpy as jnp

from .. import harmonics
from ..cell import Cell
from ..mechanics import deformation_limit


class MorphologyModel(eqx.Module):
    """Predict the rest shape of a cell from its state.

    The rest shape is the morphology a cell actively tries to attain. It is
    predicted as spherical harmonics coefficients of degree `l >= 2`, relative
    to the isotropic coefficient of the cell (i.e., independent of the size
    of the cell).

    Args:
        cell_state_dims:

            The size of the cell state.

        hidden_dims:

            The size of the hidden layer of the MLP.

        sh_degree:

            The maximal degree of the spherical harmonics.

        active_deformation:

            Maximal relative deviation of the radial extent of the rest shape
            from its mean radius, in `[0, 1)`. Set to 0 to disable active
            shape changes (the rest shape of each cell is a sphere then).

        key:

            RNG key to use for initialization.
    """

    layers: tuple
    sh_degree: int
    active_deformation: float

    def __init__(
        self,
        cell_state_dims: int,
        hidden_dims: int,
        sh_degree: int,
        key,
        active_deformation: float = 0.5,
    ):
        key1, key2 = jax.random.split(key, 2)
        self.sh_degree = sh_degree
        self.active_deformation = float(active_deformation)
        # one output for each coefficient with l >= 2
        num_outputs = max(harmonics.num_coefficients(sh_degree) - 4, 1)
        self.layers = (
            eqx.nn.Linear(cell_state_dims, hidden_dims, key=key1),
            eqx.nn.LayerNorm(hidden_dims),
            jax.nn.relu,
            eqx.nn.Linear(hidden_dims, num_outputs, key=key2),
        )

    def __call__(self, cells: Cell, extended_attributes: bool = False):
        rest_morphology = jax.vmap(self.rest_morphology)(cells.state)
        return cells.replace(rest_morphology=rest_morphology)

    def rest_morphology(self, cell_state: jax.Array):
        num_coefficients = harmonics.num_coefficients(self.sh_degree)
        if self.sh_degree < 2 or self.active_deformation <= 0.0:
            return jnp.zeros((num_coefficients,), dtype=jnp.float32)

        x = cell_state
        for layer in self.layers:
            x = layer(x)

        # smoothly limit the norm of the predicted coefficients
        limit = deformation_limit(self.sh_degree, self.active_deformation)
        x = limit * x / jnp.sqrt(1.0 + (x**2).sum())

        # no contributions to degrees 0 and 1
        return jnp.concatenate((jnp.zeros((4,), dtype=x.dtype), x))
