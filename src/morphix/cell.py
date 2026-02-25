import equinox as eqx
import jax


class Cell(eqx.Module):
    """Data class to represent a cell (or a collection of cells)."""

    position: jax.Array
    radius: jax.Array
    state: jax.Array
    secretion: jax.Array
    concentration: jax.Array
    parent: jax.Array  # -1 if not active, otherwise index into previous state
    p_split: jax.Array
    split: jax.Array
    motility_force: jax.Array
    mechanical_force: jax.Array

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

    def replace(
        self,
        **kwargs,
    ):
        return eqx.tree_at(
            lambda c: tuple(getattr(c, name) for name in kwargs.keys()),
            self,
            tuple(kwargs.values()),
        )
