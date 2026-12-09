import equinox as eqx
import jax
import jax.numpy as jnp

from .. import harmonics
from ..cell import Cell
from .diffusion import DiffusionModel
from .mechanics import MechanicsModel
from .morphology import MorphologyModel
from .motility import MotilityModel
from .reaction import ReactionModel
from .secretion import SecretionModel
from .split import SplitModel
from .split_prob import SplitProbModel


class Model(eqx.Module):
    """The main morphix model.

    Args:
        max_num_cells:

            The maximum number of simulated cells. Once this number is reached,
            cells will no longer divide.

        cell_state_dims:

            The size of the cell state vector.

        num_molecules:

            The number of (types of) molecules that can be diffused by a cell.

        delta_t:

            Time between simulation steps. Affects the mechanical simulation.

        motility_model:

            A model that predicts how cells move from their cell state.

        split_prob_model:

            A model that predicts the probability of a split (or cell division).

        split_model:

            A model that predicts how to split a cell (cell states, radii, and
            division plane).

        mechanics_model:

            The mechanical model for cell-cell interactions.

        morphology_model:

            A model that predicts the rest shape of a cell from its state.

        secretion_model:

            A model that predicts which molecules to secret (and at which
            concentration) given a cell state.

        diffusion_model:

            A model to compute how molecules diffuse in space.

        reaction_model:

            A model that updates the internal cell state given the previous
            state and extracellular molecule concentrations.

        rl_discount_gamma:

            Reinforcement learning hyperparameter to control the rate of
            discounting future rewards.

        entropy_regularizer:

            The weight of a regularizer that aims to keep the entropy of split
            probabilities high. Increase this value to encourage exploration in
            early training iterations.

        direct_loss_weight:

            The weight of the "direct loss", i.e., the position loss without
            the reinforcement learning objective.

        key:

            A JAX random key for initialization.

        initial_cell_positions:

            An optional array of shape `(n, d)` of the initial positions of `n`
            cells. If not given, the model will start with a single cell at
            position `[0.0, 0.0, 0.0]`.

        initial_cell_radius:

            The (mean) radius of the initial cells, which are spheres. This is
            a learnable parameter.

        sh_degree:

            The maximal degree of the spherical harmonics used to represent
            cell morphologies. A degree of 0 corresponds to spherical cells.
    """

    # simulation parameters
    max_num_cells: int
    cell_state_dims: int
    num_molecules: int
    delta_t: float
    num_initial_cells: int
    sh_degree: int
    initial_cell_states: jax.Array
    initial_cell_positions: jax.Array
    initial_cell_radius: jax.Array
    # models
    motility_model: MotilityModel
    split_prob_model: SplitProbModel
    split_model: SplitModel
    mechanics_model: MechanicsModel
    morphology_model: MorphologyModel
    secretion_model: SecretionModel
    diffusion_model: DiffusionModel
    reaction_model: ReactionModel
    # learning parameters
    rl_discount_gamma: float
    entropy_regularizer: float
    direct_loss_weight: float

    def __init__(
        self,
        max_num_cells: int,
        cell_state_dims: int,
        num_molecules: int,
        delta_t: float,
        motility_model: MotilityModel,
        split_prob_model: SplitProbModel,
        split_model: SplitModel,
        mechanics_model: MechanicsModel,
        morphology_model: MorphologyModel,
        secretion_model: SecretionModel,
        diffusion_model: DiffusionModel,
        reaction_model: ReactionModel,
        rl_discount_gamma: float,
        entropy_regularizer: float,
        direct_loss_weight: float,
        key: jax.Array,
        initial_cell_positions: jax.Array | None = None,
        initial_cell_radius: float = 1.0,
        sh_degree: int = 4,
    ):
        # hyperparameters

        self.max_num_cells = max_num_cells
        self.cell_state_dims = cell_state_dims
        self.num_molecules = num_molecules
        self.sh_degree = sh_degree
        self.delta_t = float(delta_t)
        self.rl_discount_gamma = float(rl_discount_gamma)
        self.entropy_regularizer = float(entropy_regularizer)
        self.direct_loss_weight = float(direct_loss_weight)

        # sub-models

        self.motility_model = motility_model
        self.split_prob_model = split_prob_model
        self.split_model = split_model
        self.mechanics_model = mechanics_model
        self.morphology_model = morphology_model
        self.secretion_model = secretion_model
        self.diffusion_model = diffusion_model
        self.reaction_model = reaction_model

        # initial state

        self.num_initial_cells = (
            1 if initial_cell_positions is None else initial_cell_positions.shape[0]
        )
        self.initial_cell_states = jax.random.uniform(
            key=key, shape=(max_num_cells, cell_state_dims)
        )
        self.initial_cell_radius = jnp.array(initial_cell_radius, dtype=jnp.float32)
        self.initial_cell_positions = jnp.zeros(
            (self.max_num_cells, self.motility_model.spatial_dims),
            dtype=jnp.float32,
        )
        if initial_cell_positions is not None:
            self.initial_cell_positions = self.initial_cell_positions.at[
                : self.num_initial_cells
            ].set(initial_cell_positions)

    def initialize_cells(self, key, extended_attributes=False):
        empty = jnp.zeros((), dtype=jnp.float32)

        if extended_attributes:
            extended_attrs = {
                "volume_ratio": jnp.zeros((self.max_num_cells,), dtype=jnp.float32),
                "division_plane": jnp.zeros(
                    (self.max_num_cells, self.motility_model.spatial_dims),
                    dtype=jnp.float32,
                ),
            }
        else:
            extended_attrs = {}

        cells = Cell(
            position=self.initial_cell_positions,
            morphology=harmonics.sphere(
                self.initial_cell_radius
                * jnp.ones((self.max_num_cells,), dtype=jnp.float32),
                self.sh_degree,
            ),
            state=self.initial_cell_states,
            secretion=jnp.zeros(
                (self.max_num_cells, self.num_molecules), dtype=jnp.float32
            ),
            concentration=jnp.zeros(
                (self.max_num_cells, self.num_molecules), dtype=jnp.float32
            ),
            parent=(
                (-jnp.ones((self.max_num_cells,), dtype=jnp.int16))
                .at[: self.num_initial_cells]
                .set(0)
            ),
            # filled in below
            p_split=empty,
            # filled in below
            split=empty,
            motility_force=jnp.zeros(
                (self.max_num_cells, self.motility_model.spatial_dims),
                dtype=jnp.float32,
            ),
            mechanical_force=jnp.zeros(
                (self.max_num_cells, self.motility_model.spatial_dims),
                dtype=jnp.float32,
            ),
            morphology_force=jnp.zeros(
                (self.max_num_cells, harmonics.num_coefficients(self.sh_degree)),
                dtype=jnp.float32,
            ),
            # filled in below
            rest_morphology=empty,
            **extended_attrs,
        )

        # initial positions
        cells = self.motility_model(cells, extended_attributes)

        # initial rest shapes
        cells = self.morphology_model(cells, extended_attributes)

        # initial split decisions
        cells = self.split_prob_model(cells, key, extended_attributes)

        return cells

    def partition(self):
        """Partition the model into (parameters, static)."""
        return eqx.partition(self, eqx.is_inexact_array)

    def hyperparameters(self):
        """Return a dictionary of hyperparameters needed to create a similar model."""
        return {
            "max_num_cells": self.max_num_cells,
            "cell_state_dims": self.cell_state_dims,
            "num_molecules": self.num_molecules,
            "sh_degree": self.sh_degree,
            "delta_t": self.delta_t,
            "rl_discount_gamma": self.rl_discount_gamma,
            "entropy_regularizer": self.entropy_regularizer,
            "direct_loss_weight": self.direct_loss_weight,
        }
