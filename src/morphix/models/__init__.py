import jax
import jax.numpy as jnp

from .diffusion import DiffusionModel
from .mechanics import MechanicsModel
from .model import Model
from .morphology import MorphologyModel
from .motility import MotilityModel
from .reaction import ReactionModel
from .secretion import SecretionModel
from .split import SplitModel
from .split_prob import SplitProbModel


def create_model(
    key,
    max_num_cells,
    cell_state_dims,
    num_molecules,
    delta_t,
    exploration_eps=0.0,
    morse_well_width=1.0,
    morse_well_depth=1.0,
    rl_discount_gamma=0.9,
    entropy_regularizer=0.0,
    direct_loss_weight=0.1,
    initial_cell_positions=None,
    initial_cell_radius=1.0,
    sh_degree=4,
    morphology_stiffness=1.0,
    morphology_mobility=1.0,
    max_deformation=0.9,
    active_deformation=0.5,
    num_contact_samples=128,
    contact_smoothness=0.05,
):
    key1, key2, key3, key4, key5, key6 = jax.random.split(key, 6)

    motility_model = MotilityModel(
        cell_state_dims,
        cell_state_dims * 2,
        3,
        key=key1,
    )
    split_prob_model = SplitProbModel(
        cell_state_dims,
        cell_state_dims * 2,
        eps=exploration_eps,
        key=key2,
    )

    split_model = SplitModel(
        cell_state_dims,
        3,
        cell_state_dims * 2,
        key=key3,
    )

    mechanics_model = MechanicsModel(
        morse_well_width,
        morse_well_depth,
        morphology_stiffness=morphology_stiffness,
        morphology_mobility=morphology_mobility,
        max_deformation=max_deformation,
        num_contact_samples=num_contact_samples,
        contact_smoothness=contact_smoothness,
    )
    morphology_model = MorphologyModel(
        cell_state_dims,
        cell_state_dims * 2,
        sh_degree,
        # derived from `key` without changing the keys of the other models
        key=jax.random.fold_in(key, 7),
        active_deformation=active_deformation,
    )

    secretion_model = SecretionModel(
        num_molecules, cell_state_dims, cell_state_dims * 2, key4
    )
    diffusion_model = DiffusionModel(
        diffusion_coefs=jnp.ones(num_molecules),
        degradation_rates=jnp.ones(num_molecules),
    )
    reaction_model = ReactionModel(
        cell_state_dims, num_molecules, hidden_dims=cell_state_dims * 2, key=key5
    )

    model = Model(
        max_num_cells=max_num_cells,
        cell_state_dims=cell_state_dims,
        num_molecules=num_molecules,
        delta_t=delta_t,
        motility_model=motility_model,
        split_prob_model=split_prob_model,
        split_model=split_model,
        mechanics_model=mechanics_model,
        morphology_model=morphology_model,
        secretion_model=secretion_model,
        diffusion_model=diffusion_model,
        reaction_model=reaction_model,
        rl_discount_gamma=rl_discount_gamma,
        entropy_regularizer=entropy_regularizer,
        direct_loss_weight=direct_loss_weight,
        key=key6,
        initial_cell_positions=initial_cell_positions,
        initial_cell_radius=initial_cell_radius,
        sh_degree=sh_degree,
    )
    return model
