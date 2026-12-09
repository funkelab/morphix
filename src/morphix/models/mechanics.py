import equinox as eqx

from ..cell import Cell
from ..mechanics import harmonic_morse_force, relax_morphology


class MechanicsModel(eqx.Module):
    """Mechanical interactions between cells.

    Args:
        morse_well_width:

            The width of the Morse potential between cell surfaces.

        morse_well_depth:

            The depth of the Morse potential between cell surfaces.

        morphology_stiffness:

            Strength of the elastic forces that pull the morphology of a cell
            towards its rest shape.

        morphology_mobility:

            How quickly the morphology of a cell follows the forces acting on
            it (the mobility of cell positions is 1).

        max_deformation:

            Maximal relative deviation of the radial extent of a cell from its
            mean radius, in `[0, 1)`.

        num_contact_samples:

            The number of points on the surface of each cell that are used to
            find where cells touch or overlap.

        contact_smoothness:

            How smoothly contacts between cells are resolved, relative to the
            radius of the cells (see `morphix.mechanics.contact_gaps`).
    """

    morse_well_width: float
    morse_well_depth: float
    morphology_stiffness: float
    morphology_mobility: float
    max_deformation: float
    num_contact_samples: int
    contact_smoothness: float

    def __init__(
        self,
        morse_well_width,
        morse_well_depth,
        morphology_stiffness=1.0,
        morphology_mobility=1.0,
        max_deformation=0.9,
        num_contact_samples=128,
        contact_smoothness=0.05,
    ):
        self.morse_well_width = float(morse_well_width)
        self.morse_well_depth = float(morse_well_depth)
        self.morphology_stiffness = float(morphology_stiffness)
        self.morphology_mobility = float(morphology_mobility)
        self.max_deformation = float(max_deformation)
        self.num_contact_samples = int(num_contact_samples)
        self.contact_smoothness = float(contact_smoothness)

    def __call__(self, cells: Cell, extended_attributes: bool = False):
        # inactive cells are masked out
        force, morphology_force = harmonic_morse_force(
            cells.position,
            cells.morphology,
            cells.active,
            well_width=self.morse_well_width,
            well_depth=self.morse_well_depth,
            num_samples=self.num_contact_samples,
            smoothness=self.contact_smoothness,
        )
        return cells.replace(mechanical_force=force, morphology_force=morphology_force)

    def update_morphology(self, cells: Cell, delta_t: float) -> Cell:
        """Deform cells according to the forces acting on their morphology."""
        morphology = relax_morphology(
            cells.morphology,
            cells.morphology_force,
            cells.rest_morphology,
            delta_t,
            mobility=self.morphology_mobility,
            stiffness=self.morphology_stiffness,
            max_deformation=self.max_deformation,
        )
        return cells.replace(morphology=morphology)
