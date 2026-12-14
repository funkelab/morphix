import equinox as eqx

from ..cell import Cell
from ..mechanics import contact_force, relax_morphology


class MechanicsModel(eqx.Module):
    """Mechanical interactions between cells.

    Cells in contact repel each other with an energy proportional to the
    volume of their overlap, and adhere to each other with an energy
    proportional to the area of their contact (see
    `morphix.mechanics.contact_potential`). The resulting forces move and
    deform the cells.

    Args:
        contact_stiffness:

            The energy per volume of the overlap of two cells.

        contact_adhesion:

            The energy per area of the contact between two cells.

        adhesion_range:

            The distance between cell surfaces from which on cells attract
            each other.

        contact_angle:

            The half-angle (in radians) of the caps over which cell surfaces
            are averaged to measure the gap between two cells.

        morphology_stiffness:

            Strength of the elastic forces that pull the morphology of a cell
            towards its rest shape.

        morphology_mobility:

            How quickly the morphology of a cell follows the forces acting on
            it (the mobility of cell positions is 1).

        max_deformation:

            Maximal relative deviation of the radial extent of a cell from its
            mean radius, in `[0, 1)`.
    """

    contact_stiffness: float
    contact_adhesion: float
    adhesion_range: float
    contact_angle: float
    morphology_stiffness: float
    morphology_mobility: float
    max_deformation: float

    def __init__(
        self,
        contact_stiffness,
        contact_adhesion,
        adhesion_range,
        contact_angle=0.75,
        morphology_stiffness=1.0,
        morphology_mobility=1.0,
        max_deformation=0.9,
    ):
        self.contact_stiffness = float(contact_stiffness)
        self.contact_adhesion = float(contact_adhesion)
        self.adhesion_range = float(adhesion_range)
        self.contact_angle = float(contact_angle)
        self.morphology_stiffness = float(morphology_stiffness)
        self.morphology_mobility = float(morphology_mobility)
        self.max_deformation = float(max_deformation)

    def __call__(self, cells: Cell, extended_attributes: bool = False):
        # inactive cells are masked out
        force, morphology_force = contact_force(
            cells.position,
            cells.morphology,
            cells.active,
            stiffness=self.contact_stiffness,
            adhesion=self.contact_adhesion,
            adhesion_range=self.adhesion_range,
            angle=self.contact_angle,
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
