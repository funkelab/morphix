"""Controls for the parameters of the mechanical model."""

from dataclasses import dataclass

import equinox as eqx
import jax.numpy as jnp
from PyQt5.QtCore import QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..simulation import simulate


@dataclass(frozen=True)
class Parameter:
    """A parameter of the mechanical model that can be changed in the GUI."""

    name: str
    label: str
    tooltip: str
    minimum: float
    maximum: float
    step: float
    decimals: int


MECHANICS_PARAMETERS = (
    Parameter(
        "contact_stiffness",
        "contact stiffness",
        "Energy per volume of the overlap of two cells (repulsion).",
        0.0,
        10.0,
        0.01,
        4,
    ),
    Parameter(
        "contact_adhesion",
        "contact adhesion",
        "Energy per area of the contact between two cells (attraction).",
        0.0,
        1.0,
        0.0005,
        4,
    ),
    Parameter(
        "adhesion_range",
        "adhesion range",
        "Distance between cell surfaces from which on cells attract each other.",
        0.01,
        10.0,
        0.05,
        3,
    ),
    Parameter(
        "contact_angle",
        "contact angle",
        "Half-angle (in radians) of the caps over which cell surfaces are "
        "averaged to measure the gap between two cells.",
        0.0,
        1.5,
        0.05,
        3,
    ),
    Parameter(
        "morphology_stiffness",
        "morphology stiffness",
        "Strength of the forces that pull a cell towards its rest shape.",
        0.0,
        100.0,
        0.01,
        4,
    ),
    Parameter(
        "morphology_mobility",
        "morphology mobility",
        "How quickly the shape of a cell follows the forces acting on it.",
        0.0,
        100.0,
        0.1,
        3,
    ),
    Parameter(
        "max_deformation",
        "max deformation",
        "Maximal relative deviation of the radial extent of a cell from its "
        "mean radius.",
        0.0,
        0.99,
        0.05,
        3,
    ),
)

# parameters that are needed as python values when the simulation is compiled
# (changing them triggers a recompilation, changing the others does not)
STATIC_PARAMETERS = ("contact_angle",)


def get_mechanics_parameters(model) -> dict[str, float]:
    """Get the parameters of the mechanical model of a model."""
    return {
        parameter.name: float(getattr(model.mechanics_model, parameter.name))
        for parameter in MECHANICS_PARAMETERS
    }


def set_mechanics_parameters(model, parameters: dict[str, float]):
    """Return a copy of a model with changed parameters of the mechanical model."""
    mechanics_model = model.mechanics_model
    for name, value in parameters.items():
        if name in STATIC_PARAMETERS:
            value = float(value)
        else:
            value = jnp.asarray(value, dtype=jnp.float32)
        mechanics_model = eqx.tree_at(
            lambda m, name=name: getattr(m, name), mechanics_model, value
        )
    return eqx.tree_at(lambda m: m.mechanics_model, model, mechanics_model)


class SimulationThread(QThread):
    """Runs a simulation with changed mechanical parameters in the background.

    Emits `simulated(index, parameters, lineage)` when done, or `failed(index,
    parameters, message)`.
    """

    simulated = pyqtSignal(int, object, object)
    failed = pyqtSignal(int, object, str)

    def __init__(self, index, model, parameters, num_timesteps, key, parent=None):
        super().__init__(parent)
        self.index = index
        self.model = model
        self.parameters = dict(parameters)
        self.num_timesteps = num_timesteps
        self.key = key

    def run(self):
        try:
            lineage = simulate(
                set_mechanics_parameters(self.model, self.parameters),
                num_timesteps=self.num_timesteps,
                key=self.key,
                extended_attributes=True,
            )
            # wait for the result here, not in the GUI thread
            lineage.position.block_until_ready()
        except Exception as e:
            self.failed.emit(self.index, self.parameters, f"{type(e).__name__}: {e}")
            return
        self.simulated.emit(self.index, self.parameters, lineage)


class ParameterPanel(QWidget):
    """A panel to change the parameters of the mechanical model.

    Emits `changed(name, value)` when the user changes a parameter and
    `reset()` when the user asks for the parameters of the model.
    """

    changed = pyqtSignal(str, float)
    reset = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout()
        self.setLayout(layout)

        layout.addWidget(QLabel("<b>Mechanical model</b>"))
        form = QFormLayout()
        layout.addLayout(form)
        self.spin_boxes = {}
        for parameter in MECHANICS_PARAMETERS:
            spin_box = QDoubleSpinBox()
            spin_box.setDecimals(parameter.decimals)
            spin_box.setRange(parameter.minimum, parameter.maximum)
            spin_box.setSingleStep(parameter.step)
            # report a typed value when done, not after each digit
            spin_box.setKeyboardTracking(False)
            spin_box.setToolTip(parameter.tooltip)
            spin_box.valueChanged.connect(
                lambda value, name=parameter.name: self.changed.emit(name, value)
            )
            form.addRow(parameter.label, spin_box)
            self.spin_boxes[parameter.name] = spin_box

        self.reset_button = QPushButton("Reset to checkpoint")
        self.reset_button.setToolTip(
            "Use the parameters stored in the checkpoints again."
        )
        self.reset_button.clicked.connect(self.reset.emit)
        layout.addWidget(self.reset_button)

        self.status = QLabel("")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        # no known duration: show a busy indicator
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setVisible(False)
        layout.addWidget(self.progress)
        layout.addStretch(1)

    def set_values(self, parameters: dict[str, float], changed=()):
        """Show parameters, without reporting them as changed by the user.

        Parameters in `changed` are marked as different from the checkpoint.
        """
        for name, spin_box in self.spin_boxes.items():
            spin_box.blockSignals(True)
            spin_box.setValue(parameters[name])
            spin_box.blockSignals(False)
            font = spin_box.font()
            font.setBold(name in changed)
            spin_box.setFont(font)
        self.reset_button.setEnabled(len(changed) > 0)

    def values(self) -> dict[str, float]:
        return {name: spin_box.value() for name, spin_box in self.spin_boxes.items()}

    def set_status(self, text: str, busy: bool = False):
        self.status.setText(text)
        self.progress.setVisible(busy)
