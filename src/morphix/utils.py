import json
import os
import pickle

import equinox as eqx
import jax
import jax.numpy as jnp
from rich import print as rprint

from . import harmonics
from .cell import Cell
from .models import create_model
from .simulation import simulation_step


def save_lineage(filename, lineage):
    """Save a whole lineage to file."""
    with open(filename, "wb") as file:
        pickle.dump(lineage, file)


def load_lineage(filename):
    """Read a lineage from file."""
    with open(filename, "rb") as file:
        return pickle.load(file)


def load_lineage_json(filename, max_num_cells, num_timesteps, sh_degree=0):
    """Load a lineage from a JSON file.

    Cells in the JSON are spheres, their morphology will be represented by
    spherical harmonics coefficients up to `sh_degree`.
    """
    with open(filename) as f:
        lineage = json.load(f)[:num_timesteps]

    # always in the JSON:
    positions = [[cell["pos"] for cell in frame] for frame in lineage]
    parents = [[cell["parent"] for cell in frame] for frame in lineage]

    # optional attributes:
    radius = [
        [cell["radius"] if "radius" in cell else 1.0 for cell in frame]
        for frame in lineage
    ]

    num_cells = max([len(ps) for ps in positions])
    if num_cells > max_num_cells:
        raise RuntimeError(
            f"lineage JSON contains {num_cells} cells, "
            f"but max_num_cells is {max_num_cells}"
        )

    # pad for inactive cells
    positions = [p + [[0, 0, 0]] * (max_num_cells - len(p)) for p in positions]
    parents = [p + [-1] * (max_num_cells - len(p)) for p in parents]
    radius = [r + [1.0] * (max_num_cells - len(r)) for r in radius]

    # turn into jax arrays
    positions = jnp.array(positions, dtype=jnp.float32)
    parents = jnp.array(parents, dtype=jnp.int16)
    radius = jnp.array(radius, dtype=jnp.float32)

    num_timesteps, num_cells = positions.shape[:2]

    return Cell(
        position=positions,
        parent=parents,
        morphology=harmonics.sphere(radius, sh_degree),
        state=jnp.zeros((num_timesteps, num_cells, 1), dtype=jnp.float32),
        secretion=jnp.zeros((num_timesteps, num_cells, 1), dtype=jnp.float32),
        concentration=jnp.zeros((num_timesteps, num_cells, 1), dtype=jnp.float32),
        p_split=jnp.zeros((num_timesteps, num_cells), dtype=jnp.float32),
        split=jnp.zeros((num_timesteps, num_cells), dtype=jnp.bool),
        motility_force=jnp.zeros((num_timesteps, num_cells, 3), dtype=jnp.float32),
        mechanical_force=jnp.zeros((num_timesteps, num_cells, 3), dtype=jnp.float32),
    )


def save_model(filename, model):
    """Save a model to file."""
    # make sure the output directory exists:
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "wb") as file:
        file.write((json.dumps(model.hyperparameters()) + "\n").encode())
        eqx.tree_serialise_leaves(file, model)


def load_model(filename):
    """Read a model from file."""
    key = jax.random.key(0)
    with open(filename, "rb") as file:
        hyperparameters = json.loads(file.readline().decode())
        model_skeleton = create_model(
            key=key,
            **hyperparameters,
        )
        return eqx.tree_deserialise_leaves(file, model_skeleton)


def print_color_values(
    prefix,
    values,
    min_value=0.0,
    max_value=1.0,
    max_elements=None,
    from_color=(100, 100, 100),
    to_color=(200, 200, 200),
):
    """Print (array) values with a color depending on the value."""
    if values is None:
        return
    is_array = True
    truncated = False
    if isinstance(values, jax.Array) and len(values.shape) > 0:
        values = [float(v.item()) for v in values]
    else:
        values = [values]
        is_array = False
    if max_elements and len(values) > max_elements:
        truncated = True
        values = values[:max_elements]
    if max_value - min_value < 1e-4:
        max_value = min_value + 1.0
    rprint(prefix, end="")
    if is_array:
        print("[", end="")

    def color(value):
        if jnp.isnan(value):
            v = 0
        else:
            v = (value - min_value) / (max_value - min_value)
        r = int(v * to_color[0] + (1.0 - v) * from_color[0])
        g = int(v * to_color[1] + (1.0 - v) * from_color[1])
        b = int(v * to_color[2] + (1.0 - v) * from_color[2])
        return f"rgb({r},{g},{b})"

    rprint(
        " ".join(f"[{color(v)}]{v:.2f}[/]" for v in values),
        end="",
    )

    if is_array:
        if truncated:
            print(" ...", end="")
        print("]", end="")
        if truncated:
            v_min = min(values)
            v_max = max(values)
            rprint(
                " min/max = "
                f"[{color(v_min)}]{v_min:.2f}[/],[{color(v_max)}]{v_max:.2f}[/]"
            )
    print()


def print_cells(cells: Cell, i=None, limit=None):
    """Pretty print cells."""
    dims = len(cells.parent.shape)

    min_pos = cells.position.min().item()
    max_pos = cells.position.max().item()

    min_state = cells.state.min().item()
    max_state = cells.state.max().item()

    min_sec = cells.secretion.min().item()
    max_sec = cells.secretion.max().item()

    with jnp.printoptions(precision=2, floatmode="fixed", threshold=3, suppress=True):

        def print_callback(cell):
            if i is not None:
                cell_id = f" {i}"
            else:
                cell_id = ""
            if cell.active:
                print_color_values(
                    f"Cell{cell_id} at ",
                    cell.position,
                    min_value=min_pos,
                    max_value=max_pos,
                )
                print_color_values(
                    "\tradius     : ",
                    cell.radius,
                )
                print_color_values(
                    "\tmorphology : ",
                    cell.morphology,
                    min_value=-1.0,
                    max_value=1.0,
                    max_elements=9,
                )
                print_color_values(
                    "\tmot. force : ",
                    cell.motility_force,
                    min_value=-1.0,
                    max_value=1.0,
                )
                print_color_values(
                    "\tmec. force : ",
                    cell.mechanical_force,
                    min_value=-1.0,
                    max_value=1.0,
                )
                print_color_values(
                    "\tvol ratio  : ",
                    cell.volume_ratio,
                    min_value=-1.0,
                    max_value=1.0,
                )
                print_color_values(
                    "\tdiv plane  : ",
                    cell.division_plane,
                    min_value=-1.0,
                    max_value=1.0,
                )
                print_color_values(
                    "\tstate      : ",
                    cell.state,
                    min_value=min_state,
                    max_value=max_state,
                    max_elements=5,
                    from_color=(69, 125, 255),
                    to_color=(23, 200, 41),
                )
                print_color_values(
                    "\tsecretion  : ",
                    cell.secretion,
                    min_value=min_sec,
                    max_value=max_sec,
                    max_elements=5,
                    from_color=(131, 23, 41),
                    to_color=(255, 69, 125),
                )
                print_color_values(
                    "\tp(split)   : ",
                    cell.p_split,
                    from_color=(255, 0, 0),
                    to_color=(0, 255, 0),
                )
                rprint(
                    "\tsplit?     :",
                    cell.split,
                )
                rprint(
                    "\tparent     :",
                    cell.parent,
                )

        if dims == 0:
            jax.debug.callback(print_callback, cells)
        else:
            num_cells = len(cells.parent)
            if not limit:
                limit = num_cells
            for i in range(limit):
                print_cells(jax.tree.map(lambda a: a[i], cells), i)
            if num_cells > limit:
                jax.debug.print("(and {} more)", num_cells - limit)


def print_simulation(model, num_timesteps, key, limit_cells=None):
    """Run a simulation and pretty-print each timestep."""
    subkey, key = jax.random.split(key, 2)
    cells = model.initialize_cells(subkey, extended_attributes=True)
    print()
    print()
    for t in range(num_timesteps):
        print(f"----- {t=}:")
        print_cells(cells, limit=limit_cells)
        subkey, key = jax.random.split(key, 2)
        cells = simulation_step(cells, model, subkey, extended_attributes=True)
