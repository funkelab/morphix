from collections.abc import Callable

import numpy as np
import pygfx as gfx
import spatial_graph as sg

from ..cell import Cell
from .colors import random_colors, states_to_rgb
from .meshes import MorphologyMesher


class Scene(gfx.Scene):
    """A pygfx scene to show a single time step.

    Args:
        lineage:

            The lineage to show.

        delta_t:

            The time difference between time steps. Used to show the effective
            forces per time step.

        inactive_cell_opacity:

            Set to a value >0 to show inactive cells.

        grid_y:

            The height of the grid. Defaults to one unit below the cells.

        state_color_fn:

            A function to map cell states to RGB colors.

        color:

            If given, show all cells in this color instead of coloring them by
            their state.

        radius_scale:

            A factor to apply to the radii of the cells. This affects only the
            visualization.

        label:

            A text to show above the cells.

        show_secretions:

            Whether to show the secretion of molecules as blobs around the
            cells. The size of a blob is proportional to the amount secreted.
            Sizes are scaled such that the largest secretion in the lineage
            is shown as a blob of 1.5 times the radius of the largest cell.

        cell_opacity:

            The opacity of the meshes showing the cell morphologies.

        mesh_subdivisions:

            The resolution of the meshes showing the cell morphologies (the
            number of triangles per cell is `20 * 4**mesh_subdivisions`).
    """

    def __init__(
        self,
        lineage: Cell,
        delta_t: float = 1.0,
        inactive_cell_opacity: float = 0.0,
        grid_y: float | None = None,
        state_color_fn: Callable | None = None,
        color: tuple[float, float, float] | None = None,
        radius_scale: float = 1.0,
        label: str | None = None,
        show_secretions: bool = True,
        cell_opacity: float = 0.6,
        mesh_subdivisions: int = 3,
    ):
        super().__init__()

        if radius_scale != 1.0:
            lineage = lineage.replace(radius=lineage.radius * radius_scale)

        self.lineage = lineage
        self.num_timesteps = lineage.parent.shape[0]
        self.max_num_cells = lineage.parent.shape[1]
        self.num_molecules = lineage.secretion.shape[2]

        self.graph = self._create_lineage_graph(lineage)
        self.inactive_cell_opacity = inactive_cell_opacity
        self.cell_opacity = cell_opacity
        self.show_secretions = show_secretions
        # factor to get from secretion values to blob sizes
        active = np.asarray(lineage.active)
        max_secretion = float(np.asarray(lineage.secretion)[active].max(initial=0.0))
        max_radius = float(np.asarray(lineage.radius)[active].max(initial=1.0))
        self.secretion_scale = (
            1.5 * max_radius / max_secretion if max_secretion > 0 else 1.0
        )
        self.delta_t = delta_t
        self.mesher = MorphologyMesher(mesh_subdivisions)
        self.bb_min, self.bb_max = self._compute_bounding_box()

        if color is not None:
            self.colors = np.tile(
                np.array(color, dtype=np.float32),
                (self.num_timesteps * self.max_num_cells, 1),
            )
        else:
            if state_color_fn is None:
                # default: use UMAP projection for state colors
                def state_color_fn(s):
                    return states_to_rgb(np.array(s))

            self.colors = state_color_fn(
                lineage.state.reshape(-1, lineage.state.shape[-1])
            )
        self.bg_dark = (0, 0, 0)
        self.bg_light = (1, 1, 1)
        self.highlight_color = (1, 0.3, 0.8)
        self.hover_color = (0.8, 0.7, 0.8)
        self.molecule_colors = random_colors(self.num_molecules)

        ######################
        # add scene elements #
        ######################

        # background color
        self.background = gfx.Background.from_color(self.bg_dark)
        self.dark_bg = True

        # grid below cells
        self.grid = gfx.Grid(
            None,
            gfx.GridMaterial(
                major_step=1,
                minor_step=0.1,
                thickness_space="world",
                major_thickness=0.01,
                minor_thickness=0.001,
                infinite=True,
            ),
            orientation="xz",
        )
        light = gfx.DirectionalLight(color="white", intensity=5)
        light.local.position = (5, 10, 5)

        self.objects = gfx.Scene()
        self.cached_cells = {}
        self.cached_secretions = {}
        self.cached_highlights = {}
        self.hovers = None

        self.add(self.background)
        self.add(self.grid)
        self.add(gfx.AmbientLight(intensity=1.0))
        self.add(light)
        self.add(self.objects)
        self.label = None
        if label is not None:
            self.label = gfx.Text(text=label, screen_space=True, font_size=20)
            self.label.local.position = (0.0, 5.0, 0.0)
            self.add(self.label)

        self.grid.local.y = grid_y if grid_y is not None else self.bb_min[1] - 1.0
        self.highlight = None
        self.hover_nodes = []
        self.hover_distances = []
        self.set_timestep(0)

    @property
    def bounding_box(self):
        return self.bb_min, self.bb_max

    def set_timestep(self, t):
        self.t = t
        self.hover_nodes = []
        self._update_objects()

    def set_highlight(self, index=None):
        """Highlight a cell in the current time step by its index."""
        self.highlight = index
        self._update_objects()

    def set_hover(self, origin, direction):
        hover_pos = np.array([self.t, *origin], dtype="float32")
        hover_dir = np.array([0, *direction], dtype="float32")
        nodes, distances = self.graph.query_nearest_nodes(
            hover_pos, hover_dir, k=100, return_distances=True
        )
        in_timestep = self.graph.node_attrs[nodes].position[:, 0] == self.t
        self.hover_nodes = nodes[in_timestep]
        self.hover_distances = distances[in_timestep]
        self._update_objects()

    def clear_cache(self):
        """Free the objects that were created for time steps shown so far."""
        self.cached_cells.clear()
        self.cached_secretions.clear()
        self.cached_highlights.clear()

    def set_show_secretions(self, show: bool):
        self.show_secretions = show
        self._update_objects()

    def toggle_bg(self):
        self.dark_bg = not self.dark_bg

        assert isinstance(self.background.material, gfx.materials.BackgroundMaterial)
        if self.dark_bg:
            self.background.material.set_colors(self.bg_dark)
        else:
            self.background.material.set_colors(self.bg_light)

    def _create_lineage_graph(self, lineage: Cell):
        graph = sg.SpatialGraph(
            ndims=4,
            node_dtype="uint64",
            node_attr_dtypes={"position": "float32[4]", "radius": "float32"},
            position_attr="position",
            directed=True,
        )

        for t in range(self.num_timesteps):
            active = lineage.active[t]
            positions = lineage.position[t, active]
            positions = np.insert(positions, 0, t, axis=1)  # prepend time
            radii = np.array(lineage.radius[t, active])
            nodes = np.arange(
                t * self.max_num_cells,
                t * self.max_num_cells + active.sum(),
                dtype="uint64",
            )
            graph.add_nodes(nodes, position=positions, radius=radii)

        return graph

    def _update_objects(self):
        self.objects.clear()
        self.objects.add(*self._get_cells())
        self.objects.add(*self._get_highlights())
        self.objects.add(*self._get_hovers())
        if self.show_secretions:
            self.objects.add(*self._get_secretions())

    def _compute_bounding_box(self):
        active = self.lineage.active
        positions = np.asarray(self.lineage.position[active]).reshape(-1, 3)
        # largest radial extent of each cell
        extents = self.mesher.radii(self.lineage.morphology[active]).max(axis=-1)
        mins = (positions - extents.reshape(-1, 1)).min(axis=0)
        maxs = (positions + extents.reshape(-1, 1)).max(axis=0)
        return mins, maxs

    def _create_cell_mesh(self, morphology, position, color, opacity):
        """Create a transparent mesh approximating the morphology of a cell."""
        material = gfx.MeshPhongMaterial(
            color=color,
            opacity=opacity,
            alpha_mode="blend",
            shininess=100,
            side="front",
        )
        mesh = gfx.Mesh(self.mesher.geometry(morphology), material)
        mesh.local.position = position
        return mesh

    def _get_cells(self):
        t = self.t
        if t in self.cached_cells:
            return self.cached_cells[t]

        position = self.lineage.position[t]
        morphologies = np.asarray(self.lineage.morphology[t])
        parents = self.lineage.parent[t]
        active = self.lineage.active[t]
        num_cells = position.shape[0]

        cell_meshes = []
        parent_lines = []
        motility_force_lines = []
        mechanical_force_lines = []

        # draw each cell
        for i in range(num_cells):
            if not active[i] and self.inactive_cell_opacity <= 0.0:
                continue
            color = self.colors[t * num_cells + i]
            mesh = self._create_cell_mesh(
                morphologies[i],
                position[i],
                color=color if active[i] else (1.0, 1.0, 1.0),
                opacity=self.cell_opacity if active[i] else self.inactive_cell_opacity,
            )
            mesh.render_order = 1 if active[i] else 2
            cell_meshes.append(mesh)

        # draw lines from each cell to its parent in previous timestep
        if t > 0:
            prev_position = np.asarray(self.lineage.position[t - 1], dtype=np.float32)
            segs = []
            for i in range(num_cells):
                parent_index = int(parents[i])
                if parent_index >= 0 and parent_index < prev_position.shape[0]:
                    child = position[i]
                    parent = prev_position[parent_index]
                    segs.append(child)
                    segs.append(parent)
                    # interrupt line
                    segs.append([np.nan, np.nan, np.nan])
            if segs:
                segs = np.asarray(segs, dtype=np.float32)
                geometry = gfx.Geometry()
                buf = gfx.Buffer(segs)
                geometry.positions = buf
                material = gfx.LineMaterial(
                    color=(0.8, 0.2, 0.2), thickness=2.0, opacity=0.5
                )
                lines = gfx.Line(geometry, material)
                parent_lines.append(lines)

            # draw force lines
            if self.lineage.motility_force is not None:
                motility_segs = []
                mechanical_segs = []
                for i in range(num_cells):
                    if not active[i]:
                        continue
                    motility = self.lineage.motility_force[t, i] * self.delta_t
                    mechanical = self.lineage.mechanical_force[t, i] * self.delta_t
                    parent_index = int(parents[i])
                    origin = prev_position[parent_index]
                    motility_segs.append(origin)
                    motility_segs.append(origin + motility)
                    motility_segs.append([np.nan, np.nan, np.nan])
                    mechanical_segs.append(origin)
                    mechanical_segs.append(origin + mechanical)
                    mechanical_segs.append([np.nan, np.nan, np.nan])
                motility_segs = np.asarray(motility_segs, dtype=np.float32)
                mechanical_segs = np.asarray(mechanical_segs, dtype=np.float32)
                geometry = gfx.Geometry()
                buf = gfx.Buffer(motility_segs)
                geometry.positions = buf
                material = gfx.LineMaterial(
                    color=(0.2, 0.8, 0.2), thickness=2.0, opacity=0.5
                )
                lines = gfx.Line(geometry, material)
                motility_force_lines.append(lines)
                geometry = gfx.Geometry()
                buf = gfx.Buffer(mechanical_segs)
                geometry.positions = buf
                material = gfx.LineMaterial(color=(0.2, 0.2, 0.8), thickness=2.0)
                lines = gfx.Line(geometry, material)
                mechanical_force_lines.append(lines)

        objects = (
            cell_meshes + parent_lines + motility_force_lines + mechanical_force_lines
        )
        self.cached_cells[t] = objects

        return objects

    def _get_highlights(self):
        t = self.t
        index = self.highlight
        if index is None:
            return []

        if (t, index) in self.cached_highlights:
            return self.cached_highlights[(t, index)]

        highlights = []
        material = gfx.materials.PointsGaussianBlobMaterial(
            color=self.highlight_color,
            size_mode="vertex",
            size_space="world",
            opacity=0.9,
            alpha_mode="blend",
            depth_write=False,
        )
        geometry = gfx.geometries.Geometry(
            positions=np.array([self.lineage.position[t, index]]),
            sizes=np.array([self.lineage.radius[t, index] * 3]),
        )
        points = gfx.objects.Points(geometry, material)
        highlights.append(points)

        self.cached_highlights[(t, index)] = highlights
        return highlights

    def _get_hovers(self):
        num_visible_hovers = 1
        if self.hovers is None:
            # initialize hover objects
            material = gfx.materials.PointsGaussianBlobMaterial(
                color=self.hover_color,
                size_mode="vertex",
                size_space="world",
                opacity=0.9,
                alpha_mode="blend",
                depth_write=False,
            )
            geometry = gfx.geometries.Geometry(
                positions=np.zeros((num_visible_hovers, 3), dtype=np.float32),
                sizes=np.zeros((num_visible_hovers,), dtype=np.float32),
            )
            self.hovers = gfx.objects.Points(geometry, material)

        num_hovers = len(self.hover_nodes)
        if num_hovers == 0:
            return []

        positions = self.graph.node_attrs[self.hover_nodes].position
        radii = self.graph.node_attrs[self.hover_nodes].radius

        # 1 at center, 0 at boundary, negative outside
        closeness = 1.0 - self.hover_distances / radii
        # ~1 at center, 0.5 at boundary, towards 0 outside
        hover_strength = 1.0 / (1.0 + np.exp(-5 * closeness))
        # increase radius by a factor of at most 1.4
        radii *= 1 + 0.4 * hover_strength

        # we only show the closest hover
        assert isinstance(self.hovers.geometry, gfx.geometries.Geometry)
        self.hovers.geometry.positions.set_data(positions[0:num_visible_hovers, 1:])
        self.hovers.geometry.sizes.set_data(2 * radii[0:num_visible_hovers])

        return [self.hovers]

    def _get_secretions(self):
        t = self.t
        if t in self.cached_secretions:
            return self.cached_secretions[t]

        position = self.lineage.position[t]
        secretion = self.lineage.secretion[t]
        active = self.lineage.active[t]
        num_cells = position.shape[0]

        all_blobs = []

        # draw blobs for each cell
        for i in range(num_cells):
            if not active[i]:
                continue
            material = gfx.materials.PointsGaussianBlobMaterial(
                size_mode="vertex",
                size_space="world",
                color_mode="vertex",
                opacity=0.9,
                alpha_mode="blend",
                depth_write=False,
            )
            geometry = gfx.geometries.Geometry(
                colors=self.molecule_colors,
                positions=np.array([position[i]] * self.num_molecules),
                sizes=np.array(secretion[i]) * self.secretion_scale,
            )
            blobs = gfx.objects.Points(geometry, material)
            all_blobs.append(blobs)

        self.cached_secretions[t] = all_blobs
        return all_blobs
