from datetime import datetime

import jax.numpy as jnp
import numpy as np
import pygfx as gfx
import pylinalg as la  # pylinalg is a pygfx dependency
import umap
from PIL import Image
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from rendercanvas.auto import RenderCanvas
from tqdm import tqdm

from ..cell import Cell
from .parameters import (
    MECHANICS_PARAMETERS,
    ParameterPanel,
    SimulationThread,
    get_mechanics_parameters,
)
from .scene import Scene
from .video import VideoWriter, training_progress_schedule


class LineageViewer(QWidget):
    """The main widget of the lineage viewer.

    Args:
        lineage:

            The lineage to show.

        delta_t:

            The time difference between time steps. Used to show the effective
            forces per time step.

        inactive_cell_opacity:

            Set to a value >0 to show inactive cells.

        target:

            An optional target lineage to compare against. If given, the
            view is split: the lineage is shown on the left, the target on the
            right. Both views share the same camera.

        target_radius_scale:

            A factor to apply to the radii of the target cells. This affects
            only the visualization.

        cell_state_colors:

            How to color cells by their state. Possible values are "direct"
            (which uses the first three components of the cell state
            directly) and "umap" (which projects the cell state to 3D
            dimensions).

        cell_opacity:

            The opacity of the meshes showing the cell morphologies.

        lineage_labels:

            A label to show for each lineage. Defaults to "iteration 0",
            "iteration 1000", ...

        show_secretions:

            Whether to show the secretion of molecules as blobs around the
            cells. Can be toggled with the "m" key.

        models:

            The models that created the lineages (one per lineage). If given,
            the parameters of the mechanical model are shown next to the
            lineage and can be changed. Changing a parameter simulates the
            shown lineage again (in the background). A changed parameter
            applies to every lineage, the others are the ones of the model
            of the shown lineage.

        simulation_key:

            The JAX random key that was used to simulate the lineages. Used
            to simulate them again with changed parameters. Required if
            `models` are given.

        parent:

            QWidget parent.
    """

    def __init__(
        self,
        lineages: Cell | list[Cell],
        delta_t: float,
        inactive_cell_opacity: float = 0.0,
        target: Cell | None = None,
        target_radius_scale: float = 1.0,
        cell_state_colors: str = "umap",
        cell_opacity: float = 0.6,
        show_secretions: bool = True,
        lineage_labels: list[str] | None = None,
        models=None,
        simulation_key=None,
        parent=None,
    ):
        super().__init__(parent)
        if isinstance(lineages, Cell):
            lineages = [lineages]
        self.lineages = list(lineages)
        self.models = models
        self.simulation_key = simulation_key
        if models is not None:
            assert len(models) == len(self.lineages), "one model per lineage needed"
            assert simulation_key is not None, (
                "simulation_key is needed to simulate lineages again"
            )
        self.n_timesteps = lineages[0].position.shape[0]
        self.current_t = 0
        self.current_lineage = 0
        self.playing = False
        self.dark_bg = True
        self.show_secretions = show_secretions

        layout = QVBoxLayout()
        self.setLayout(layout)
        self.canvas = RenderCanvas()
        self.parameter_panel = None
        if models is None:
            layout.addWidget(self.canvas, stretch=1)
        else:
            self.parameter_panel = ParameterPanel()
            self.parameter_panel.changed.connect(self.on_parameter_changed)
            self.parameter_panel.reset.connect(self.reset_parameters)
            view = QHBoxLayout()
            view.addWidget(self.canvas, stretch=1)
            view.addWidget(self.parameter_panel)
            layout.addLayout(view, stretch=1)
        self.canvas.add_event_handler(self.on_key_down, "key_down")
        self.canvas.add_event_handler(self.on_pointer_move, "pointer_move")

        self.play_button = QPushButton("Play")
        self.play_button.setCheckable(True)
        self.play_button.clicked.connect(self.toggle_play)

        self.t_label = QLabel(f"t = 0 / {self.n_timesteps - 1}")
        self.t_slider = QSlider(Qt.Horizontal)
        self.t_slider.setMinimum(0)
        self.t_slider.setMaximum(max(0, self.n_timesteps - 1))
        self.t_slider.setValue(0)
        self.t_slider.setSingleStep(1)
        self.t_slider.valueChanged.connect(self.on_t_slider_changed)

        self.lineage_label = QLabel("lineage 0")
        self.lineage_slider = QSlider(Qt.Horizontal)
        self.lineage_slider.setMinimum(0)
        self.lineage_slider.setMaximum(len(self.lineages) - 1)
        self.lineage_slider.setValue(0)
        self.lineage_slider.setSingleStep(1)
        self.lineage_slider.valueChanged.connect(self.on_lineage_slider_changed)

        controls = QHBoxLayout()
        controls.addWidget(self.play_button)
        controls.addWidget(self.t_label)
        controls.addWidget(self.t_slider, stretch=1)
        layout.addLayout(controls)
        controls = QHBoxLayout()
        controls.addWidget(self.lineage_label)
        controls.addWidget(self.lineage_slider, stretch=1)
        layout.addLayout(controls)

        self.timer = QTimer()
        self.timer.setInterval(200)  # ms per frame
        self.timer.timeout.connect(self.advance_frame)

        self.renderer = gfx.renderers.WgpuRenderer(self.canvas)
        self.camera = gfx.PerspectiveCamera(60, 16 / 9)
        self.camera.local.position = (0, 0, 10)
        self.camera.look_at((0, 0, 0))
        self.set_controller("fly")

        self.scenes = []
        self.target_scene = None
        if target is not None:
            assert target.num_timesteps == self.n_timesteps, (
                "target must have the same number of timesteps as the given lineage"
            )
            self.target_scene = Scene(
                target,
                delta_t=delta_t,
                grid_y=-5.0,
                color=(0.5, 0.5, 0.5),
                radius_scale=target_radius_scale,
                label="target",
                cell_opacity=cell_opacity,
            )
            self.viewports = (gfx.Viewport(self.renderer), gfx.Viewport(self.renderer))

        if cell_state_colors == "umap":
            state_color_umap = umap.UMAP(
                n_components=3,
                random_state=1912,
            ).fit(
                jnp.concatenate(
                    [
                        lineage.state.reshape(-1, self.lineages[0].state.shape[-1])
                        for lineage in self.lineages
                    ]
                )
            )

            def state_to_3d(s):
                return state_color_umap.transform(s)
        else:

            def state_to_3d(s):
                return s[:, :3]

        colors = jnp.concatenate(
            [
                state_to_3d(lineage.state.reshape(-1, self.lineages[0].state.shape[-1]))
                for lineage in self.lineages
            ]
        )
        colors_min = colors.min(axis=0)
        colors_max = colors.max(axis=0)

        def state_color_fn(s):
            colors = state_to_3d(s)
            # (lineages that are simulated again can leave the initial range)
            return np.clip((colors - colors_min) / (colors_max - colors_min), 0, 1)

        if lineage_labels is None:
            lineage_labels = [f"iteration {i * 1000}" for i in range(len(lineages))]

        self.scene_args = {
            "delta_t": delta_t,
            "inactive_cell_opacity": inactive_cell_opacity,
            "grid_y": -5.0,
            "state_color_fn": state_color_fn,
            "cell_opacity": cell_opacity,
        }
        # the lineages (and models) that are shown
        self.scene_lineages = []
        self.scene_labels = []
        for index, (lineage, label) in enumerate(
            zip(self.lineages, lineage_labels, strict=True)
        ):
            try:
                self.scenes.append(
                    Scene(
                        lineage,
                        show_secretions=show_secretions,
                        label=label,
                        **self.scene_args,
                    )
                )
                self.scene_lineages.append(index)
                self.scene_labels.append(label)
            except ValueError as e:
                print(f"Skipping a lineage: {e}")
        self.active_scene = self.scenes[0]
        self.reset_camera()
        self.canvas.request_draw(self.render)

        # parameters of the mechanical model
        self.simulation_thread = None
        if models is not None:
            # the parameters stored with each model
            self.model_parameters = [
                get_mechanics_parameters(models[index]) for index in self.scene_lineages
            ]
            # the parameters each shown lineage was simulated with
            self.simulated_parameters = [dict(p) for p in self.model_parameters]
            # parameters changed by the user, they apply to all lineages
            self.changed_parameters = {}
            self.show_parameters()

    def render(self):
        """Render the active lineage (and the target, if given)."""
        if self.target_scene is None:
            self.renderer.render(self.active_scene, self.camera)
            return

        # split view: lineage on the left, target on the right, same camera
        width, height = self.renderer.logical_size
        left, right = self.viewports
        left.rect = (0, 0, width / 2, height)
        right.rect = (width / 2, 0, width / 2, height)
        left.render(self.active_scene, self.camera)
        right.render(self.target_scene, self.camera)
        self.renderer.flush()

    def set_controller(self, mode: str):
        if mode == "fly":
            self.controller = gfx.FlyController(
                self.camera, register_events=self.renderer
            )
            self.controller.enable_keys = True
            self.controller.controls["mouse1"] = ("rotate", "drag", (0.001, 0.001))
            self.controller.controls["r"] = ("move", "repeat", (0.0, 1.0, 0.0))
            self.controller.controls["f"] = ("move", "repeat", (0.0, -1.0, 0.0))
            del self.controller.controls[" "]
            del self.controller.controls["q"]
            del self.controller.controls["e"]
            del self.controller.controls["shift"]
        elif mode == "orbit":
            self.controller = gfx.OrbitController(
                self.camera, target=(0, 0, 0), register_events=self.renderer
            )

    def on_key_down(self, event):
        if event["key"] == " ":
            self.play_button.click()
        elif event["key"] == "q":
            self.advance_frame(-1)
        elif event["key"] == "e":
            self.advance_frame(1)
        elif event["key"] == "Q":
            self.advance_lineage(-1)
        elif event["key"] == "E":
            self.advance_lineage(1)
        elif event["key"] == "b":
            self.toggle_bg()
        elif event["key"] == "m":
            self.toggle_secretions()
        elif event["key"] == "p":
            self.take_screenshot()
        elif event["key"] == "v":
            self.create_video()
        elif event["key"] == "c":
            self.reset_camera()
        elif event["key"] == "Escape":
            self.set_highlight()

        # is a number?
        try:
            index = int(event["key"])
            if index >= 0 and index < 10:
                self.set_highlight(index)
        except ValueError:
            pass

    def on_pointer_move(self, event):
        origin, direction = self.get_mouse_ray(event["x"], event["y"])
        self.set_hover(origin, direction)

    def reset_camera(self, margin=1.2):
        """Center the camera on the final cells, looking at their flat side.

        The camera looks at the cells in the last frame of the last lineage
        along the direction in which they are spread the least (to minimize
        occlusions). The direction of their largest spread is horizontal.
        The grid is placed below the cells, as the floor of this view.
        """
        lineage = self.lineages[-1]
        active = np.asarray(lineage.active[-1])
        positions = np.asarray(lineage.position[-1])[active]
        radii = np.asarray(lineage.radius[-1])[active]
        center = (positions.min(axis=0) + positions.max(axis=0)) / 2.0

        # principal axes of the cell positions, sorted by decreasing spread
        if len(positions) >= 3:
            axes = np.linalg.svd(positions - positions.mean(axis=0))[2]
        else:
            axes = np.eye(3)
        right, up = axes[0], axes[1]
        # keep "up" as close to the y-axis as possible
        if up[1] < 0:
            up = -up
        view_direction = np.cross(right, up)

        # radius of a sphere around the center that contains all cells
        radius = (np.linalg.norm(positions - center, axis=1) + radii).max() * margin
        fov = np.deg2rad(self.camera.fov)
        distance = radius / np.sin(fov / 2.0)

        self.camera.world.reference_up = up
        self.camera.local.position = center + view_direction * distance
        self.camera.look_at(center)

        # place labels above the cells, and the grid as a floor below them
        # (aligned with the view, it would not be visible otherwise)
        # (the grid lives in its local xy-plane)
        grid_rotation = la.quat_from_mat(np.stack([right, view_direction, -up], axis=1))
        for scene in [*self.scenes, self.target_scene]:
            if scene is None:
                continue
            if scene.label is not None:
                scene.label.local.position = center + up * radius
            scene.grid.local.rotation = grid_rotation
            scene.grid.local.position = center - up * radius

    def toggle_play(self, checked):
        self.playing = bool(checked)
        if self.playing:
            self.play_button.setText("Pause")
            self.timer.start()
        else:
            self.play_button.setText("Play")
            self.timer.stop()

    def advance_frame(self, delta=1):
        t = (self.current_t + delta) % self.n_timesteps
        self.t_slider.setValue(t)

    def advance_lineage(self, delta=1):
        lineage = (self.current_lineage + delta) % len(self.scenes)
        self.lineage_slider.setValue(lineage)

    @property
    def visible_scenes(self):
        if self.target_scene is None:
            return [self.active_scene]
        return [self.active_scene, self.target_scene]

    def set_highlight(self, index=None):
        self.active_scene.set_highlight(index)
        self.canvas.update()

    def set_hover(self, origin, direction):
        for scene in self.visible_scenes:
            scene.set_hover(origin, direction)
        self.canvas.update()

    def toggle_bg(self):
        for scene in [*self.scenes, self.target_scene]:
            if scene is not None:
                scene.toggle_bg()
        self.canvas.update()

    def toggle_secretions(self):
        self.show_secretions = not self.show_secretions
        for scene in self.scenes:
            scene.set_show_secretions(self.show_secretions)
        self.canvas.update()

    @property
    def parameters(self):
        """The mechanical parameters to show the current lineage with."""
        return {
            **self.model_parameters[self.current_lineage],
            **self.changed_parameters,
        }

    def show_parameters(self):
        """Show the parameters for the current lineage in the panel."""
        defaults = self.model_parameters[self.current_lineage]
        self.parameter_panel.set_values(
            self.parameters,
            changed=[
                name
                for name, value in self.changed_parameters.items()
                if value != defaults[name]
            ],
        )

    def on_parameter_changed(self, name, value):
        decimals = {p.name: p.decimals for p in MECHANICS_PARAMETERS}[name]
        self.changed_parameters[name] = round(value, decimals)
        self.show_parameters()
        self.update_simulation()

    def reset_parameters(self):
        """Use the parameters stored with the models again."""
        self.changed_parameters = {}
        self.show_parameters()
        self.update_simulation()

    def update_simulation(self):
        """Simulate the current lineage again if its parameters changed.

        The simulation runs in a background thread, one at a time. If the
        parameters or the lineage change in the meantime, this is called
        again when the simulation is done.
        """
        if self.parameter_panel is None:
            return
        if self.simulation_thread is not None:
            # called again once the running simulation is done
            self.parameter_panel.set_status("Updating simulation...", busy=True)
            return
        index = self.current_lineage
        parameters = self.parameters
        if parameters == self.simulated_parameters[index]:
            self.parameter_panel.set_status("")
            return
        self.parameter_panel.set_status("Updating simulation...", busy=True)
        self.simulation_thread = SimulationThread(
            index,
            self.models[self.scene_lineages[index]],
            parameters,
            self.n_timesteps,
            self.simulation_key,
            parent=self,
        )
        self.simulation_thread.simulated.connect(self.on_simulated)
        self.simulation_thread.failed.connect(self.on_simulation_failed)
        self.simulation_thread.start()

    def on_simulated(self, index, parameters, lineage):
        self.finish_simulation_thread()
        try:
            self.set_lineage(index, lineage)
        except ValueError as e:
            self.on_simulation_failed(index, parameters, str(e))
            return
        self.simulated_parameters[index] = parameters
        self.update_simulation()

    def on_simulation_failed(self, index, parameters, message):
        self.finish_simulation_thread()
        # keep showing the previous simulation, do not try again until the
        # parameters change
        print(f"Simulation failed: {message}")
        if index == self.current_lineage and parameters == self.parameters:
            self.parameter_panel.set_status(f"Simulation failed: {message}")
        else:
            self.update_simulation()

    def finish_simulation_thread(self):
        if self.simulation_thread is not None:
            self.simulation_thread.wait()
            self.simulation_thread.deleteLater()
            self.simulation_thread = None

    def set_lineage(self, index, lineage):
        """Replace one of the shown lineages."""
        if not bool(np.isfinite(np.asarray(lineage.position)).all()):
            raise ValueError("the simulation is not finite")
        old = self.scenes[index]
        scene = Scene(
            lineage,
            show_secretions=self.show_secretions,
            label=self.scene_labels[index],
            **self.scene_args,
        )
        # same view as the scene it replaces
        if not old.dark_bg:
            scene.toggle_bg()
        scene.grid.local.rotation = old.grid.local.rotation
        scene.grid.local.position = old.grid.local.position
        if scene.label is not None:
            scene.label.local.position = old.label.local.position
        scene.highlight = old.highlight
        scene.set_timestep(self.current_t)
        old.clear_cache()
        self.scenes[index] = scene
        self.lineages[self.scene_lineages[index]] = lineage
        if index == self.current_lineage:
            self.active_scene = scene
        self.canvas.update()

    def closeEvent(self, event):
        # do not destroy a running simulation thread
        if self.simulation_thread is not None:
            self.simulation_thread.wait()
        super().closeEvent(event)

    def take_screenshot(self, filename="screenshot.png"):
        image = Image.fromarray(self.renderer.snapshot())
        image.save(f"screenshot_{self.timestamp()}.png")

    def create_video(
        self, filename=None, fps=30.0, duration=30.0, slow_factor=3, max_blur=16
    ):
        """Render a video of the training progress with the current camera.

        Plays all lineages one after the other and holds the final frame for
        a second. The first and last lineage are played at normal speed, the
        ones in between faster and with motion blur (see
        `training_progress_schedule`).

        Args:
            filename:

                The name of the video file. Defaults to
                `training_<timestamp>.mp4`.

            fps:

                Frames per second of the video.

            duration:

                The desired length of the video in seconds. Determines how
                much the lineages in the middle of training are sped up.

            slow_factor:

                For how many frames to show each timestep of the first and
                last lineage.

            max_blur:

                The maximum number of timesteps to average in a frame. With
                many lineages, the video gets longer than `duration`.
        """
        if filename is None:
            filename = f"training_{self.timestamp()}.mp4"
        schedule = training_progress_schedule(
            len(self.scenes),
            self.n_timesteps,
            round(duration * fps),
            slow_factor,
            max_blur,
        )

        def render(lineage, t):
            if lineage != self.current_lineage:
                # meshes of this lineage are not needed anymore
                self.active_scene.clear_cache()
            self.lineage_slider.setValue(lineage)
            self.t_slider.setValue(t)
            self.render()
            return np.asarray(self.renderer.snapshot())[..., :3]

        print(f"rendering video to {filename}...")
        frame = None
        # the most recently rendered image is often needed in the next frame
        rendered = (None, None)
        with VideoWriter(filename, fps) as writer:
            for parts in tqdm(schedule):
                blend = None
                for lineage, t, weight in parts:
                    if rendered[0] != (lineage, t):
                        rendered = ((lineage, t), render(lineage, t))
                    if len(parts) == 1:
                        frame = rendered[1]
                    elif blend is None:
                        blend = weight * rendered[1].astype(np.float32)
                    else:
                        blend += weight * rendered[1]
                if blend is not None:
                    frame = np.round(blend).astype(np.uint8)
                writer.write(frame)
            # hold the final frame
            writer.write(frame, repeats=round(fps))
        print("...done.")

    def on_t_slider_changed(self, t):
        t = int(t)
        if t == self.current_t:
            return
        self.current_t = t
        self.t_label.setText(f"t = {self.current_t} / {self.n_timesteps - 1}")
        for scene in self.visible_scenes:
            scene.set_timestep(self.current_t)
        self.canvas.update()

    def on_lineage_slider_changed(self, lineage):
        lineage = int(lineage)
        if lineage == self.current_lineage:
            return
        if lineage >= len(self.scenes):
            return
        self.current_lineage = lineage
        self.lineage_label.setText(f"lineage {self.current_lineage}")
        self.active_scene = self.scenes[self.current_lineage]
        self.active_scene.set_timestep(self.current_t)
        self.canvas.update()
        if self.parameter_panel is not None:
            self.show_parameters()
            self.update_simulation()

    def get_mouse_ray(self, x, y):
        width, height = self.renderer.logical_size
        if self.target_scene is not None:
            # both views show the same, x is relative to the view under the
            # pointer
            width = width / 2
            x = x % width
        ndc_x = (x / width) * 2.0 - 1.0
        ndc_y = -((y / height) * 2.0 - 1.0)

        projection = self.camera.projection_matrix
        view = self.camera.view_matrix
        inv_transform = la.mat_inverse(projection @ view)

        near_ndc_z = 0.0  # near plane
        far_ndc_z = 1.0  # far plane

        near_world = self.ndc_to_world(ndc_x, ndc_y, near_ndc_z, inv_transform)
        far_world = self.ndc_to_world(ndc_x, ndc_y, far_ndc_z, inv_transform)

        origin = near_world
        direction = far_world - near_world
        direction = direction / np.linalg.norm(direction)

        return origin, direction

    def ndc_to_world(self, ndc_x, ndc_y, ndc_z, inv_transform):
        world_h = inv_transform @ np.array([ndc_x, ndc_y, ndc_z, 1.0], dtype=np.float32)
        world = world_h[:3] / world_h[3]
        return world

    def timestamp(self):
        return datetime.now().strftime("%Y-%m-%d_%H:%M:%S")
