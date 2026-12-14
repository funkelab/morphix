import sys

import PyQt5.QtCore
import PyQt5.QtWidgets

from .lineage_viewer import LineageViewer


def show_lineage(
    lineage,
    delta_t=1.0,
    inactive_cell_opacity=0.0,
    target=None,
    target_radius_scale=1.0,
    cell_state_colors="umap",
    cell_opacity=0.6,
    show_secretions=True,
    lineage_labels=None,
    models=None,
    simulation_key=None,
):
    """Show a lineage in the lineage viewer.

    If the `models` that created the lineages and the `simulation_key` they
    were simulated with are given, the parameters of the mechanical model can
    be changed in the viewer (see `LineageViewer`).
    """
    app = PyQt5.QtWidgets.QApplication(sys.argv)
    win = LineageViewer(
        lineage,
        delta_t,
        inactive_cell_opacity=inactive_cell_opacity,
        target=target,
        target_radius_scale=target_radius_scale,
        cell_state_colors=cell_state_colors,
        cell_opacity=cell_opacity,
        show_secretions=show_secretions,
        lineage_labels=lineage_labels,
        models=models,
        simulation_key=simulation_key,
    )
    win.setWindowTitle("morphix lineage viewer")
    win.resize(1200, 800)
    win.show()
    app.exec_()


def create_video(
    lineages,
    filename,
    delta_t=1.0,
    target=None,
    target_radius_scale=1.0,
    cell_state_colors="umap",
    cell_opacity=0.6,
    show_secretions=True,
    lineage_labels=None,
    size=(1920, 1080),
    fps=30.0,
    duration=30.0,
    slow_factor=3,
    max_blur=16,
):
    """Render a video of the training progress without showing the viewer.

    Args:
        lineages:

            One lineage per training snapshot, in the order of training.

        filename:

            The name of the video file to create.

        delta_t:

            The time difference between time steps.

        target:

            An optional target lineage, shown next to the lineages.

        target_radius_scale:

            A factor to apply to the radii of the target cells.

        cell_state_colors:

            How to color cells by their state ("direct" or "umap").

        cell_opacity:

            The opacity of the meshes showing the cell morphologies.

        show_secretions:

            Whether to show the secretion of molecules.

        lineage_labels:

            A label to show for each lineage.

        size:

            The size `(width, height)` of the video in pixels.

        fps:

            Frames per second of the video.

        duration:

            The desired length of the video in seconds. Determines how much
            the lineages in the middle of training are sped up.

        slow_factor:

            For how many frames to show each timestep of the first and last
            lineage.

        max_blur:

            The maximum number of timesteps to average in a frame. With many
            lineages, the video gets longer than `duration`.
    """
    app = PyQt5.QtWidgets.QApplication.instance() or PyQt5.QtWidgets.QApplication(
        sys.argv
    )
    win = LineageViewer(
        lineages,
        delta_t,
        target=target,
        target_radius_scale=target_radius_scale,
        cell_state_colors=cell_state_colors,
        cell_opacity=cell_opacity,
        show_secretions=show_secretions,
        lineage_labels=lineage_labels,
    )
    # render offscreen, but let Qt lay out the window
    win.setAttribute(PyQt5.QtCore.Qt.WA_DontShowOnScreen)
    win.resize(*size)
    win.show()
    app.processEvents()
    # make the canvas (the window without controls) match the requested size
    win.resize(
        win.width() + size[0] - win.canvas.width(),
        win.height() + size[1] - win.canvas.height(),
    )
    app.processEvents()
    win.renderer.pixel_ratio = 1.0
    win.create_video(
        filename,
        fps=fps,
        duration=duration,
        slow_factor=slow_factor,
        max_blur=max_blur,
    )
    win.close()
