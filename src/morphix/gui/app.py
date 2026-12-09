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
    show_secretions=True,
    lineage_labels=None,
):
    """Show a lineage in the lineage viewer."""
    app = PyQt5.QtWidgets.QApplication(sys.argv)
    win = LineageViewer(
        lineage,
        delta_t,
        inactive_cell_opacity=inactive_cell_opacity,
        target=target,
        target_radius_scale=target_radius_scale,
        cell_state_colors=cell_state_colors,
        show_secretions=show_secretions,
        lineage_labels=lineage_labels,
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
    show_secretions=False,
    lineage_labels=None,
    size=(1920, 1080),
    fps=30.0,
    max_loops=20,
    slow_factor=3,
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

        show_secretions:

            Whether to show the secretion of molecules.

        lineage_labels:

            A label to show for each lineage.

        size:

            The size `(width, height)` of the video in pixels.

        fps:

            Frames per second of the video.

        max_loops:

            The maximum number of lineages to show. If there are more
            lineages, lineages in the middle of training are skipped.

        slow_factor:

            How many times slower to play the first and last lineage.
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
    win.create_video(filename, fps=fps, max_loops=max_loops, slow_factor=slow_factor)
    win.close()
