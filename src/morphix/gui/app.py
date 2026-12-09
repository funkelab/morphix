import sys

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
        cell_opacity=cell_opacity,
        show_secretions=show_secretions,
    )
    win.setWindowTitle("morphix lineage viewer")
    win.resize(1200, 800)
    win.show()
    app.exec_()
