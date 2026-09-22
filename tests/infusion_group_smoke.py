"""Render synthetic group previews, or explicitly selected real saved datasets.

Source files are read-only. This writes diagnostic outputs to a NEW directory;
it never accepts QC decisions, mutates intermediates, or launches DLC.
"""
import argparse
import os
from pathlib import Path
import sys
from contextlib import nullcontext
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.linalg import lstsq
lstsq(np.eye(2), np.ones(2))  # Windows: initialize SciPy before GUI/OpenCV.

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont, QFontDatabase
from sippylab_analysis.infusion_group import read_catalog, analyze_datasets, GroupParameters, analyze_recording, build_groups, build_ramp_groups
from sippylab_analysis.infusion_group_gui import InfusionGroupWindow
from sippylab_analysis.infusion_gui import PairingDialog
from sippylab_analysis.infusion_group_plots import save_group_results, make_figure
from sippylab_analysis.infusion_group_traces import lfp_preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*")
    parser.add_argument("--output", default=".validation_infusion_group_views_01")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(exist_ok=False)
    if args.datasets:
        rows = read_catalog(args.datasets, print)
        result = analyze_datasets(rows, GroupParameters(), print)
    else:
        from test_infusion_group import synthetic_result, numerical_session, metadata
        from test_infusion_group_extensions import ramp_session
        result = synthetic_result()
        session = numerical_session()
        time = np.arange(len(session["wavesurfer"]["lfp_uV"]))/1000
        session["wavesurfer"]["lfp_uV"] += 10*np.sin(2*np.pi*.2*time)+np.sin(2*np.pi*120*time)
        session.update(ramp_session())
        record = analyze_recording(session, metadata(include_ramp=True), GroupParameters())
        result.update(records=[record], groups=build_groups([record])+build_ramp_groups([record]))
        rows = [dict(record["metadata"], ramp_pre="recorded", ramp_post="recorded", version_conflict=False)]
        result["selection"] = rows
        synthetic_preview = lfp_preview(session, record["metadata"], GroupParameters())
    app = QApplication.instance() or QApplication([])
    if not QFontDatabase().families():
        import matplotlib
        QFontDatabase.addApplicationFont(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
        app.setFont(QFont("DejaVu Sans", 10))
    window = InfusionGroupWindow()
    window.catalog_ready(rows)
    window.analysis_ready(result)
    window.show()
    for index, title in enumerate(("datasets", "vm", "power", "variability", "ramp", "traces")):
        window.tabs.setCurrentIndex(index)
        if title == "power":
            for choice in range(window.selectors["power"].count()):
                item = window.selectors["power"].itemData(choice)
                if item["kind"] == "heatmap":
                    window.selectors["power"].setCurrentIndex(choice)
                    break
        if title == "traces":
            if args.datasets:
                window.load_trace()
                from test_infusion_batch import wait_until
                wait_until(app, lambda: window.worker is None)
            else:
                window.show_figure("traces", make_figure(result, window.selectors["traces"].currentData(), synthetic_preview))
        app.processEvents()
        window.grab().save(str(output / (title + ".png")))
    if not args.datasets:
        window.trace_all.setChecked(False)
        zoom = lfp_preview(session, record["metadata"], GroupParameters(), (-10, 10))
        window.show_figure("traces", make_figure(result, window.selectors["traces"].currentData(), zoom))
        app.processEvents()
        window.grab().save(str(output / "traces_zoom.png"))
    pair = PairingDialog(["4"], "MTH146")
    for choice in pair.ramp_choices.values():
        choice.setCurrentIndex(1)
    pair.show()
    app.processEvents()
    pair.grab().save(str(output / "optional_ramps.png"))
    pair.close()
    window.close()
    # Synthetic previews have no source HDF5; real-input mode uses the actual reader.
    source = nullcontext() if args.datasets else patch("sippylab_analysis.infusion_group_plots.load_lfp_preview", return_value=synthetic_preview)
    with source:
        print(save_group_results(result, output, log=print))


if __name__ == "__main__":
    main()
