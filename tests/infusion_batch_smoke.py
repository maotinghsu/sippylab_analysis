"""Read-only real-example previews. No tracking, training or QC acceptance.

Run from the repository in ephys_behavior_analysis:
    python tests/infusion_batch_smoke.py .validation_infusion_batch_views_01
Only PNG screenshots are written, to a new output directory.
"""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import sys
import numpy as np
from scipy.linalg import lstsq
lstsq(np.eye(2), np.ones(2))  # Windows: initialize LAPACK before OpenCV.

import matplotlib
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtGui import QFont, QFontDatabase
from PyQt5.QtWidgets import QApplication

from sippylab_analysis.infusion_batch import read_recording_sheet
from sippylab_analysis.infusion_dataset import flatten_sweeps
from sippylab_analysis.infusion_intrinsic import read_recording, classify_optopatch
from sippylab_analysis.infusion_gui import InfusionWindow, IntrinsicQC
from sippylab_analysis.infusion_reviews import CellOverview, OptopatchTypeReview, MouseSheetReview


def main():
    destination = Path(sys.argv[1]).resolve()
    destination.mkdir(exist_ok=False)
    example = Path(__file__).resolve().parents[2] / "example"
    app = QApplication.instance() or QApplication([])
    if not QFontDatabase().families():
        QFontDatabase.addApplicationFont(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"))
        app.setFont(QFont("DejaVu Sans", 10))

    def screenshot(widget, name):
        widget.show()
        app.processEvents()
        if not widget.grab().save(str(destination / name), "PNG"):
            raise RuntimeError(f"Could not save {name}")

    rows = read_recording_sheet(example / "MTH146_Recording.xlsx")
    sheet = MouseSheetReview(rows)
    sheet.table.setCurrentCell(len(rows) - 1, 0)
    screenshot(sheet, "01_recording_sheet.png")
    sheet.close()
    sheet.deleteLater()
    window = InfusionWindow()
    window.mouse.setText("MTH146")
    window.mouse_fields["genotype"].setText(rows[-1]["values"]["genotype"])
    paths = [example / "Data" / name for name in ("MTH146_3_0001-0031.h5", "MTH146_4_0001-0033.h5")]
    window.char_files.setPlainText("\n".join(str(path) for path in paths))
    for raw, path in zip(("3", "4"), paths):
        window.roster[raw] = dict(characterization_files=[str(path)], characterization_status="preview only",
                                 optopatch_status="not reviewed", settings=dict(cell_type="MSN", whole_cell="DLS"))
    window.update_status()
    window.tabs.setCurrentIndex(1)
    screenshot(window, "02_cell_roster.png")
    recordings = {paths[0].stem: read_recording(paths[0], "characterization")}
    overview = CellOverview("3", flatten_sweeps(recordings), dict(whole_cell="DLS"))
    screenshot(overview, "03_continuous_cell3.png")
    overview.close()
    overview.deleteLater()
    resistance = IntrinsicQC(flatten_sweeps(recordings), "resistance")
    screenshot(resistance, "04_cell3_resistance.png")
    resistance.close()
    resistance.deleteLater()
    for raw, suffix in (("3", "0032-0036"), ("4", "0034-0038")):
        path = example / "Data" / f"MTH146_{raw}_{suffix}.h5"
        opto = {path.stem: read_recording(path, "optopatch")}
        candidate = classify_optopatch(opto, "MSN", rows[-1]["values"]["genotype"], "positive")
        print(f"Cell {raw}: unconfirmed candidate {candidate['proposed_type']}; "
              f"delta={candidate['per_recording'][path.stem]['delta_mV']:.6f} mV")
        review = OptopatchTypeReview(opto, "MSN", rows[-1]["values"]["genotype"], {})
        screenshot(review, f"05_cell{raw}_opto_review.png")
        review.close()
        review.deleteLater()
    for raw, name, dose, time, ws, pre, post in (
        ("3", "Saline", "0", "14-14-08", "0040", "0037-0039", "0041-0043"),
        ("4", "Cocaine", "10", "15-03-20", "0042", "0039-0041", "0043-0045")):
        folder = f"MTH146_{name}{dose if name != 'Saline' else ''}_2026-09-14T{time}"
        video = example / "Videos" / "WithWavesurfer" / folder / f"{folder}_cam0.avi"
        window.pairs.append(dict(raw_cell_id=raw, session_id=f"2026-09-14T{time}", video=str(video),
            wavesurfer=str(example / "Data" / f"MTH146_{raw}_{ws}.h5"), lfp_region="DLS",
            pre=[str(example / "Data" / f"MTH146_{raw}_{pre}.h5")],
            post=[str(example / "Data" / f"MTH146_{raw}_{post}.h5")],
            explicitly_confirmed=False, recording_info=dict(treatment=name, dose_mg_kg=dose)))
    window.update_status()
    window.tabs.setCurrentIndex(3)
    screenshot(window, "06_pairing_roster.png")
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    print(f"Unaccepted previews saved to {destination}")


if __name__ == "__main__":
    main()
