# sippylab_analysis

A deduplicated Python package assembled from your five scripts. Every function
body was **lifted verbatim** from your real source files (`Individual_analysis_v2`,
`Intermediate_structure`, `Intermediate_structure_v2`) — the logic is unchanged.
Only imports, module placement, and the conflict patches below were edited.

It imports cleanly and compiles. It has **not** been run against your `.h5` data
(I don't have it), so do one verification pass on a known cell — see the bottom.

## Install (editable, so edits take effect immediately)

```
cd <folder containing setup.py>
pip install -e .
```
Then from anywhere: `import sippylab_analysis as sla`.
(Or skip install and `sys.path.insert(0, r"<folder>")` in your scripts.)

## Modules

| Module | Contents |
|---|---|
| `config.py` | All constants (sampling rates, gains, sound maps, thresholds). |
| `io_utils.py` | `decode_data`, `normalize_bonsai_dataframe`, `load_h5_to_dict`, `h5_dict_pd`, `merge_h5_files`, path/dialog helpers, `camera_sort_priority`. |
| `ephys_processing.py` | AP removal (two variants), `find_ap_peaks`, intrinsic analyzers, WaveSurfer sweep handling, both `datasortedbytime` variants. |
| `behavior_alignment.py` | `align_gostate_behavior` (now handles BOTH Bonsai formats), trial/whitenoise epochs, lick alignment, `normalize_epoch_data`. |
| `dlc_kinematics.py` | Whisker kinematics + movement detection. **(lifted from inline code — verify.)** |
| `lfp_spectral.py` | Bandpass, Welch PSD, FFT, band power. |
| `plotting.py` | `classify_expertise`, `get_mean_sem_n`, `safe_sem`, `dataplotting`. |
| `interactive_preview.py` | PyQtGraph QC viewers, intrinsic preview. |
| `pywavesurfer/` | Vendored WaveSurfer reader (BSD-3, Janelia). `loadDataFile` reads `.h5` acquisition files. |

## How the conflicts the audit found were resolved

These were **not** force-merged, because different callers depend on different
behavior. Both variants are kept so nothing silently changes:

- **`remove_aps_and_interpolate`** (3 versions) → kept TWO:
  - `remove_aps_and_interpolate` = the cell_type / dV/dt version (your "newer/better"
    one). Used by behavior normalization and `dataplotting`.
  - `remove_aps_and_interpolate_legacy` = the peak_height version. `Intrinsic_property_analyzer`
    is wired to this one, so your validated intrinsic results are unchanged.
- **`datasortedbytime`** (2 signatures) → `datasortedbytime` (flat, used in
  `process_behavior_and_ephys`) and `datasortedbytime_v2` (list-of-arrays, used in
  `align_gostate_behavior`). Each caller keeps its original behavior.
- **`align_gostate_behavior`** (old vs new Bonsai) → unified: it now calls
  `normalize_bonsai_dataframe` first, converting old headers (`Id/ElapsedTime/Trial`,
  `CatchTrial`) to the new standard, then runs the v2 logic. **One script handles both
  Bonsai versions** — this is the change you asked for.
- **`Behavior_ephys_preview`** → kept both: `Behavior_ephys_preview` (v2, with
  `sweep_type`) and `Behavior_ephys_preview_3panel` (the analysis-script version).
- **`make_windows_safe_path`, `camera_sort_priority`, `bandpass_filter_lfp`,
  spectral helpers, `wsdata_reader`, intrinsic analyzers** → were identical
  duplicates; collapsed to one copy each.

## Where to develop your ongoing analysis

Treat the package as your **stable library** and stop editing the five old scripts.

- **Day-to-day analysis** → write in `run_analysis.py` (or a notebook) that imports
  from `sippylab_analysis`. This is your working surface.
- **Data ingestion** → `run_intermediate_structure.py`. Paste your ingestion loop
  there; it now handles both Bonsai formats automatically.
- **The unfinished multi-sweep averaging** (your `sweep_analysis = False` that breaks
  after the first sweep) → implement in `run_analysis.py`.
- **New statistics** (permutation / cluster-based time-series tests) → add as
  functions in `plotting.py`, call them from `run_analysis.py`.
- **New behaviors / epoch types** → add to `behavior_alignment.py`.
- **New movement metrics** → `dlc_kinematics.py`.

Rule of thumb: reusable function → put it in the matching module; a specific
analysis or figure for a paper → keep it in `run_analysis.py`.

## WaveSurfer reading

`pywavesurfer` is vendored inside the package (BSD-3-Clause). Load `.h5`
acquisition files with:

```python
from sippylab_analysis import loadDataFile
file = loadDataFile(path, format_string='double')   # sweeps -> file['sweep_0001']['analogScans'], ...
```
Anywhere your old code did `from pywavesurfer import ws` / `ws.loadDataFile(...)`,
switch to the line above (or `from sippylab_analysis.pywavesurfer import ws`).
If you'd rather use the upstream package, `pip install pywavesurfer` instead.

## Verify once before trusting it

1. `pip install -e .`
2. In `run_analysis.py`, paste your analysis loop (after the function defs) and
   delete the duplicate `def`s you copied — they're imported now.
3. Run it on one cell you've analyzed before and confirm the intrinsic values,
   trial-aligned Vm, and LFP band power match your previous output.
4. Pay special attention to the `dlc_kinematics.py` functions (lifted from inline
   code) and `align_gostate_behavior` on an OLD-format Bonsai file.

## Vendored Dependencies

This project includes a vendored copy of `pywavesurfer` (BSD-3-Clause license)
in `pywavesurfer/`, used to load WaveSurfer .h5 files. The pip-distributed
version (as of mid-2026) has a version-parsing bug when reading WaveSurfer
1.0.2 files; the local copy works around it. See `pywavesurfer/ws.py` line ~46