# Conversation / project handoff

Updated: 2026-10-26. Authoritative project: `C:\GemmaWorkspance\sippylab_pkg` (synchronized from `C:\CodexWorkspace\sippylab_pkg`).
This is a compact continuation record, not a transcript or a reset of the app's
conversation history. Read `AGENTS.md`, `CLAUDE.md`, and `INFUSION_WORKFLOW.md`
before changing scientific rules. Preserve existing work.

## Latest changes: protocol-timed characterization resistance (2026-10-26)

Added protocol-timed series resistance (`series_MOhm`, default 1 ms after injection
onset), total resistance (`total_MOhm`, default 200–500 ms after onset), and
membrane resistance (`membrane_MOhm = total_MOhm - series_MOhm`) in
`infusion_resistance.py` (`resistance_v1`), saved in intermediate HDF5
(`cells/<raw_cell_id>/intrinsic_properties/resistance_analysis`),
`intrinsic_summary.csv`, and `resistance_recordings.csv`, while preserving the
historical full-500-ms `membrane_resistance` field. In `--infusion-group`,
**Intrinsic property analysis > Resistance analysis** (`infusion_group_resistance.py`,
`infusion_group_resistance_gui.py`) reuses compatible saved analyses, automatically
calculates missing resistance from saved characterization sweeps, and supports
reanalysis from saved traces, cell-weighted group summaries (including `DS = DMS + DLS`),
individual recording and sweep views, user-selected independent (Mann–Whitney U)
and paired (Wilcoxon) comparisons, `infusion_group_v13` exports, and saving new
enriched intermediate HDF5 revisions.

## Latest group changes (2026-10-06)

The current category-based GUI and raw recorded-signal power supersede historical
processed-power rules below. LFP group averages now retain the earliest selected
infusion trial per mouse/treatment/dose across dates, before checking metric
eligibility. Use saved acquisition timestamps or unique filename acquisition
counters; unresolved order requires one selected candidate. Never substitute a
later trial when first-trial metrics are missing. Retain all recordings in
Individual views. Follow-ups enter LFP groups only through retained source trials.
Vm cell weighting and behavioral-rate aggregation remain unchanged.

Group PRE/POST PSD shows averages and frequency-wise SEM across Vm cells or LFP
mice; individual PSD has no SEM. Individual Power / heatmaps adds PRE/POST power
(editable default 1–4 Hz), averaged PSD, and a three-period power comparison for
each linked follow-up. Popup and batch exports share figure descriptors/layouts.
LFP power/PSD/colorbar labels use scientific e notation. Group exports are v12
with psd_groups.csv and lfp_trial_selection.csv plus HDF5 selection/SEM provenance.

Validation: 534 tests passed in ephys_behavior_analysis (offscreen Qt/Agg), with
six existing warnings. Compilation/import and rendered-figure inspection passed.
Popup toolbar saving was exercised for each new figure type in both signals.

The user explicitly authorized committing and pushing all pending package,
analysis, GUI and video changes to origin/agent/fix-passive-clock-offset after
validation; source datasets and previous output runs must remain untouched.

## What the user requested and what is built

- Double-click **run_gui.bat** (not a `.bak` association) to choose Videos only,
  the NEW Videos with WaveSurfer infusion workflow, Infusion group analysis, or previous analysis runners.
- The new infusion intermediate pipeline is separate from the previous
  intermediate structure; do not route it through old runners or synchronize
  the sibling `sippylab_analysis` checkout.
- Select characterization files for multiple cells together. Infer raw IDs from
  filenames and keep them unchanged, including when another cell is rejected.
  Review all cells stage-by-stage: mouse → characterization → Optopatch → explicit
  session pairing → PRE/POST ramps → alignment/QC → save/reopen.
- The earlier error demanding a manually typed raw cell ID and LFP region before
  characterization is fixed. Whole-cell region is reviewed per cell; LFP region
  is required later at explicit pairing. PRE/POST assignment is never positional.
- Recording-sheet import is optional and read-only; ask which Information row
  and retain provenance. Session treatment/dose comes from confirmed video
  pairing, not a global spreadsheet treatment.
- Reversible multi-interval trimming handles cell loss/artifacts, including
  reopened-result editing and new-version saving. LFP-only exclusion scope is
  independent of the newer LFP-only recording mode.
- **LFP-only recordings without Vm or characterization/patch** are supported.
  Implemented via **Session pairing → Add LFP-only recordings**; skip cell
  characterization, Optopatch, Whole-cell region, cell type and ramps. Cam0/Harp
  remain required. Confirmed channels: LFP/DO3/DO2 = 2/3/4; channel 1 may be
  disabled/unused. Mix patched and unpatched sessions in the same mouse.
  QC has no Vm panel; LFP-only/all exclusion scopes, default/selector on LFP.
  Important real-file finding: logical channels 1/2/3/4 use DAQ terminals
  0/2/19/17. Reader maps recorded names + active configured rows, not terminal
  numbers as array indices; terminal/device IDs are provenance.
- Latest request implemented: PRE/POST ramps are independently optional, with
  explicit Recorded/Not recorded choices in pairing, recorded-only QC queues,
  NaN rheobase/zero counts/status fields for absent tests, and safe save/reopen.
  Patched characterization/Optopatch rules and LFP-only behavior are unchanged.
- New **Infusion group analysis** launcher mode (`--infusion-group`): load saved
  infusion v1/v2/v3 HDF5s together, explicitly select one revision per recording,
  independent Vm/LFP/Ramp inclusion, editable PRE/POST windows, pre/post Vm means,
  separate Vm/LFP power and individual/group 1–10 Hz heatmaps. Uses saved masks;
  no new DLC or source mutation. Implemented in infusion_group.py,
  infusion_group_plots.py and infusion_group_gui.py; older runners untouched.
  User choices: AP-remove Vm with existing method, absolute physical power/log
  heatmaps, cells for Vm/mice for LFP, paired Wilcoxon, individual + group plots.
  Defaults PRE=-60..0 from first ON, POST=0..60 from final OFF, 80% requested
  coverage. PSD defaults to editable native-rate 2 s Hann/0.5 s hop (75% overlap),
  complete finite windows and 0.5 Hz bins. PRE/POST averages are Welch-style.
  Updated 2026-09-17: group LFP defaults to editable 1–50 Hz zero-phase fourth-order
  SOS Butterworth per finite run; mask 3/low_hz seconds at both ends. No gap bridging.
  Add paired ddof=0 SD on AP-removed Vm/processed LFP, and saved reviewed ramp means
  (>=1 valid sweep each side by default; strict 3/3 checkbox). Ramps remain independent
  of continuous-signal eligibility. Six tabs include sweep counts/reasons and lazy
  before/after LFP previews with display-only envelopes. Group outputs use v2;
  intermediate schemas unchanged. Source stamps protect previews against revisions.
  Average repeats within units and power in linear units. Shading retains infusion
  values; group shading indicates fraction of contributing units infusing.
  Save NEW Infusion_Group/run_NNN with numeric HDF5/CSV + parameter/selection JSON
  and optional PNG/SVG; preview each figure in Qt. Restart GUI for new menu.

## Environments, videos, outputs

- Analysis/GUI: `C:\Users\maoting\anaconda3\envs\ephys_behavior_analysis\python.exe`.
- DLC inference/refinement/training: separate subprocess using
  `C:\Users\maoting\anaconda3\envs\DEEPLABCUT\python.exe`; do not activate two
  environments in the same process or import DLC into the analysis environment.
- Restored model project: `C:\DLC\Pupil_Whisker_movement-MTH-2026-01-07\config.yaml`.
  Retain the existing trained-model/refinement/napari workflow and explicit
  confirmation before retraining. Do not change labels/weights for validation.
- MTH147 Cocaine10 refinement has 18 saved labeled frames out of 20 images;
  the user explicitly approved using only those 18. `run_video_refinement.py`
  now checks readable, unique existing image paths instead of requiring equal
  label/image counts, in both prepare and retrain. Do not auto-label or delete
  img63352.png / img63383.png. Existing training data remains part of retraining.
- The next retry exposed an import-order regression: load h5py BEFORE pandas
  HDFStore/PyTables in the refinement validator. Otherwise the DLC environment's
  different HDF5 DLL builds break `whisker_dlc.training` import. Fresh-process
  tests cover validation followed by the real helper import, without training.
- Latest request: user stopped retrain_003 and approved the iteration-safety fix.
  DLC merge_datasets silently refused to advance 27 because MTH146 Cocaine10
  lacks saved CollectedData; the old sibling wrapper nevertheless began training
  iteration-27. It rewrote dataset/config/log files; inspected checkpoints retained
  September 14 dates. Do not claim that earlier run's files are fully restored.
  `video_training.py` now owns guarded retraining in this repo (sibling unchanged):
  reserve a new unused iteration, include only registered saved human labels,
  verify merged rows/coordinates, train/evaluate with existing settings, then
  atomically activate the new iteration. Failures/cancellation leave live config
  and previous iterations unchanged; retries skip partially used iterations.
  Keep unfinished folders and ALL live video registrations intact. Working config
  is a project-root copy; live config stays 27 while iteration-28 trains.
  Read-only real preflight: iteration28/shuffle7, 594 rows in 22 folders, including
  MTH147's 18; only unfinished MTH146 Cocaine10 omitted. No real training started.
- Copy/verify server videos locally under `C:\DLC\VideoCache`; cam0 only.
  Keep source identities separate from cache paths. Preserve Windows long-path
  handling and original/filtered/cleaned tracking provenance.
- Readable video output/cache names: Treatment/dose/YYYY-MM-DD_MouseID[_N], with
  numbered runs. `Cocaine15` means Cocaine 15 mg/kg; undosed Saline is 0 mg/kg.
- New mouse dataset: `<output>/Infusion_Intermediate/<MouseID>/run_NNN/` containing
  `<MouseID>_infusion.h5`, `session_summary.csv`, `intrinsic_summary.csv`, and a
  completion marker. V3 retains patched `cells/<raw_cell_id>/sessions` and adds
  root `lfp_sessions/<session_id>` without fake cell IDs/Vm/intrinsics. Intrinsic
  CSV is patched-only (headers only if none); session CSV includes both types.

## Scientific rules to preserve

- Missing-camera-frame flags use **camera_timestamp_ns**, not jittery PC
  host_elapsed_s. Require equal decoded-video/timestamp/tracking row counts.
  Yellow dashed bands = hardware timestamp gaps; solid yellow = playback cursor;
  red = measured infusion TTL; grey pupil shading = eye closure.
- Standalone video displays actual host_elapsed_s. The infusion+WS branch uses
  WaveSurfer as reference: channel 3 = DO3 sync, channel 4 = DO2 syringe TTL.
  Fit clocks without forcing a constant frame/FPS grid. Preserve camera hardware
  spacing and native Harp piezo; piezo is NOT acquired by WS in this recording.
- DO3 CSV is PC-timestamped: explicitly report that Harp hardware→WS alignment
  is not independently calibrated. Keep pulse-match/DO2 discrepancy QC.
- Z-score: `(values - baseline_mean) / baseline_std`; BOTH mean and population SD
  (`ddof=0`) are from finite pre-first-infusion samples. Apply this same baseline
  after infusion. No whole-recording SD. Missing/constant baseline → NaN.
- Show only **face_2** among the three facial DLC points in video QC; preserve
  all predictions on disk. Pupil closures and gap-crossing movement remain NaN.
- MSN-family resistance: full 500 ms injection minus preceding 500 ms mean,
  divided by the nominal step. Average repeats within each level, then equally
  average available levels −200 to −25 pA in 25 pA steps. Preserve missing counts.
- Ramp rheobase: calibrated measured current at the first AP dV/dt threshold
  (default 20 mV/ms), not AP peak or holding-subtracted current. PRE and POST
  means are separate, with expected 3 / actual valid sweep counts.
- Characterization peak height (default −15 mV) governs F-I/AP properties, not
  ramp dV/dt. Initially-MSN Optopatch proposal requires confirmed genotype and
  measured TTL >1 V ON / <1 V OFF. Per-file ON−OFF mean >5 mV → D2, otherwise
  D1, for eligible positive genotype; files must agree. Human confirmation and
  manual resolution of missing/conflicting evidence remain mandatory.

## Trimming contract and usage

Open infusion QC → **Edit exclusions**. Enter WS start/end or drag the cyan Vm
selection; choose scope and reason → **Add interval** → **Apply exclusions** →
review traces/counts → accept QC. **Exclude from cursor to recording end** handles
cell loss. Multiple intervals, direct table edits, update/remove, undo and reset
are available. Purple bands are applied exclusions; optional grey raw overlay
is never analyzed. Video stays playable and shows exclusion status.

- Default: **Vm only**. Per interval alternatives: **LFP only**, **Vm + LFP** and
  **All aligned signals** (including pupil/whisker/face and Harp piezo). LFP-only
  scope was added on 2026-09-16 and leaves Vm unchanged.
- Half-open `[start,end)` in WS seconds, bounded by native WS duration. Union
  overlaps separately per signal. Do not cut/collapse time or alter raw sources,
  native clocks, alignment fits, frame indices, DLC points, or TTL/sync events.
- All-signal intervals recompute affected baselines from remaining valid samples
  before the ORIGINAL first measured WS DO2, never a later retained infusion.
  Vm-only/LFP-only/Vm+LFP edits do not change behavior/piezo baselines. Missing baseline or
  no usable values warns and requires explicit review. Crossing displacements
  are masked even for exclusions entirely between frames.
- Store raw/untrimmed data separately from analysis-ready masked values, masks,
  reasons/scopes, review state, counts and baseline statistics. Downstream code
  must call `infusion_trimming.analysis_view(session)`. See the full schema in
  `INFUSION_WORKFLOW.md`. New/edited files use **infusion_intermediate_v3**; v1/v2
  remain readable (v1 has no user exclusions).
- Closing pending QC pauses and retains applied/unapplied drafts in memory;
  Continue restores them. Refinement rebuilds reapply saved intervals and need
  renewed QC. Unfinished drafts are not cross-restart checkpoints.
- Reopen saved HDF5 → select cell/session → edit/apply → **Review exclusions and
  save a NEW version**. Save the whole mouse to a fresh numbered run; preserve
  all other cells/sessions and the original H5. Keep this editor isolated from
  an in-progress mouse dataset. No DLC or realignment just for trimming.
- Separate characterization, Optopatch, membrane resistance and PRE/POST ramp
  properties remain unchanged. No new continuous Vm/firing-rate metrics requested.

## Code map

| Area | Files |
|---|---|
| Multi-cell queue, metadata, reviews | `infusion_batch.py`, `infusion_reviews.py`, `infusion_gui.py` |
| Intrinsic measurements / WS import | `infusion_intrinsic.py` |
| Signal availability / native WS length | `infusion_signals.py` |
| Clock alignment / QC display adapter | `infusion_alignment.py` |
| Reversible masks / baseline views | `infusion_trimming.py` |
| Exclusion editor / reopened saves | `infusion_trim_editor.py`, `infusion_saved_qc.py` |
| Versioned HDF5 | `infusion_dataset.py` |
| No-patch recording / mixed-data tests | `tests/test_infusion_lfp_only.py` |
| Tests / real read-only preview | `tests/test_infusion_trimming.py`, `tests/infusion_trimming_smoke.py` |

## Validation and remaining boundaries

Latest group extensions (2026-09-17): **340 tests passed**, six existing warnings;
compilation/launcher checks passed in ephys_behavior_analysis. Added 34 tests for
filter response/phase/gaps, adjustable Welch-style timing, SD, ramp policies and
independence, metric-specific N, exports and lazy Qt trace previews. Inspected
synthetic six-tab and exported figures in `.validation_infusion_group_extensions_views_01`.
Real experimental group results remain unvalidated. Protected legacy/cache/DLC
file hashes are unchanged. No source intermediate, model or recording was changed.

Optional ramps/group analysis: **306 tests passed**, six existing warnings;
compile, launcher and new CLI flag checks passed. Added 34 tests for optional
ramp queues/full acceptance/save/reopen, known Vm shift/2 and 8 Hz oscillations,
PSD physical units/native rates, excluded windows, repeated cells/mice, separate
conditions, duplicate revisions, cancellation and Qt worker operations. Inspected
previews/exported figures in `.validation_infusion_group_views_02`. No real group
inputs were supplied in the example folder; saved-dataset/group numerical tests
are synthetic. `tests/infusion_group_smoke.py --datasets ... --output NEW_FOLDER`
can run read-only on explicitly selected real intermediates. It does not approve
QC or run DLC. Old runners, cache matching and DLC workers are unchanged.

Iteration safety fix: **272 tests passed**, six existing warnings. Fresh-process
DLC YAML/merge compatibility was tested using synthetic data and stubbed model
operations. Real source labels merge to 594 identical rows (428 Pupil_up) in
workspace-only `.validation_training_real_labels_01`; source/config digests are
unchanged. No real training was started or live project files modified. Next
confirmed run selects iteration28; do not manually advance live config first.
Resume a paused queue with Continue, or failed item with Retry, then Refine
tracking, save/close napari and confirm. No GUI restart needed for worker changes.

Refinement DLL follow-up: **250 tests passed**, six existing warnings. Fresh
DEEPLABCUT startup accepts the actual 18 rows and imports the training helper
after h5py-first initialization. Labels/images/config are unchanged; no real
training was started. Compilation passed.

Refinement subset fix: **248 tests passed**, six existing warnings; compile
passed. Actual MTH147 labels validate as 18/20 in DEEPLABCUT without changing
labels/images/config. Retraining was not launched; the user can retry through QC.

Latest no-patch recording update: **238 tests passed**, six existing warnings;
compile and launcher checks passed. Added 36 tests for no-Vm readers, units,
alignment/QC/trimming, v1/v2/v3, mixed saves, isolated edits and GUI queues.
Reviewed synthetic no-patch QC/pairing PNGs: `.validation_infusion_lfp_views_01`.
Real `MTH146_4_0042.h5` logical-channel/DAQ-terminal calibration was checked
read-only. Actual no-patch acquisition files were not supplied; disabled/absent
Vm cases use synthetic HDF5 fixtures. No DLC jobs, source/model changes or real
experimental intermediate saves. Protected old runners and video_storage.py
retain their pre-task hashes.

Before trimming: 175 tests passed; compilation and launcher checks passed.
Read-only multi-cell screenshots: `.validation_infusion_batch_views_04`.
After trimming: **199 tests passed**, with six existing library/version/
deprecation warnings; compilation and launcher checks passed. The 24 added tests
cover intervals, baselines, round-trip, Qt editing, pause/resume, refinement
rebuilds and isolated whole-mouse versioned saving. Qt cleanup was tightened in
the existing infusion smoke tests; old analysis runners were not edited.

LFP-only update (2026-09-16): **202 tests passed**, with the same six existing
warnings. Coverage includes independent signal masks, LFP-only QC shading and
video status, scope restoration, and versioned HDF5 save/reopen.

Read-only full Cocaine preview uses existing 72,008-frame DLC data and writes PNGs
to `.validation_infusion_trim_views_01`. Example intervals are demonstrations,
NOT approved experimental QC; no real numerical dataset is saved. Sources stay
unchanged, and no inference, label extraction, refinement or training is launched.

Known deferred issue: source-path matching can allocate a new folder for an
existing acquisition opened via another path. The user explicitly deferred this
fix. Do not change matching, merge/delete duplicate folders, or infer permission
to clean caches. Old runners and standalone-video behavior are outside trimming.

For continuation, start a fresh conversation and ask the agent to read this
handoff plus the project guides. Use the analysis environment, initialize SciPy
before OpenCV as the launcher/tests do, use fresh pytest basetemp folders, and
explicitly dispose Qt test widgets while their QApplication is alive.
