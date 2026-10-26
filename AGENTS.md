# AGENTS.md - sippylab_analysis

Instructions for coding agents working in this project. Read `CLAUDE.md` before
editing: it is the long-form record of domain decisions, validation history,
clock-alignment rules, and recent fixes. Some status text has drifted from the
executable code, so `config.py` and current call sites win when they disagree.
Keep both guides consistent when a change alters a domain rule.

## Project Scope

This package analyzes in-vivo Go/NoGo electrophysiology, behavior, and video
tracking data. It combines WaveSurfer recordings, Bonsai state transitions,
and cam0 DeepLabCut output. The package was deduplicated from validated lab
scripts, so preserve established behavior unless the requested change clearly
requires a correction.

Related projects are separate ownership boundaries:

- `Pupil_whisker_tracking` produces the cleaned DLC tracking files consumed
  here.
- `gonogo_task` and `aud_response_task` produce acquisition sessions consumed
  here.
- Do not edit or synchronize sibling projects unless the user asks.

This checkout, ``C:\CodexWorkspace\sippylab_pkg``, is the authoritative
analysis project for this user. When the parallel
``C:\CodexWorkspace\sippylab_analysis`` copy is also present, make requested
analysis and GUI changes in ``sippylab_pkg`` only unless the user explicitly
asks to update the other copy.

## Environment

The existing workstation uses `ephys_behavior_analysis`; do not use the
DeepLabCut environment. A fresh `conda env create -f environment.yaml` instead
creates an environment named `sippylab_analysis`, so check which environment
exists rather than assuming the two names are interchangeable.

```powershell
conda activate ephys_behavior_analysis
cd "C:\CodexWorkspace\sippylab_pkg"
pip install -e .
```

Core dependencies include NumPy, pandas, SciPy, h5py, and Matplotlib. PyQt5 and
pyqtgraph are required even for the package-level import because GUI-backed
modules are imported by `sippylab_analysis.__init__`. Headless runs can cover
kinematics, alignment, ephys, LFP, and plotting, but not interactive previews
or file dialogs.

## Entry Points And Modules

- `run_gui.bat`: double-click launcher in `ephys_behavior_analysis`.
- `infusion_intrinsic.py`, `infusion_resistance.py`, `infusion_alignment.py`,
  `infusion_dataset.py`, `infusion_gui.py`: NEW independent infusion + WaveSurfer
  workflow, selected by `--infusion-wavesurfer`. Read `INFUSION_WORKFLOW.md` for
  its versioned HDF5 schema. Keep raw cell IDs and never route these datasets
  through the old runners.
- `infusion_group.py`, `infusion_group_gui.py`, `infusion_group_plots.py`,
  `infusion_group_resistance.py`, `infusion_group_resistance_gui.py`: saved-intermediate
  group analysis (`--infusion-group`), including protocol-timed characterization
  resistance (`series_MOhm`, `total_MOhm`, `membrane_MOhm`) with automatic
  calculation when pre-analyzed data are absent, reanalysis from saved traces,
  individual recording/sweep views, and explicitly selected group statistics.
- `video_session.py` / `video_gui.py`: standalone cam0 infusion analysis and
  five-panel QC. This branch uses recorded `host_elapsed_s` directly, with piezo
  `harp_elapsed_s` on the same session zero; never force a frame/FPS time grid.
- `run_video_tracking.py`: explicit exception to the analysis environment rule;
  runs only in a separate `DEEPLABCUT` process and imports the existing sibling
  cleanup without editing it or invoking its shared-temp deletion workflow.
- `run_video_refinement.py`: separate DLC preparation/retraining actions; napari
  is a direct GUI-owned child using the existing `whisker_dlc.refine_launch`.
- `video_storage.py`: stdlib-only local caching and readable output allocation,
  also imported directly by DLC workers without importing the analysis package.
- `video_dlc.py`: places copied inference configs in the real project root while
  DLC uses them, preventing its config loader from relocating model lookup into
  cache/output folders. Preserves the live config and saved tracking snapshots.
  DLC is optional for startup, saved previews and completed-tracking reuse.
  Probe only requested tracking/refinement actions in the selected external
  Python, never import DLC/GPU libraries into the analysis GUI. Reject missing
  dependencies before closing QC or creating job/model outputs. Cancel/timeout
  reaps the probe; a queue tracking failure emits no extra cancellation and
  preserves completed work. Rejected optional refinement keeps QC available.

- `run_intermediate_structure.py`: ingest raw session data and build the
  intermediate dataset.
- `run_analysis.py`: run the main behavior/ephys/DLC analysis sections.
- `run_gui.py`: configure and launch analysis interactively.
- `sippylab_analysis/config.py`: sampling rates, gains, state maps, thresholds,
  and exclusion windows. Treat it as the single source of truth.
- `behavior_alignment.py`: Bonsai compatibility and trial/epoch alignment.
- `ephys_processing.py`: WaveSurfer scaling, AP removal, and sweep processing.
- `dlc_kinematics.py`, `pupil_face_analysis.py`, `pupil_face_qc.py`: movement,
  pupil, onset, and QC workflows.
- `analysis_helpers.py`, `analysis_plotting.py`: analysis-specific metrics and
  figures used by `run_analysis.py`.

The runner scripts execute top-level work and open dialogs; do not import them
as library modules. `run_gui.py` parses their `#%%` cells and depends on cell
ordering, so preserve cell boundaries or update and test the GUI mappings in
the same change. Keep GUI-editable parameters as simple top-level assignments.
Treat `sippylab_analysis/pywavesurfer/` as vendored code and edit it only for a
reader-specific fix.

## Non-Negotiable Invariants

- New infusion workflow only: MSN-family resistance is the equal-weight mean of
  within-level means for -200 through -25 pA at 25 pA steps. Use full 500 ms
  injection and preceding 500 ms baseline for the preserved legacy
  `membrane_resistance` field; report available levels, not a pooled sweep
  average. Non-MSN/resting Vm/sag retain selected-step conventions.
- Protocol-timed characterization resistance (`infusion_resistance.py`,
  `method_version = "resistance_v1"`) computes `series_MOhm`, `total_MOhm`, and
  `membrane_MOhm = total_MOhm - series_MOhm` from characterization recordings
  only (never continuous infusion Vm without current injection). Default
  `ResistanceParameters` use the preceding 500 ms baseline (`baseline_s = 0.5`),
  linearly interpolated series voltage at 1 ms after injection onset
  (`series_delay_s = 0.001`), and half-open total steady-state window 200–500 ms
  after onset (`total_start_s = 0.2`, `total_end_s = 0.5`), enforcing
  `0 < series_delay_s < total_start_s < total_end_s`. MSN-family (`MSN`, `D1`,
  `D2`, `Undetermined MSN`) averages accepted complete sweeps within each nominal
  25 pA level (-200 to -25 pA) first and then weights available valid levels
  equally; non-MSN uses the first accepted sweep at the selected step (-200 pA
  fallback). All three metrics use the identical accepted sweep set so
  `membrane_MOhm = total_MOhm - series_MOhm` holds at sweep, level, recording,
  cell, and group levels. Save under
  `cells/<raw_cell_id>/intrinsic_properties/resistance_analysis` with native
  trace SHA-256 `input_signature`, `per_sweep_results`, `per_recording`,
  `summary`, `QC_decisions`, and `assignments`, verify HDF5 readback on save,
  and export `resistance_recordings.csv` plus the protocol-timed columns in
  `intrinsic_summary.csv`.
- In `--infusion-group` (`Intrinsic property analysis -> Resistance analysis`),
  `discover_resistance_rows` lists every stored characterization recording per
  patched cell so users can review/assign `recording_date`, `treatment`,
  `dose_mg_kg`, and `period` (e.g. `PRE`, `POST`, `Following 1`).
  `ensure_resistance` reuses saved `resistance_analysis` when `method_version`,
  `input_signature`, and timing parameters match (`origin = "saved"`),
  automatically calculates resistance from saved characterization sweeps when
  pre-analyzed data are absent (`origin = "calculated"`), and reanalyzes from
  saved traces when timing parameters, QC decisions, or traces change or when
  `Reanalyze from saved traces` is clicked (`origin = "reanalyzed"`). Group
  summaries pool repeats within `mouse/date/raw-cell` per `(treatment,
  dose_mg_kg, cell_type, region, period)` (including `DS = DMS + DLS`) before
  equal cell weighting, honoring `GroupExclusions`. Contrasts are explicitly
  user-selected: two-sided Mann–Whitney U (unadjusted) for independent groups
  (blocked if groups share cells) and two-sided Wilcoxon signed-rank
  (unadjusted) for paired cells/periods (`n >= 2`). Group schema
  `infusion_group_v13` exports `resistance_recordings.csv`,
  `resistance_sweeps.csv`, `resistance_units.csv`, `resistance_groups.csv`,
  `resistance_comparisons.csv`, `resistance_pairs.csv`,
  `resistance_parameters.json`, `resistance_selection.json`, `group_results.h5`
  (`resistance`), and `Resistance/*.png, *.svg` figures; `save_resistance_intermediates`
  writes new versioned intermediate revisions without mutating source HDF5s.
- New infusion GUI is stage-by-stage across all selected raw cells: mouse info,
  characterization, Optopatch, explicit session pairing, ramps, alignment/QC, save.
  Infer raw IDs from filenames; never require a manually entered ID or LFP region
  before characterization. Whole-cell region is per accepted cell; LFP is required
  at pairing. Rejections retain raw IDs/reasons in metadata, not numerical cells.
- Unpatched LFP-only recordings enter through Session pairing, skipping cell
  characterization, Optopatch and ramps. Cam0/Harp remain required; logical WS
  LFP/DO3/DO2 inputs stay 2/3/4. Resolve active rows via recorded signal names
  and configured order, not DAQ terminal numbers (real example: 0/2/19/17). Keep
  terminal/device provenance; require named roles for reduced headers. Channel 1
  may be disabled or unused. Never fabricate Vm, cell IDs, types or intrinsics.
  Use LFP/TTL sample count for duration. Mix patched cells and independent
  `lfp_sessions` in v3 without resetting either; patched prerequisites remain.
  Dataset-level and session-level validators must both accept LFP-only sessions
  in v3 and v4. Gate this feature by supported feature schemas, not equality
  with the current output version; v1/v2 cannot contain LFP-only sessions.
  No-patch QC shows only available signals, with LFP/all exclusion scopes and
  LFP as the default/selection plot. Use `infusion_signals`/`iter_sessions` helpers.
- Characterization peak height (default -15 mV) controls F-I and AP-property
  detection, independently of ramp dV/dt. Optopatch auto-types only initial MSN:
  confirmed positive genotype, finite measured TTL >1 V ON / <1 V OFF, per-file
  mean-ON-minus-mean-OFF >5 mV -> D2, otherwise D1. Require file agreement and
  human confirmation; unavailable/conflicting evidence requires manual resolution.
  Negative genotype -> Undetermined MSN; explicit manual cell types are preserved.
- Characterization step rheobase requires APs at the candidate positive level
  AND the next 25 pA level; no unconfirmed fallback. At that level average all
  measurable AP amplitudes (peak minus threshold) and interpolated half-widths
  (threshold plus half amplitude), equally per AP. Save per-AP failure reasons
  and separate valid counts; do not recalculate old saved intrinsics implicitly.
- Recording-sheet import reads/asks which Information row, preserves workbook
  and row provenance, and never assigns session treatments globally. Queues pause
  on QC close; cancellation/retry must not overwrite completed cell/session data.
- New infusion pre/post ramp rheobase uses measured current at first AP dV/dt
  threshold (default 20 mV/ms), not peak current or holding-subtracted current.
  Keep valid/expected sweep counts and human QC decisions; do not mix with step rheobase.
- PRE and POST ramps are independently optional for patched sessions. Pairing
  explicitly marks Not recorded; queue/QC gates apply only to recorded tests.
  Store not_recorded status, NaN rheobase and zero counts, never fabricated zeros.
  Characterization/Optopatch rules remain; absent ramps must not block session
  acceptance, saving, reopening, summaries or group analysis. v3 status additions
  are backward-compatible; older present ramp results are recorded.
- Infusion group analysis is a separate launcher mode (`--infusion-group`). Load
  saved infusion v1/v2/v3/v4 intermediates, resolve duplicate acquisition
  revisions explicitly, and process one dataset at a time. Use the same
  category selections in GUI preflight and backend validation. Detect
  duplicate revisions before LFP ordering/loading; report all selected row numbers
  and source paths and highlight them in the GUI. Keep the explicit one-version
  rule; group-only exclusions retain individual recordings and cannot resolve it.
  Always consume analysis_view. Power/PSD/heatmaps use recorded Vm with APs retained and recorded
  LFP without additional bandpass filtering. Keep QC exclusions and nonfinite gaps.
  Voltage/SD/movement use configurable infusion_group_ap within finite Vm runs.
  Never AP-clean LFP, bridge QC gaps or compress time. For voltage/SD/movement,
  group LFP defaults to editable 1–50 Hz fourth-order SOS Butterworth,
  forward/backward zero phase, separately per finite run. Mask 3/low_hz seconds
  at both run edges; short runs stay NaN. This is group-only, not legacy LFP.
  Editable PRE offsets reference first measured DO2 onset; POST offsets reference
  final measured offset (defaults -60..0 and 0..60 s, 80% requested coverage).
  Vm units are mouse/date/raw-cell; LFP units are individual infusion recording
  trials keyed by mouse/date/source_recording_id (session ID fallback). Keep distinct
  acquisitions separate even for the same neuron in individual views. All LFP
  group averages use only the earliest selected infusion trial per mouse/treatment/dose
  across dates. Fix the cohort before metric/QC eligibility; never replace an
  unusable first trial. Order by acquisition date/saved sweep start, falling back
  to unique WaveSurfer filename acquisition counters; ambiguity requires selecting
  one candidate. Linked group follow-ups must belong to a retained source trial.
  Labels include mouse/date/raw
  neuron ID when available/source. Resolve one LFP region per selected mouse,
  canonicalizing RSP to RSC and filling missing values only from one known region;
  conflicting regions block analysis without editing source files. Vm repeats
  average within cells; retained first LFP trials receive equal weights and descriptive means/SEM across mice,
  with trial and distinct-mouse counts and no inferential p-values. Split conditions/doses/
  regions; Vm splits cell types, LFP does not. Only complete recording-level pairs
  contribute to paired summaries. Between-condition tests are limited to the
  explicitly requested independent-cell ramp-change comparisons; no per-pixel tests.
  Native-rate editable Hann/step PSD defaults to 2 s/0.5 s (75% overlap), complete finite windows and constant
  detrending and absolute density retained in exports. Vm/LFP spectral ranges
  have frequency-wise PRE/POST PSD means and sample-SD/sqrt(N) SEM across Vm
  cells or retained LFP mice, with no SEM for N < 2. PRE/POST PSD eligibility is
  independent. Individual Power supports PRE/POST comparison-band power, averaged
  PSD without SEM, and per-linked-follow-up three-period power previews/saves.
  The spectral ranges are independently editable (default 1–10 Hz). Both signals retain absolute PSD
  (Vm mV²/Hz, LFP µV²/Hz) and PRE/POST band power (mV²/µV²). Power time courses
  integrate each Hann periodogram independently, with no additional moving average,
  interval averaging, PRE subtraction or z-scores. Missing PRE does not block valid
  absolute power. Voltage/rate deltas still require their respective baselines. Heatmaps
  show PSD without infusion TTL overlays or legends; infusion-period data remain
  in the PSD, and coverage/counts are exported without fraction/N panels. Preview all figures,
  honor save controls, and publish new versioned results with completion last.
  Use a common 1/window_s frequency grid (default 0.5 Hz; only band endpoints and
  native rounding interpolated), not fake 0.1 Hz resolution. PRE/POST averaging is
  Welch-style; heatmap columns remain individual modified periodograms.
  Trace SD is ddof=0 on AP-removed Vm / processed LFP. Average complete recording
  metric pairs within units, not pooled samples; SD differs from group SEM.
  Ramp inclusion is independent of Vm/LFP: average every accepted finite saved
  sweep measurement, with an editable minimum of 3 per side. Deduplicate source
  sweeps using saved provenance; legacy summary-only records use saved counts.
  HDF5 returns NumPy metadata scalars: convert them to native scalars for JSON
  identities, preserving exact integer timestamps and source/sweep deduplication.
  No threshold recalculation/step-rheobase substitution. Ramp unit is cell, grouped
  like Vm; missing ramps never block other metrics, no-patch never invents ramps.
  Lazy native previews retain every Vm/LFP sample and gap/edge guard, including
  exports. Never downsample/envelope traces; disable their line-path simplification.
  Changing display range must not change filtering or numerical analysis.
- Infusion group Whole-cell analyses add DS = DMS + DLS alongside original regions,
  pooling repeats within cells before equal cell weighting. Include Vm/rate,
  PSD/power/heatmaps, movement-aligned Vm and ramps; keep conditions, cell types
  and ramp timepoints separate. LFP has no derived DS group. Group-only mouse
  exclusions affect all signals; cell exclusions use mouse/date/raw-cell identity
  and affect Vm/ramps only, preserving LFP and behavioral rates. Individual data
  and source files remain available. Apply exclusions before all aggregation and
  retain eligible-unit membership in follow-ups and movement-threshold regrouping.
  Exclusions are window-local, cleared with dataset selection, and saved with
  each output in HDF5 plus group_exclusions.json/CSV; never persist global IDs.
- Ramp group exclusions are separately selected per saved recording and PRE/POST
  period. A Following recording's saved POST is displayed as Following; its own
  PRE is ignored. Apply these exclusions before ramp sweep pooling, deduplication
  and minimum-count checks, preserving raw measurements and existing mouse/cell
  exclusions. Original PRE exclusions affect all linked comparisons using that
  baseline; POST exclusions leave PRE available for Following. Keep Following
  indices stable, complete pairs only, and equal cell weighting including DS.
  Clear with dataset selection, retain when adding files, never save global
  defaults, and invalidate only intrinsic results. Additive v12 exports include
  ramp_exclusions.json/CSV and HDF5 configuration/audit plus effective group
  eligibility/counts/reasons separately from saved values. Absent exclusions
  mean none; do not alter source HDF5s, saved sweep acceptance or thresholds.
- Ramp group figures show paired rheobase only, with no adjacent change panel.
  Compare changes uses eligible cell-level POST minus PRE (or matching Following
  minus original PRE), matching region, cell type and timepoint across treatments/
  doses. The user confirmed different cells: two-sided independent Mann–Whitney U,
  unadjusted, minimum two complete cells per group. Shared cell identities block
  the independent p-value. Show cells and mean/SEM; preserve all ramp/broad
  exclusions, repeat pooling and equal cell weights. Save compatible comparisons,
  cell changes and statistics in HDF5 and ramp_comparisons/ramp_comparison_cells CSVs.
  All dock workspaces are inside resizable scroll areas so lower panels remain
  reachable on small screens; preserve movable panels and saved layouts.
- Group moving-summaries step 7 uses centered overlapping moving windows, editable width (default 10 s)
  and step (default 1 s), aligned to first measured infusion onset. Only complete
  windows within the recording are shown. Means use AP-removed Vm / processed LFP;
  firing rate uses unique detected peaks on original finite Vm runs divided by
  valid seconds (same applied AP detector as removal). Coverage uses the full selected
  moving window. Windows crossing a signal-specific QC exclusion are unavailable.
  Moving summaries contain voltage and firing rate only. Power / heatmaps has an
  independent unsmoothed power time-course band (default 1–10 Hz); PRE/POST
  comparisons have a separate shared editable band, default 1–4 Hz. Average Vm repeats within cells;
  retain the first LFP trial per mouse/condition for metric-specific group means/SEM/counts; missing Vm never implies zero rate.
  Trace preview defaults to recorded Vm above filtered LFP with independent
  voltage axes; single-signal recordings show one panel. Before/after LFP remains
  a separate diagnostic choice. Signal selections govern metrics, not previews.
  Voltage/rate moving plots show metric minus that recording's selected PRE baseline before
  averaging repeats/units; keep absolute results, baselines, differences, coverage
  and reasons in exports. Baseline rate is AP count / valid seconds.
  Missing baselines never imply zero differences.
  Step 7 has Group, Individual and Compare previews. Compare overlays any two
  distinct moving curves with the same signal and metric, including mixed
  group/individual pairs; group SEM remains visible. The toolbar exports the
  displayed comparison, while batch output exports standard individual/group curves.
  SD has independent PRE/POST windows (first onset/final offset, defaults -60..0 /
  0..60 s), with separate coverage/export provenance. Heatmap time ranges and
  per-signal linear color limits only affect display/export; both PSD color scales
  are nonnegative with automatic limits starting at zero. Heatmap bin width defaults
  to 1 Hz, cannot be finer than native spacing, and averages absolute density.
  Label native frequency spacing separately from display-bin width, including a
  shorter final display bin. Band comparison power is independent of display bins.
  Group schema v13 records protocol-timed characterization resistance results/tables,
  first-trial selection provenance, PSD SEM/counts,
  psd_groups/lfp_trial_selection CSVs, raw power inputs and unsmoothed power_series,
  with power_recordings/power_units/power_groups CSVs. No power in current moving
  or Vm/rate fixed-interval outputs. The interval helper retains optional legacy
  power calculations for existing direct callers. Other fields include category, fixed intervals, ramp comparison
  sources/timepoints, trial identity, distinct-mouse counts, saved figure
  layouts, physical units, AP settings, detections, cut indices,
  reviewed movement events/epochs, movement-group minimum/counts, and moving-window
  recording/unit/group results. General settings use setup_v5; preserve moving
  timing and initialize independent Vm and movement intervals to 5 s when migrating.
  Migrate old z-score colors to automatic PSD
  limits while retaining valid parameters/time/display bins. Per-recording AP
  overrides use a separate hashed source-revision identity in ap_recordings_v1.
  Shared dataset selection sits above four main tabs: QC (tracking/video, AP
  removal, movement detection and individual movement QC); Movement-related
  analysis (pupil dynamics, whisker/face intervals, movement groups);
  Infusion-aligned Vm/LFP analysis (Vm/rate intervals, moving summaries, power,
  SD); Intrinsic property analysis (ramps, resistance analysis, intrinsic
  properties, Optopatch, native Vm/LFP preview). Use stable page IDs for
  navigation, never numeric indices.
  Each analysis category runs, retains and exports its own results. Movement QC
  gates only movement analysis. Invalidate only categories affected by an edit.
  Moving summaries owns moving timing and LFP voltage/SD/movement filter controls.
  Power owns Hann timing, spectral ranges, time-course/comparison bands and heatmap
  display. AP and LFP filter settings must not change power/PSD values, coverage or
  edge validity. A voltage-filter failure must preserve valid recorded-signal power.
  Moving summaries and Power expose synchronized PRE/POST
  period controls: first-onset PRE and final-offset POST use one shared value per
  field in GroupParameters. SD owns its independent periods; Ramps owns its
  minimum accepted sweep count. Apply recalculates and returns to the requested page.
  Native pupil and Vm/LFP previews also work before any analysis. Without measured
  infusion timing or a saved timing link, label native previews recording-relative.
  Fixed Vm/rate and whisker/face intervals are independently editable, default
  5 s, half-open and anchored to first measured infusion onset. Include PRE,
  infusion and POST; assess coverage against the full requested bin (default 80%).
  Vm means use AP-removed samples; rates use the same peaks as AP removal divided
  by finite raw exposure. Valid silent bins are zero; low-coverage bins are NaN.
  Show absolute Vm/rate by default, optionally PRE-subtracted; export both.
  Behavioral rates pool counts/exposure within mouse before equal mouse weighting.
  The five-event PRE/POST minimum must never suppress short-interval rates.
  Following ramps use a saved link or explicit group-only source assignment under
  the same mouse/date/neuron/condition. Ignore their PRE, compare original PRE
  with saved later POST labelled Following, and keep successive timepoints separate.
  Never change continuous alignment or source datasets for a ramp-only assignment.
  Ramp preview selectors are PRE/POST/Following, mouse, neuron, sweep; display
  one sweep with original thresholds and acceptance/rejection. Newly generated
  ramp expected_count is the actual saved sweep count, not a hardcoded three.
  Intrinsic/Optopatch tabs are read-only saved-cell browsers available before
  group analysis, independent of signal inclusion and group settings. Select a
  dataset revision, raw cell, recording and sweep; deduplicate repeated sessions
  only within that dataset/cell. Load selected test branches only, check source
  stamps before/after reads and cached redraws, and clear obsolete/cancelled loads.
  Plot native Vm above current/optical TTL with sweep-relative time and saved
  measurement windows. Show saved F-I points, metrics, counts, missing/skip reasons
  and QC/classification decisions without recalculation or new review gates.
  No-patch has no entries. Toolbar exports save the displayed figure separately
  from group-result exports; no intermediate or group schema changes.
  Detection QC shows only the selected event type. Movement, Vm, Power and Ramps
  separate Group and Individual result previews; the Movement Individual view
  has recording summaries and an event browser. SD and Traces retain their
  existing single-level previews.
  AP review works before analysis; controls include threshold, padding, separation
  and advanced onset/peak/recovery limits. Find onset before the detected upstroke,
  recovery after the peak; deduplicate peaks/merge cuts. Missing interpolation
  anchors remain NaN, never bridge gaps. Legacy AP helpers remain unchanged.
  Raw/cleaned Vm previews and native ramp/dual-signal traces preserve every sample.
  AP edits invalidate results; the same detector feeds moving-window firing rates.
  Use full finite segments before cropping. Never AP-clean LFP.
- Group infusion movement uses only saved aligned camera metrics and analysis_view
  masks. Detect only whisker/face events from saved pre-infusion-reference
  displacement z-scores. Pupil is a separate dynamics preview (pixels or saved
  z-score) with measured infusion shading, closures and gaps, no event approvals
  or automated infusion-success classification. Group QC additionally supports
  explicitly applied, recording/revision-local pupil blink cleanup: saved closure
  intervals plus manual edits, 100/200 ms default padding and a 1 s maximum
  anchor-to-anchor span. Linear interpolation uses native WS timestamps and saved
  z-scores; never recompute normalization, extrapolate, fill unrelated missing
  samples, or bridge camera gaps, coverage boundaries or excluded periods.
  Keep source HDF5/tracking untouched. Persist applied edits in hashed local
  settings; share one cleaner with pupil dynamics and CSV/JSON exports, invalidate
  only pupil previews/comparisons, and distinguish original, removed and interpolated samples.
  Pupil dynamics also supports explicit same-mouse cocaine/saline recording pairs,
  separated by treatment doses and aligned to each first measured infusion onset.
  Subtract cocaine minus saline saved z-score means in editable onset-anchored
  half-open bins (default 1 s, 80% capped native-frame exposure), then equally
  average mouse differences with sample-SD/sqrt(N) SEM and per-bin mouse counts.
  Require complete bins on both recordings; reject camera/QC-gap intersections.
  Keep individual pairs when mice are excluded from groups; cell/ramp exclusions
  do not affect pupil. No movement approval, renormalization or inferential tests.
  Pair selection is window-local; exports are new Pupil_Comparison runs with
  mouse/group CSVs, pairing/cleanup JSON, optional figures and completion last.
  Editable threshold,
  quiet baseline, separation and epoch settings live in MovementParameters.
  Require per-recording/per-type QC approval tied to source revision and criteria;
  rejected types contribute no movement results. MovementGroupParameters sets a
  separate, default five-event minimum per Vm cell / LFP trial / rate mouse and PRE/POST period for
  rates and Vm/LFP traces; changing it never invalidates detection approvals.
  Pool Vm events within cells, LFP events within each retained first trial, and valid
  camera seconds/events within mice for behavioral rates, then weight units equally.
  Never pool LFP trials to meet the event minimum. Count a shared camera/LFP
  source once across cell rows, while retaining distinct Vm cells. Export per-unit eligibility
  and title each average with PRE/POST included-event totals. Infusion-period
  events remain visible/exported but do not enter PRE/POST summaries. Event-aligned
  analysis uses complete native Vm/LFP epochs, AP-removed Vm/processed LFP, and
  each event's -1..-0.5 s baseline by default; group traces use an explicit 1 kHz
  interpolation grid. Individual movement QC orders available Vm, LFP, whisker, face.
  Intrinsic all-sweep preview overlays every saved characterization sweep for
  the selected dataset/cell on native time from sweep start, with Vm/current,
  source/sweep labels and rejected sweeps dashed. Keep single-sweep and F-I views.
- Infusion group figures use popup-only previews with explicit Preview / Save
  buttons in every applicable step. `infusion_figure_gui` owns movable/resizable
  dock sections and the shared figure editor; `infusion_figure_layout` applies
  the same figure inches/DPI, axes/colorbar, title/caption and legend positions to
  previews and PNG/SVG/PDF saves. Batch PNG/SVG exports use the same saved presets,
  with no tight-crop resizing. Match presets by figure family and structure, never
  by a recording title. Keep layouts in versioned QSettings keys and snapshot them
  in group results; layout edits must not invalidate numerical results or movement QC.
  SVG saves use the shared saver with local `svg.fonttype='none'`, retaining live
  text for individual Inkscape font edits. Include pupil-comparison batch exports;
  preserve panel groups, canvas dimensions and other workflows' global settings.
  Generic infusion labels default to Arial for Illustrator/Inkscape; retain explicit
  font choices and embed SVG images. Native AI is optional, requires Windows
  Illustrator, and uses its own save/reopen API through `infusion_illustrator`.
  Never relabel a PDF as AI. Stage and verify before replacing an AI destination,
  preserve existing Illustrator documents/preferences, and leave failed runs incomplete.
  Disconnect toolbar and popup Matplotlib callbacks before deleting Qt canvas /
  toolbar widgets; late motion events must not access a deleted QLabel.
  Route toolbar Save through an explicit popup callback: Qt layout insertion
  reparents the toolbar to the body QWidget. Clear that callback on disposal.
  Restore dock/window geometry across sessions and offer Reset layout. The tracking
  popup stays synchronized and read-only; its movable panels remain inside the PNG
  snapshot window. Selection/analysis/source changes disable obsolete figure saves.
  Linked LFP follow-ups attach to their original infusion trial, including movement
  groups and CSV identity, and never create a new trial. Intermediate v1-v4 reading,
  Vm/ramp cell grouping, and behavioral rate mouse grouping remain supported.
- New infusion alignment uses WS channel 3 DO3 and channel 4 measured syringe
  TTL. Preserve camera hardware spacing, native Harp piezo, and native clocks;
  store aligned WS seconds/sample positions separately. DO3 is PC-timestamped:
  explicitly report the absence of independent Harp hardware clock calibration.
  No sounds.csv, fabricated sound events, or WaveSurfer-channel piezo substitution.
- Infusion QC exclusions are reversible, per-signal, half-open WS-time ranges.
  Scopes are Vm only (default), LFP only, Vm+LFP, and all aligned signals;
  LFP-only exclusions must leave Vm and behavior/piezo baselines unchanged.
  Keep native/raw values, clocks, frame rows, events and intrinsic recordings;
  consume `infusion_trimming.analysis_view` for exclusion-aware analysis. Never
  concatenate retained periods or move the first measured DO2 baseline anchor.
  Only all-signal intervals recompute behavior/piezo pre-infusion mean/SD; mask
  displacements crossing excluded periods even between camera samples. Save
  reviewed masks/counts/baselines as infusion_intermediate_v4 (v1/v2/v3 readable).
  `session_summary.csv` includes both types; intrinsic CSV only patched sessions
  (headers only if none). Reopened edits save the whole mouse to a NEW run and stay isolated
  from the active queue. Pending drafts survive QC close/refinement in memory.
- A patched-cell sweep without measured DO2 may explicitly link to an accepted
  pulse-bearing sweep under the same mouse/raw cell. Keep both sessions under
  that cell; derive pupil/whisker/face/piezo z-scores from the source's QC-valid
  -60..0 s pre-first-DO2 values (population SD). Never fabricate a DO2 onset.
  WaveSurfer run clocks or an explicitly entered offset place the follow-up on
  elapsed infusion time. Vm/LFP remain native units; their PRE baseline comes
  from the source. A linked sweep does not increase cell, LFP trial, or mouse N. Save links
  and complete tracking plus original cam0 path in v4, verify HDF5 readback.
  Older saved revisions can be linked and saved anew without retracking.
- Group follow-up windows are editable, default 0..60 s from the follow-up
  sweep start. PRE, immediate POST, and follow-up previews/exports use one
  biological unit. The tracking/video tab preserves saved tracking read-only,
  with group-only pupil cleanup settings as described above, and
  requires a matching original video. Infusion normal tracking and QC read the
  original video. Stage into VideoCache only for requested refinement; after a
  successful HDF5 save, clean only caches whose source and published tracking
  can be verified. Inaccessible or unfinished caches remain untouched.
- Do not merge/delete duplicate output folders. New HDF5 reopening uses
  stored tracking/metrics and does not rerun DLC.

- Standalone infusion sessions require identical decoded-video, timestamp, and
  tracking row counts. Detect potential missing frames only from hardware
  `camera_timestamp_ns`; PC `host_elapsed_s` jitter must not create gap flags.
  `VideoTimestamps_cam0.csv` may omit `frame_index`: assign saved-frame row
  ordinals in memory, still verify decoded count, and never treat those ordinals
  as acquisition-continuity evidence. `CameraPulses_cam0.csv` may omit
  `pulse_index`; leave index-discontinuity counts unavailable, not zero.
  Harp piezo/cam0-pulse CSVs may replay exact rows. Skip later full-row duplicates
  only if the remaining clock is strictly increasing; preserve native values,
  first-occurrence order and source CSVs. Save counts, duplicate-to-retained CSV
  line ranges and retained piezo source lines in timing QC/HDF5; show a warning.
  Conflicting values, unique out-of-order rows and clock resets still stop.
  Never apply this exception to video timestamp rows or synthesize clock values.
  Camera-clock gap estimates are separate from host jitter
  and writer-reported drops. Pupil diameter and face/whisker displacement use
  finite pre-first-DO2 samples for baseline z-scores (`ddof=0`). Missing/constant
  baselines produce NaN z-scores; closed pupil and gap-crossing displacements
  remain NaN. Save native piezo samples; no synthetic WaveSurfer alignment.
- Standalone video output is session-specific and run-versioned. Publish completion
  markers last; never reuse incomplete DLC output. Preserve raw model predictions,
  filtered predictions, ROI bounds, cleaned tracking, and model provenance.
- Shared video/infusion folder parsing keeps MouseID_TreatmentDose_timestamp.
  Exactly three or four integer dose digits encode hundredths of mg/kg (075 ->
  0.75, 1000 -> 10). Other numeric suffixes remain literal mg/kg; undosed Saline
  remains 0. Decode only folder inference, never manual entries or saved metadata.
- Standalone server videos are copied and verified under `C:\DLC\VideoCache`
  before decoding/tracking/QC. Preserve original source identity separately from
  the local video path. Outputs use Treatment/dose/YYYY-MM-DD_MouseID[_N] and
  numbered run folders. Undosed Saline is explicitly 0 mg/kg.
- Verified copies and digest reads use Windows extended drive/UNC paths so long
  DLC filenames and temporary `.partial` files work without registry changes.
  The tracking worker must also pass extended output paths into DLC inference,
  filtering and cleanup: direct network tracking can exceed MAX_PATH before
  publication, at the first metadata write after inference reaches 100%.
  Use the same paths for config snapshots and completion markers, published last.
  Keep those I/O prefixes out of saved source identities and publication paths.
  Publication must enumerate/check source files in the extended namespace too:
  ordinary Path.is_file() can silently omit long metadata/full/filtered filenames.
  Refinement may recover omitted predictions/metadata only from the recorded
  original completed run, after matching recording/model provenance and the
  saved model config, cleaned tracking and available raw prediction hashes.
  Stage recovered files into a new preparation run; never overwrite old runs or
  invent metadata. Existing valid human labels remain reusable without extraction.
- Show only face_2 on standalone QC video, matching its analyzed face trace.
  Preserve all model points in saved tracking. Baseline normalization remains
  (value - PRE-INFUSION mean) / PRE-INFUSION population standard deviation.
- Refinement preserves project videos and matching video_sets entries. Training
  requires the GUI confirmation after napari saves; retain previous inference
  config/results if training fails. Cleanup must stay inside the selected managed
  cache session and must never remove source recordings, outputs, or project data.
- Refinement labels may intentionally cover a subset of extracted images (e.g.
  18 saved frames out of 20). Validate readable label tables and unique existing
  image paths in the selected folder, not equality with the image count. Require
  saved CollectedData before training; never fill missing rows from predictions
  or delete unlabeled images. Apply the same subset rule when reopening refinement.
- In the DLC refinement worker, initialize h5py before pandas/PyTables reads any
  label HDF5. This Windows environment has h5py/HDF5 2.0 and PyTables/HDF5 1.14;
  reversed load order breaks the later training-helper import. Verify startup
  in a fresh DEEPLABCUT subprocess, without invoking training or changing packages.
- Refinement retraining uses `video_training.py`, not the sibling's unguarded
  merge wrapper. DLC 3.0.0rc9 silently refuses to advance iteration when unrelated
  label folders are unfinished. Reserve a never-used iteration above live config
  AND all dataset/model/evaluation directories; retries skip partial iterations.
  Include only registered videos with saved CollectedData for the project scorer;
  preserve unfinished folders/video registrations and never train predictions.
  Check the working iteration before creation/training, verify merged label rows
  and coordinates, and activate the live config only after training/evaluation
  succeeds with new checkpoints. Failures leave live config and old iterations
  unchanged. Real-project validation is read-only; test model operations on mocks.

- WaveSurfer traces use `WS_FS = 20000`; `CAM0_FS = 200` is the configured
  camera/output-grid default, not a guaranteed native rate. Infer each sweep's
  effective cam0 rate and origin from the stored paired `cam0_index`/
  `Wavesurfer` rows. Slice events on the clock native to the trace.
- Thread that same fitted rate and offset through detection, tone exclusion, returned
  WaveSurfer indices, Vm slicing, and QC mapping. Audit the full call chain when
  touching `analyze_dlc_sweep`, `DLCQCRunner`, or passive movement analysis;
  passing an offset only to the preview does not correct the analysis.
- Camera QC onset markers are camera frames. Convert kept WaveSurfer indices
  with `ws_indices_to_cam_frames(..., offset=...)` when needed.
- Catch trials contain no played sound. Build tone-exclusion anchors from
  `config.SOUND_PLAYED_STATES`; retain catch trials for trial grouping and QC.
- New acquisition files contain `Lick` state rows. They are sensor events, not
  trial outcomes, and must be removed before trial grouping.
- Read WaveSurfer channel units/scales with `ws_channel_factors(file)` before
  deleting the header. Do not restore hard-coded Vm/LFP conversion factors.
- Lick detection uses a 100 ms (`0.1 s`) refractory by default to suppress
  piezo ring-down re-crossings.
- Passive group/movement figures use the step-selected cell type (`All` pools
  within mouse), Naive/Expert behavior group, and optional counterbalanced Go
  tone. Drop `Other` rather than pooling it silently.
- Representative (`unit='trial'`) panels show raw trials plus their mean and no
  SEM band. Group units (`cell`, `animal`, or `mouse`) show only the population
  mean and, when N > 1, the across-sample SEM band.
- Preserve the declared statistical unit. Do not present trial-level variation
  as an across-cell or across-mouse population estimate.
- Step 3 resolves the per-cell H5 brain-region metadata, selects one canonical
  Whole-cell region and at most one compatible LFP region, and keeps that LFP
  selection fixed for all later steps. Treat `RSP` as `RSC`; keep GUI and
  terminal prompts equivalent.
- Whole-cell exclusions (`EXCLUDE_MICE` / `EXCLUDE_CELLS`) and LFP exclusions
  (`LFP_EXCLUDE_MICE`) are independent. Do not let either list suppress the
  other signal path. LFP trace and heatmap limits must remain separately
  GUI-editable from their Whole-cell equivalents.
- In the legacy Go/NoGo LFP workflow only, pool eligible recordings/trials within an animal before
  computing a mean or applying trial thresholds. QC stays recording-level, but
  figures, SEM, and statistics use animals. Use raw baseline-subtracted µV and
  never send LFP through AP cleaning/detection or cell-intrinsic analyses.
- Run package-level import checks in `ephys_behavior_analysis`; a bare system
  Python without PyQt5 is not a supported environment.

## Verification

Run the relevant committed tests in `tests/`; scale verification to the change
and use synthetic data for regression coverage.

Keep the package root clean after testing. Root-level `.pytest*`, `.validation*`
and misspelled `.validaation*` items are generated test/preview artifacts, not project inputs;
run pytest with its temporary directory and cache outside this package when
practical, then remove generated artifacts after the checks finish. Before any
cleanup, verify each target is untracked, stays inside the package root, and is
not a source file or fixture. Preserve `tests/`, examples, lab data, and other
unrelated files. Historical validation paths mentioned in the guides may no
longer exist after cleanup.

```powershell
python -m compileall -q sippylab_analysis run_analysis.py run_intermediate_structure.py run_gui.py
python -c "import sippylab_analysis; print('import ok')"
```

For GUI/QC changes, use an offscreen smoke test where possible, then state what
still requires interactive or real-data validation. Do not run the full
analysis pipeline against lab data, overwrite outputs, sync mirrors, or push
changes unless the user explicitly requests it.
