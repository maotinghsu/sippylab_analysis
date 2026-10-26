# CLAUDE.md — sippylab_analysis

Context and hard-won lessons for working on this package. Read this before
touching the ingestion / behavior-alignment / DLC kinematics flow.

## Protocol resistance and selectable comparisons (2026-10-26)

The characterization examples (MTH146 cells 1–4) record a 500 ms current
injection, from 0.5 to 1.0 s in a 2 s sweep. The user confirmed a total-resistance
window **200–500 ms after onset**, i.e. 0.7–1.0 s in these examples. The new
`infusion_resistance` module uses the preceding 500 ms mean Vm as baseline:

- Rs = 1000 * (Vm at onset +1 ms - baseline Vm) / nominal step pA.
- Rt = 1000 * (mean Vm on [onset+0.2, onset+0.5) - baseline Vm) / nominal step pA.
- Rm = Rt - Rs, all in MOhm.

Use the actual sampling rate, a half-open total window excluding the current-off
sample, and linear interpolation only if the 1 ms point lies between samples.
Do not bridge missing samples or shorten incomplete windows. Reject unavailable
triplets with reasons; negative values are preserved with a QC warning. Existing
nominal 25 pA assignment/tolerance and MSN equal-level aggregation remain. Non-MSN
uses the first accepted selected-step sweep per characterization recording and
the established -200 pA fallback; the cell-wide convenience summary uses the
first selected sweep. Group comparisons use the separate recording summaries.

Characterization QC shows Rs/Rt/Rm and the measurement locations, while keeping
the historical full-step value explicitly labelled. Intermediate v1–v4 schemas
accept the optional `intrinsic_properties/resistance_analysis` branch, with method
`resistance_v1`, parameter snapshot, source/QC/timing/signal-digest signature,
per-sweep values, per-recording and level summaries, counts, and assignments.
New saves calculate missing results and verify HDF5 summary/provenance readback.
Existing `membrane_resistance` data are not rewritten or treated as the new Rm.
`intrinsic_summary.csv` retains its old column for compatibility, explicitly
duplicates it as `legacy_full_step_resistance_MOhm`, and adds `resistance_series_MOhm`,
`resistance_total_MOhm`, `resistance_membrane_MOhm` and method version. The additional
`resistance_recordings.csv` preserves recording-specific values/period assignments.

Group GUI: **Intrinsic property analysis > Resistance analysis**. Load the
characterization recording roster (no session/video arrays); select revisions
and recordings and edit Date, Treatment, Dose and Period. Unique saved session
conditions can suggest a condition; ambiguity stays blank. Period defaults to
Characterization, not an invented PRE/POST assignment. Use PRE, POST, Following 1,
or explicit custom labels for separate characterization recordings. Parameter
controls are milliseconds from injection onset. Analyze reuses compatible saved
results or calculates missing ones; Reanalyze forces computation from saved raw
signals and QC. The legacy saved-test browser remains read-only.

Group units are mouse/date/raw cell. Average eligible repeated recordings within
each condition/period before equal cell weights. Preserve distinct type, region,
treatment and dose; add DS groups from DMS/DLS, and honor the existing group-only
mouse/cell exclusions. Deduplicate repeated session references, require a single
dataset revision per physical cell, and retain individual excluded recordings.
Select two groups, a resistance metric, and independent/paired mode, then Add
comparison. Only added comparisons are exported. Independent comparisons use
two-sided Mann-Whitney U and reject shared cells. Paired comparisons intersect
cell identities and use Wilcoxon signed-rank; all-zero differences return p=1.
Both require at least two cells/side or two pairs. P-values are unadjusted and
labelled; export mean/SEM, cell/mouse counts, values, pair differences and reasons.

Resistance exports use the existing versioned intrinsic group saver, now
`infusion_group_v13`, with a `resistance` branch, six resistance CSV tables,
selection/parameter JSON, and optional group/individual/selected-comparison
figures through the shared exact-layout PNG/SVG/AI path. Native sweep previews
keep all samples. Save enriched intermediate revisions loads one full source
at a time, inserts analyzed data/assignments, and saves a new completed run;
original intermediate files, legacy intrinsics and tracking are preserved.

Validation: 710 full-suite tests passed with six existing library/version
warnings; after the final non-MSN multi-recording QC preview and legacy-label
changes, 102 focused resistance/workflow/batch/saved-preview tests passed.
Compilation and package imports passed in `ephys_behavior_analysis`. Use
`conda run --no-capture-output -n ephys_behavior_analysis` when the shell is not
activated; the native SciPy runtime needs the environment's library paths.
Synthetic GUI scrolling/assignments and individual/group/comparison PNG/SVG
exports were inspected. Read-only MTH146 cell 3/4 characterization diagnostics
confirmed eight available current levels and the exact 1 ms / 200–500 ms windows.
Unreviewed example values (Rs/Rt/Rm, MOhm) were 70.657/107.903/37.246 for cell 3
and 30.113/48.428/18.315 for cell 4; these are diagnostics, not human-approved QC.
Artifacts: `C:\CodexWorkspace\test\resistance_visual_20261026`. No experimental
source recordings or existing intermediate/output runs were overwritten.

## Infusion folder dose codes (2026-10-13)

Full folder names retain `MouseID_TreatmentDose_YYYY-MM-DDTHH-MM-SS`.
The shared `video_storage.parse_recording_info` interprets exactly three or four
integer dose digits as hundredths of mg/kg: `cocaine075` -> 0.75, `Cocaine150` ->
1.5, `Cocaine1000` -> 10, and `Cocaine1500` -> 15. Decimal arithmetic preserves
exact values; `RecordingInfo` keeps its normalized mg/kg string representation.
Other numeric formats retain their literal values, including older `Cocaine10`
and `Cocaine7.50`; undosed `Saline` remains 0. Treatment spelling, mouse ID and
recording date retain existing behavior.

Both infusion pairing and standalone recording details use this parser, so
their editable dose fields and new output paths receive physical mg/kg values.
Manual entries and stored metadata are already in mg/kg and are never decoded.
Existing saved results and output folders are not migrated or renamed.

Validation: all 20 focused dose/parser/dialog checks passed, including output
paths and manual overrides. The broader storage/infusion-batch run passed 89
tests; one unrelated fresh-DEEPLABCUT import check failed in py-cpuinfo CPU
detection. Package import and compilation passed in ephys_behavior_analysis.

## Illustrator-compatible infusion exports (2026-10-12)

The user selected Arial as the default infusion font. Shared figure preparation
and saving apply it to generic sans-serif text, retaining explicit font choices
and global Matplotlib settings. This removes the long default font stack that
Illustrator 2026 imported with inconsistent substitutions. SVG keeps live text,
embedded PNG images, panel groups, exact dimensions and native trace geometry.
Custom fonts still need to be installed in the editing application.

Popup/toolbar Save offers **Adobe Illustrator (*.ai)**. Group and paired-pupil
batch saving have an optional **Also save AI** checkbox (off by default, dependent
on Save PNG + SVG figures). Both save APIs accept an additive `save_ai=False`
keyword. Normal exports never launch Illustrator or require its installation.

`infusion_illustrator` uses Windows PowerShell COM and Illustrator's native
`IllustratorSaveOptions` with PDF compatibility and embedded linked files. It
opens only its temporary SVG/AI documents, checks dimensions/editable label count,
saves and reopens the AI to check text preservation, closes its own documents,
and restores the prior active document and interaction level. Only then does it
replace the requested destination. Missing installation, busy Illustrator,
timeouts or failed checks raise actionable errors; existing destinations survive
and batch completion remains unpublished. There are no new Python dependencies.
See [Adobe's AI save options](https://helpx.adobe.com/illustrator/using/saving-artwork.html).

Validation: **108 focused tests passed**, including optional AI routing, failed
save isolation, embedded SVG images, font defaults/explicit choices, toolbar
suffix handling, batch completion and existing figure previews. Actual Illustrator
30.8.2 opened the SVG with 40 live labels and the intended Arial/Times New Roman
fonts; a separate font/size edit survived native AI save/reopen. Synthetic trace,
heatmap and group/individual pupil AI exports passed native text/page-size checks.
Artifacts are under `C:\CodexWorkspace\test\infusion_illustrator_20261012`.

## Editable infusion SVG text (2026-10-12)

`infusion_figure_layout.save_exact_figure` saves SVG labels as live text using
an export-local `svg.fonttype='none'`, matching the Go/NoGo workflow. Titles,
axis/tick/colorbar labels, legends and annotations retain their fonts and positions
and can be edited independently in Inkscape. Existing panel groups and exact
canvas dimensions remain; no tight cropping or global font-setting changes.
Popup/toolbar and group batch exports already share this saver; paired-pupil
batch exports now use it too, retaining their 150 DPI. Existing saved figures
must be re-exported to gain editable text. No analysis or schema changes.

Validation: **39 focused tests passed** for figure layouts, popup/toolbar saves,
group batch exports and pupil comparison. Regression checks include multiline
text, Unicode/scientific labels, retained fonts, dimensions and restoration of
global settings after successful/failed saves. Inkscape command-line editing
verified an independent label font/size/position change and panel movement;
rendered trace, heatmap/colorbar and pupil examples were visually inspected.
Synthetic artifacts are under `C:\CodexWorkspace\test\infusion_svg_editable_20261012`.

## Within-mouse cocaine minus saline pupil comparison (2026-10-09)

**Movement-related analysis > Pupil dynamics > Cocaine − Saline** has an
independent Run and Export workflow. Select treatment doses, then one cocaine
and one saline recording per mouse; unique candidates are selected automatically,
while ambiguous recordings/revisions require explicit selection. Pair choices
reset when the dataset catalog changes and are never saved as global defaults.
The metadata catalog exposes measured-infusion availability without loading
video/traces. Follow-ups without their own measured onset are unavailable.

Each selected recording uses the shared blink cleanup and its saved pupil
z-score baseline. Align time zero to each first measured infusion onset, calculate
mean finite z-score within non-overlapping onset-anchored bins (default 1 s), then
subtract **cocaine minus saline within mouse**. Require complete timestamp spans
and default 80% valid coverage for both recordings. Coverage uses frame-centred
exposure capped at median spacing, as in movement analysis. Any bin intersecting
a camera gap or pupil-affecting QC exclusion, including an exclusion between
samples, is unavailable. Do not fill or extrapolate these gaps or renormalize.

Group summaries equally weight eligible mouse differences in each bin, report
N per bin and sample-SD/sqrt(N) SEM (NaN for N < 2), and perform no significance
test. Mouse exclusions affect the group only; individual curves remain available.
Cell/ramp exclusions and neuronal regions/types do not affect pupil grouping.
Individual figures show the two treatment curves and their difference; group
figures show mouse differences, mean/SEM and N. Positive difference denotes a
higher standardized pupil value under cocaine, not a pixel-diameter difference.

Pairs, bin settings, relevant mouse exclusions, source revision changes and
applied blink edits invalidate paired-pupil results. Whisker/face approvals and
Vm/LFP/ramp results remain independent. The shared revision validator is reused
without requiring neuronal region metadata. Source checks protect popup saves
and exports. Output is `Infusion_Group/Pupil_Comparison/run_NNN`: mouse/group
bin CSVs, pairing/configuration JSON with cleanup provenance and outcome reasons,
optional PNG/SVG figures, and a completion marker written last. Source datasets
and the existing intermediate schema are unchanged.

Shared Run/Save actions route to the paired-pupil workflow while its tab is
selected, so movement-event approval cannot accidentally gate this comparison.
Validation: **456 infusion tests passed**, including 24 paired-pupil tests, with
the existing WaveSurfer-version warning. After the final shared-action routing
change, **66 focused tests passed**. Synthetic 1300x800 pairing/scrolling screens,
individual treatment/difference figures and group mean/SEM/count figures were
visually checked under `C:\CodexWorkspace\test\pupil_pair_visual_20261009`.
Experimental sources and analysis outputs were not modified.

## Editable group pupil blink cleanup (2026-10-09)

Group QC > Tracking / video now has a scrollable **Pupil blink cleanup** panel.
Cleanup starts disabled for each recording. Saved eye-closed intervals seed an
editable table; users may select/add intervals on the pupil trace, edit bounds,
disable intervals, and inspect an original-trace overlay. Default padding is
100 ms before / 200 ms after, with a 1 s maximum anchor-to-anchor span. Preview
is temporary, Apply persists per source revision, and Reset restores applied
settings. A separate restore action reinstates saved blink marks/default padding.

`infusion_pupil_cleanup.clean_pupil` is shared by the synchronized viewer and
pupil dynamics. It linearly interpolates native WS samples only inside selected
blink intervals with finite bounding anchors. Camera gaps, all-signal exclusions
(including between-frame exclusions), coverage boundaries, unrelated NaNs,
recording edges and overlong spans remain unfilled. Manual intervals explicitly
mark their core as blink-related; padding alone cannot convert unrelated missing
data into blinks. Pixels and saved z-scores use identical bounds, preserving the
original baseline. Source HDF5/tracking, other signals and group results stay
unchanged. Applied edits invalidate pupil figure previews and dependent paired
pupil comparisons.

Pupil dynamics figures use the applied configuration, visibly identify filled
segments, and retain native points without line simplification. Its CSV export
includes original/cleaned pixels and z-scores, timestamps, removal/fill masks and
gap/connections flags; the companion JSON contains source identity, settings,
intervals and fill outcomes. These per-recording exports use the user-selected
destination and no statistical aggregation. Group settings use hashed revision
identities; no intermediate schema migration is needed. These rules supersede
the historical group-pupil no-interpolation description below; legacy pupil
analysis and saved closures remain unchanged.

Validation: **432 infusion tests passed**, including 23 blink-cleanup checks,
with the existing WaveSurfer-version warning. Offscreen synthetic QC, scrolling
at 1300x780, pixel/z-score switching, playback, and exported pupil figures were
checked. Artifacts are under `C:\CodexWorkspace\test\pupil_blink_visual_20261009`.
No experimental analysis pipeline or source-recording edits were performed.

## Scrolling panels and independent ramp-change comparisons (2026-10-08)

Dock workspaces now sit inside resizable scroll areas. The Panels menu, docking
and saved layouts remain available while lower sections can be reached by
vertical scrolling in smaller windows, including the ramp exclusion controls.

Single-group ramp figures now contain only paired reviewed rheobase values.
The Ramp rheobase page adds Compare changes with two group selectors. The second
selector requires the same region, cell type and PRE/POST or Following timepoint
and a different treatment/dose. Each included point is one cell's comparison
minus PRE after existing ramp/broad exclusions and sweep/repeat pooling.

The user confirmed independent cells across treatment groups. Comparisons show
cell points and mean +/- SEM and use a two-sided Mann-Whitney U test with SciPy's
auto method. P-values are explicitly unadjusted; require at least two complete
cell pairs in each group and no shared mouse/date/raw-cell identities. Otherwise
show descriptive data and a test-unavailable reason. Following comparisons use
the same Following index and original PRE, never mixing timepoints or regions.

Additive v12 results include ramp_comparisons and ramp_comparison_cells CSVs,
HDF5 comparison data, and batch figures for every compatible pair; previews and
exports share the calculations. Old result dictionaries derive comparisons from
their saved groups. This is the requested exception to the earlier prohibition
on between-condition tests; other analysis tests remain unchanged.

Validation: all **409 infusion tests** passed, including 12 new comparison and
scrolling cases, with the existing WaveSurfer-version warning. A synthetic
1300 x 780 window scrolled to its bottom controls; the single-group rheobase
and independent-group change figures were rendered and visually inspected.
Artifacts are under `C:\CodexWorkspace\test\ramp_compare_visual_20261008`.

## Separate ramp timepoint exclusions (2026-10-08)

Ramp rheobase has a pre-analysis Ramp group exclusions panel. Check Exclude PRE
or Exclude POST on an original recording, or Exclude Following on each later
recording. Keys use the saved dataset path/raw-cell/session plus physical
pre/post period, so an excluded POST follows that measurement when its role
changes to Following. Missing periods and LFP-only rows have disabled controls.
Original-source information is shown alongside recording identities.

Exclusions apply before sweep pooling/deduplication/minimum counts. PRE excludes
its own baseline contribution and dependent Following comparisons; POST leaves
PRE available for Following. Later timepoints keep their original numbering.
Existing broad mouse/cell exclusions still apply. Saved values/counts, individual
sweep previews and other signal analyses remain available. Complete pairs and
equal cell weighting remain unchanged, including DMS/DLS/DS groups.

The controls start empty, survive adding files, clear with dataset selection,
and invalidate only Intrinsic property analysis. Clear ramp exclusions leaves
the broad exclusions intact. Additive v12 exports save ramp_exclusions.json/CSV,
HDF5 configuration/audit and separate group eligibility/counts/reasons. The audit
includes direct exclusions and dependent Following baselines with source IDs.
Existing callers/results without the optional ramp_exclusions field default to
no ramp exclusions; no intermediate migration or source-data changes are needed.

Validation: all **397 infusion tests** passed in ephys_behavior_analysis, including
19 new ramp-exclusion cases, with one existing WaveSurfer-version warning.
After final panel spacing/layout changes, **80 focused tests** passed. The panel
was rendered and visually checked offscreen using synthetic recording metadata;
previews are under `C:\CodexWorkspace\test\ramp_exclusions_visual_20261008`.
Ramp dock layout uses a new key because inserting a panel changes old positional
dock identities; other saved workspace layouts retain their existing keys.

## Actionable saved-version conflicts (2026-10-07)

Group analysis validates the effective category selection in the GUI before
starting a worker or asking for movement QC. Multiple selected saved versions
still require an explicit choice: the dialog lists every conflicting table row,
recording and source HDF5 path; those rows are highlighted and scrolled into view.
Uncheck all signal selections on the unwanted copies. Group-only mouse/cell
exclusions preserve individual recordings and therefore cannot resolve duplicate
saved versions. Backend callers receive the same conflict before LFP ordering
or data loading. Category filtering is shared to keep both validation paths equal.

Validation: all **370 infusion tests** passed, including six new checks for
pre-worker conflicts in each category, row/path reporting, conflict clearing,
explicit revision choice and backend ordering. The warning was rendered and
visually checked offscreen. Sources and saved outputs were unchanged.

## DS groups and group-only exclusions (2026-10-07)

Whole-cell infusion groups now add DS (DMS + DLS) alongside the recorded regions.
Eligible repeats average within mouse/date/raw cell, then cells receive equal
weights across regions. Vm/rate, moving/fixed summaries, PSD/power/heatmaps,
movement-aligned Vm and ramps share this membership rule. Conditions, cell types
and ramp comparison timepoints remain separate. LFP regions are unchanged.

The shared dataset area has mouse/cell group-exclusion checklists and a status
column. Mouse exclusions affect all group signals; cell exclusions use the full
mouse/date/raw-cell identity and affect Vm and ramps only. Individual analyses,
native previews and source metadata remain available. Follow-ups cannot restore
excluded units; changing the movement-event minimum retains exclusions.
Changes invalidate results and require rerunning the desired category.

Exclusions start empty, survive adding files within a window, and clear with
dataset selection. They are not application-wide defaults. Additive v12 exports
include group_exclusions.json, group_exclusions.csv (recording/signal/reason),
and HDF5 group_exclusions/group_exclusion_audit. Empty group cohorts are valid
and can still save individual results. No source-intermediate migration is needed.

Validation: all **364 infusion tests** passed in ephys_behavior_analysis with
offscreen Qt/Agg and one existing WaveSurfer-version warning. Nineteen new cases
cover cell weighting, metric eligibility, independent signal scopes, linked
membership, movement regrouping, GUI invalidation and JSON/CSV/HDF5 provenance.
The exclusion checklists and DS PSD/heatmap/paired figures were rendered and
visually inspected; PNG/SVG previews are outside the package under
`C:\CodexWorkspace\test\ds_exclusions_20261007\visual`. No experimental analysis
was rerun and no source data were changed.

## First-trial LFP groups and PSD uncertainty (2026-10-06)

The latest user rule supersedes historical all-trial LFP averaging below. Every
LFP group average uses only the earliest selected infusion trial per mouse,
treatment and dose, across dates. Choose the cohort before metric validity or
movement-event thresholds; never substitute a later trial for missing data.
Order by acquisition date and saved WaveSurfer sweep start, then use unique
filename acquisition counters when timestamps are absent. Ambiguous ordering
requires selecting one candidate. Keep all selected recordings individually
available. Linked follow-ups contribute only through a retained source trial.
Vm repeats still average within cells; behavioral rates retain mouse aggregation.

Group PRE/POST PSD averages eligible Hann windows within recordings, then Vm
repeats within cells and cells equally, or retained LFP trials equally. PRE and
POST are independently available. Frequency-wise SEM is sample SD/sqrt(N) across
cells or mice, unavailable for N < 2; individual PSD has no SEM.
Power / heatmaps Individual now includes PRE/POST comparison-band power (default
1–4 Hz), averaged PRE/POST PSD, and a separate three-period power figure for each
selected linked follow-up. Popup and batch saving share the same descriptors
and layout presets; LFP power/PSD/colorbars use scientific e notation.

New group exports use infusion_group_v12, retain first-trial selection provenance,
and add psd_groups.csv (period/frequency mean, SEM, N, mouse count and units) plus
lfp_trial_selection.csv. Source intermediates and old result runs are untouched.

Validation: the full package suite passed **534 tests**, with six existing
library/version warnings, in ephys_behavior_analysis using offscreen Qt/Agg.
Compilation and package import passed. New cases cover fixed cohorts before
analysis failure, ordering/ambiguity, all LFP summaries, independent PSD periods,
cell-weighted SEM, excluded-source follow-ups, all six new signal/figure popup
toolbar-save combinations, batch PNG/SVG exports and v12 HDF5/CSV provenance.
Representative Vm/LFP group PSD and individual comparison plots were rendered
and visually inspected. Generated verification artifacts were kept outside the
package and removed after validation; no experimental pipeline was run.

## Current infusion group categories (2026-10-06)

### Recorded-signal power update

The user's explicit raw-power choice supersedes all historical processed-signal
or moving-power rules below: power/PSD/heatmaps now use recorded Vm with APs
retained and recorded LFP without an additional bandpass. Exclusion-aware saved
arrays, original sampling rates and gaps remain authoritative. Hann timing stays
editable at its existing 2 s / 0.5 s defaults; no new 4-second default was selected.
Hann tapering, per-window constant detrending and Welch-style PRE/POST spectral
averaging remain. Individual heatmap columns and band-power time points have no
additional temporal averaging. Absolute power uses mV² for Vm and µV² for LFP.

`infusion_group_power.py` integrates each Hann PSD independently and groups the
result on the spectral time grid, retaining cell/trial weighting and mouse counts.
Power / heatmaps owns the time-course band (existing `bin_power_*` settings,
default 1–10 Hz) and comparison band (default 1–4 Hz). Moving summaries retains
voltage/rate and now owns LFP filtering for voltage/SD/movement. Those processing
settings cannot alter power values or edge coverage. Invalid LFP voltage filtering
reports unavailable voltage metrics while preserving valid raw power.

Exports advance to `infusion_group_v11`, including `power_series` for recordings
and groups, plus power_recordings/power_units/power_groups CSVs. Store input_signal,
AP/filter flags, no-smoothing/no-normalization labels and missing-window reasons.
Current moving and fixed Vm/rate outputs contain no power; the interval helper
retains optional legacy band summaries for direct callers. Linked follow-up power
uses recorded samples on the original infusion clock and remains absolute.
The earlier category implementation/validation below describes its original v10 state.

Validation: the final focused run passed **82 tests** for raw power, bins/AP,
display controls and group analysis, after the broader infusion run exercised
332 cases and identified four old assertions about moving-power navigation.
Regression coverage checks recorded-sample periodograms against SciPy directly,
retained spikes/QC gaps, independence from AP/filter/moving settings, unfiltered
edge coverage, linked clocks, figure data and CSV/HDF5 provenance. Exported Vm
and LFP power plots were visually inspected. Tests used offscreen Qt/Agg and
synthetic inputs; generated outputs stayed outside the package and were cleaned.

This section supersedes the historical flat-tab, pupil-event and strict-three-ramp
rules below. `infusion_group_categories_gui.py` defines stable navigation IDs.
Shared dataset selection sits above four main tabs:

- **QC:** saved tracking/video, AP removal, whisker/face detection and individual QC.
- **Movement-related analysis:** pupil dynamics, whisker/face interval rates,
  existing PRE/POST groups and movement-triggered Vm/LFP responses.
- **Infusion-aligned Vm/LFP analysis:** fixed-interval Vm/firing rate, existing
  moving summaries/Compare, power/PSD/heatmaps, and independent PRE/POST SD.
- **Intrinsic property analysis:** ramp rheobase, saved intrinsic properties,
  Optopatch, and native Vm/LFP previews.

Results, run/export actions and invalidation belong to their category. Switching
categories preserves selections, results and layouts; movement approval cannot
block infusion or intrinsic analysis. Shared AP/filter/period controls invalidate
only their dependent categories. Saved intrinsic/Optopatch, pupil, ramp and native
trace previews can load before analysis. Missing infusion timing uses an explicitly
recording-relative clock in native previews.

Pupil events were removed from group detection and approval. The dynamics popup
uses native diameter pixels by default, optionally the saved z-score, preserving
closures, exclusions, camera gaps and measured infusion shading. It requires no
video file and makes no automated claim that infusion succeeded.

Independent fixed intervals default to **5 s** for Vm/rate and whisker/face.
Half-open bins span the full recording on first measured infusion onset, including
PRE and infusion. Coverage uses the full requested duration (default 80%). Vm
means use AP-removed samples; firing rate uses the same unique AP peaks as removal
over finite original Vm seconds. Absolute values are the initial display; a display
switch selects PRE-subtracted values. Both are exported. Behavioral rates divide
reviewed counts by valid camera exposure, pool counts/exposure within mouse, then
weight mice equally. Valid zero-event bins remain zero. The existing five-event
minimum applies only to PRE/POST groups, never short-interval rates. Existing
moving-window analysis and moving CSV exports remain available. Linked Vm bins
retain the source baseline and elapsed time without adding another cell.

`infusion_group_ramps.py` averages all accepted finite saved sweep rheobases,
deduplicating saved acquisition/sweep provenance. The minimum is editable, default
3 per side; legacy summary-only inputs retain their saved means/counts. New ramp
`expected_count` is the actual number of stored sweeps. Saved Following links or
explicit group-only source assignments compare original PRE against later saved
POST labelled **Following**; later PRE is ignored. Sources must match mouse, date,
neuron and condition. Successive Following recordings have separate comparisons.
Assignments do not edit source datasets or continuous timing. The Individual
browser selects PRE/POST/Following, mouse, neuron, then one sweep, including rejected
sweeps, and preserves original thresholds.

Intrinsic **Preview / Save all sweeps** overlays every saved characterization
sweep in the selected dataset/cell, including multiple recordings. Vm/current
remain on each sweep's native time from start; rejected sweeps are dashed and
labelled. Existing single-sweep and F-I previews remain.

Settings advance to `setup_v5`, preserving previous moving timing while assigning
independent 5-second interval defaults. Category exports use `infusion_group_v10`
and `Infusion_Group/<Category>/run_NNN`; completion markers use the same schema.
They include relevant existing tables plus fixed-bin recording/unit/group tables,
coverage, reasons, baseline provenance and ramp comparison identities. Figure
popups disconnect toolbar/editor Matplotlib callbacks before Qt child deletion to
prevent stale mouse events from updating a deleted QLabel. Keep generated test
and preview artifacts outside the package and clean them after verification.

Validation: the full suite passed **507 tests** in `ephys_behavior_analysis` with
Qt offscreen and the Agg backend. A final focused run passed **25 tests** for
categories, previews and display controls. Coverage includes half-open bins,
exposure pooling, silent/unavailable bins, source baselines and gaps, ramp sweep
deduplication/Following separation, pupil masking, intrinsic overlays, category
invalidation, exports/settings and toolbar disposal. Offscreen layouts were
rendered and inspected. No full experimental analysis or live desktop review
was run. Generated test/preview artifacts were removed after verification.

### Figure toolbar Save and reopened ramp metadata fixes (2026-10-06)

Qt reparents the figure toolbar to the popup's body QWidget when inserting it
into the layout. Toolbar Save now retains an explicit popup save callback and
clears it on disposal. Exports still use the popup's source validation, dimensions,
DPI and PNG/SVG/PDF controls.

HDF5 reloads ramp source sizes, nanosecond timestamps and numeric sweep IDs as
NumPy scalars. Ramp identity JSON now converts these to native scalars, retaining
exact integer precision and the same identities before and after saving. Never
stringify the metadata or convert timestamps to floats: that changes duplicate
detection. The source datasets and saved rheobase measurements are unchanged.

Validation: five regression cases first reproduced the reported errors. After
the fixes, **107 tests passed** across categories, figure layouts, group analysis,
group extensions and saved-test previews in `ephys_behavior_analysis` (offscreen
Qt/Agg). Coverage exercises the actual toolbar Save action for PNG/SVG/PDF,
source validation, exact PNG dimensions, disposed callbacks and HDF5 ramp
roundtrips, including aliases, conflicting values and timestamps one nanosecond
apart. Temporary test outputs were kept outside the package and cleaned afterward.

## What this is
A deduplicated Python package assembled from Mao-Ting's five original scripts
(`Individual_analysis_v2`, `Intermediate_structure`, `Intermediate_structure_v2`,
and two others). Function bodies were lifted **verbatim** — the logic is
unchanged from those validated sources. Only imports, module placement, and the
conflict patches in `README.md` were edited. **It imports cleanly and compiles.**

Used for in-vivo Go/NoGo electrophysiology + behavior + tracking analysis
(WaveSurfer ephys + Bonsai behavior states + DLC tracking of cam0 video).

## Environment
- Conda env **`ephys_behavior_analysis`** (NOT `DEEPLABCUT` — that's the
  whisker_dlc env). Some submodules (`bonsai_convert.py`, `interactive_preview.py`)
  pull in PyQt5/pyqtgraph at import; missing them breaks `import sippylab_analysis`.
- Windows; Python 3.x; key deps: `pandas`, `numpy`, `scipy`, `h5py`,
  `matplotlib`, `PyQt5`, `pyqtgraph`. Optional: vendored `pywavesurfer`.
- Repo root: `C:\CodexWorkspace\sippylab_pkg`
  (contains `setup.py`, `run_analysis.py`, the package, and `run_intermediate_structure.py`).

## Install (editable)
```bash
conda activate ephys_behavior_analysis
cd "C:\CodexWorkspace\sippylab_pkg"
pip install -e .
```
Then `import sippylab_analysis as sla` from anywhere.

## Independent infusion + WaveSurfer workflow (2026-09-14)

`infusion_intrinsic.py`, `infusion_alignment.py`, `infusion_dataset.py` and
`infusion_gui.py` implement a separate infusion HDF5 schema (v4 for new/edited
results; v1/v2/v3 remain readable, with v1 having no exclusions).
V4 records explicit same-cell no-pulse follow-up links, shared -60..0 s
reference statistics, full DLC tracking and original cam0 path. Group analysis
retains one biological unit across PRE, immediate POST and later follow-up.
Infusion tracking normally reads the original video; local VideoCache staging
is reserved for refinement and cleanup follows verified HDF5 publication.
See `INFUSION_WORKFLOW.md` for the full structure, GUI sequence and validation.
The old runners and `--wavesurfer` route remain unchanged; the new direct flag
is `--infusion-wavesurfer`. The dataset preserves raw acquisition cell IDs and
stores one versioned HDF5 per mouse under `Infusion_Intermediate/Mouse/run_NNN`.

Updated 2026-09-23: DeepLabCut is optional for GUI startup, saved HDF5/group/QC
preview and reuse of completed cleaned tracking. `video_dlc.py` probes packages
with `find_spec` in the selected external interpreter only when a tracking,
refinement, labeling or training action is requested. Never import DLC/GPU
libraries into the analysis process. Probe before ROI dialogs, closing QC or
creating job/model outputs; cancel/timeout must reap the probe child. Missing
dependencies leave saved data accessible, preserve an open refinement review,
and produce one queue failure (not an extra cancellation) when tracking is
required. Staging releases the QC cache lock and restores the prior analysis if
replacement processing fails. Analysis dependencies include OpenCV/openpyxl;
DLC, napari, helper and model stay separate. See `INFUSION_WORKFLOW.md` for
new-PC setup and retry instructions.

Updated 2026-09-16: **LFP-only recording without a patch** is a separate pairing
type, not merely an exclusion scope. From mouse information go directly to
Session pairing / Add LFP-only recordings, select behavior HDF5s and confirm
video, treatment/dose/date and per-session LFP region. Characterization,
Optopatch, cell type, Whole-cell region and ramps are not applicable. Cam0 and
Harp CSVs remain required. Logical LFP/DO3/DO2 stay WS channels 2/3/4; channel 1
may be disabled, absent or unused. Resolve recorded signal names/configured order
and active rows before applying each input's units/calibration. The example uses
DAQ terminals 0/2/19/17: never assume hardware terminal IDs equal channel indices.
Retain terminal/device provenance; reduced headers must explicitly name their
remaining signals (LFP, Harp/DO3, Syringe/DO2). Validate equal LFP/TTL lengths;
never fabricate Vm to infer duration or coverage. No-patch QC shows only available
signals, cyan selection on LFP and LFP-only (default)/all-signal exclusion scopes.
`infusion_signals.py` centralizes availability and native WS length checks.

V3 retains patched `cells/<raw_cell_id>/sessions` and adds independent root
`lfp_sessions/<session_id>` without fake numerical cells or intrinsic values.
Schema compatibility fix (2026-10-08): both dataset and session validators use
`LFP_ONLY_SCHEMAS` (v3/v4). The dataset validator previously compared against
the current v4 output version, incorrectly rejecting saved v3 LFP-only/mixed
files with "LFP-only sessions require infusion_intermediate_v3". Existing v3
files load directly for group analysis and remain v3 when saved without edits;
v1/v2 still reject nonempty LFP-only session containers.
Validation: 130 LFP-only, save/reopen, linked-session, group/category and revision
selection tests passed, plus package import/compile and diff checks. Regression
coverage includes direct group analysis of saved v3/v4 LFP-only and mixed files,
unchanged source hashes and numerical LFP means, and continued v1/v2 rejection.
`iter_sessions`/`get_session` traverse both types, including whole-mouse revised
saves. `session_summary.csv` contains all sessions with recording type/intrinsic
status; `intrinsic_summary.csv` is patched-only (header-only when none). Adding
either type to a mouse preserves existing work. Patched pairings still require
their own accepted characterization/Optopatch and QC of any recorded ramps; unrelated
unpaired cells do not gate alignment. Tracking/refinement/envs remain unchanged.

No-patch validation: 238 tests passed, six existing warnings; compilation and
launcher checks passed. The 36 added tests include actual HDF5 ADC calibration,
disabled/absent Vm, mixed save/reopen/edit and GUI lifecycle. Synthetic previews
in `.validation_infusion_lfp_views_01` were inspected. Real MTH146 behavior
calibration was checked read-only; no real no-patch file was supplied, so those
acquisition variants are synthetic tests. No DLC jobs or experimental writes.

Updated 2026-09-15: multi-cell, stage-by-stage GUI. Select all characterization
files once; infer/sort raw cell IDs and acquisition order, reject duplicate or
overlapping inputs. Each cell gets the previous-style continuous Vm/current
overview and per-sweep resistance QC, with per-cell include/reject, type, AP
peak height and Whole-cell region. LFP region is required only at explicit
session pairing (one confirmed region per cell), fixing the premature combined
raw-ID/region validation error. Rejected IDs/reasons are retained in review
metadata, never renumbered into accepted cells. Pairing rows can be bulk-added
and edited; PRE/POST ramp roles/Not recorded choices are always explicit. All recorded ramps precede the
sequential alignment queue. Continue/Retry/Stop preserve completed work; closing
QC pauses. Resume is in-memory only, not a new cross-restart batch feature.

Optional recording-sheet import reads Information, asks which date/treatment
row to use, and preserves source/worksheet/Excel-row provenance without changing
the workbook. Mouse info/genotype/Whole-cell defaults are previewed; session
treatment/dose still come from explicit video pairing, never the sheet globally.

Characterization AP peak height defaults to -15 mV and is used for both F-I
counts and AP properties; it is independent of ramp dV/dt. Automatic Optopatch
typing is restored only for initially MSN cells, with explicit confirmation of
genotype eligibility. Finite measured TTL >1 V defines ON, <1 V defines OFF
(exactly 1 excluded). Per-file mean ON Vm minus mean OFF Vm >5 mV suggests D2,
otherwise D1, for an eligible positive genotype. Check agreement across files,
not a duration-pooled average. Negative genotype suggests Undetermined MSN;
unknown genotype/missing finite ON/OFF/conflicting accepted files require manual
resolution, never a guessed D1. Explicit manual types remain unchanged. Store
per-file means/counts/delta, thresholds, proposed/final type and override reasons;
require human confirmation before publication. Fields are additive to v1.

Multi-cell validation: 175 tests passed (six library/version/deprecation warnings),
plus compile and launcher checks. Read-only MTH146 previews are under
`.validation_infusion_batch_views_04`; source workbook/H5 files, labels and model
weights were not changed and no DLC jobs were launched. Qt tests explicitly
dispose parent-owned viewers; the previous Matplotlib preview test polls for
visibility before Next, avoiding a timing-dependent 100 ms offscreen assumption.
The old runners and deferred video-storage matching remain unchanged.

Infusion trimming update (2026-09-15): `infusion_trimming.py` computes reversible
per-signal masks on absolute WS seconds, `infusion_trim_editor.py` supplies the
multi-interval editor, and `infusion_saved_qc.py` owns isolated reopened-file
edits. Default scope is Vm only; alternatives LFP only, Vm+LFP and all aligned
signals. LFP-only scope (added 2026-09-16) masks only LFP; it leaves Vm and all
behavior/piezo values and baselines unchanged and persists through save/reopen.
Intervals are half-open and require reasons. Preserve raw native arrays,
timestamps, tracking rows and ALL TTL/sync events; store masked analysis views
and use `analysis_view(session)` downstream. Never collapse time or delete AVI
frames. Only all-signal exclusions recompute affected behavior/piezo baselines,
using remaining finite samples before the ORIGINAL first measured WS DO2 and
population SD. Missing/constant baseline yields NaN plus review warning. Mask
whisker/face displacement crossing a bad interval even if it lies between frames.
Intrinsic/Optopatch/separate ramp results are not trimmed or recalculated here.

Apply then review before accepting; purple bands denote applied exclusions,
cyan denotes an uncommitted selection, grey overlay optionally displays excluded
raw values. Counts and current-video exclusion status are visible. Closing pending
QC retains drafts in memory; refinement rebuilds reapply intervals and need renewed
review. Reopened QC saves a NEW whole-mouse run and never replaces active work or
the original H5; new edits promote v1/v2 to v3. Validate masks/values/clocks/counts and
baseline statistics on publication/loading so exclusions cannot silently disappear.
See `CONVERSATION_HANDOFF.md` for the compact project snapshot and continuation
instructions. The real trimming smoke writes diagnostic PNGs only, uses existing
72,008-frame tracking, and does not approve experimental exclusions or run DLC.
Trimming verification: 199 tests passed (six existing warnings), compile and
launcher checks passed, and real screenshots were inspected in
`.validation_infusion_trim_views_01`. Existing infusion GUI tests now explicitly
dispose native widgets before QApplication teardown to avoid stale hidden windows.

MSN/D1/D2/Undetermined MSN resistance: full 500 ms injection mean minus preceding
500 ms baseline mean, divided by the current level with mV/pA -> MOhm conversion.
Use -200,-175,-150,-125,-100,-75,-50,-25 pA. Average repetitions within level, then
equally average available valid level means. Save missing/rejected/available
counts and QC decisions; no valid levels -> NaN. Non-MSN uses the selected step;
resting Vm and sag retain selected-step definitions. Current assignment uses the
measured plateau-minus-holding amplitude, rounded to 25 pA within 5 pA tolerance.

Pre/post ramp rheobase is separate from step rheobase. Use actual calibrated
current at the first AP dV/dt threshold sample (default 20 mV/ms), never peak
current or holding-subtracted current. SG smoothing remains 11/poly3 at 20 kHz
(approximately 0.55 ms at other fs); store actual fs. Average accepted valid
sweeps with explicit valid/expected counts; incomplete/no-AP cases stay NaN.

Explicitly pair behavior WS, cam0 folder and any recorded pre/post ramps. WS sample 0 is the
reference; channel 3 is DO3, channel 4 is measured syringe DO2. Match complete
ordered DO3 pulses only after equal-count and >=3-pair checks. Robust affine fit:
Huber scale 1 ms, >=80% and >=3 accepted pairs within 5 ms at both edges, accepted
edge RMS <=2 ms by default. Independent DO2 CSV discrepancies >5 ms require a
written QC override. The authoritative infusion edges remain WS channel 4.

Map camera-relative hardware seconds via camera->PC and DO3 PC->WS transforms;
retain hardware gaps. Harp piezo uses native harp_elapsed_s/voltage_v on the
established shared session zero, never a WS piezo channel. **DO3 CSV is PC time;
there is no independently measured Harp hardware->WS calibration.** Report this
limitation and camera->PC fit residuals. Retain native arrays and separate WS
seconds/floating sample positions; outside coverage is unavailable, not resampled.
Normalize behavior/piezo using pre-first-measured-WS-DO2 mean AND population SD.
Seven-panel QC shows Vm/LFP, pupil/whisker/face, piezo/video, with only face_2 among
facial tracking points. Reopened HDF5 uses stored predictions/metrics without DLC.

The source-path matching bug remains explicitly deferred; no duplicate folder
merging/deletion or matching-rule changes are part of this workflow. The new GUI
does not expose legacy standalone cache cleanup, whose saved-output checks are
format-specific. Existing DLC workers/refinement remain separate DEEPLABCUT jobs.

Windows validation found SciPy LAPACK could terminate natively if OpenCV loaded
first. The launcher adds the analysis environment's native DLL path and warms
SciPy's LAPACK before GUI/OpenCV imports; test bootstrap does likewise. No package
installation/environment changes were made. New code uses existing scientific
methods rather than changing filters to avoid that environment issue.

Real-example validation: cell 3 R=107.567 MOhm (8/8), pre=400.527 pA (3/3),
post=337.501 pA (3/3); cell 4 R=49.097 MOhm (8/8), pre=520.460 pA (2/3),
post=506.535 pA (3/3). These are unreviewed automatic candidates. Cell-4 pre
sweep0039 reaches only ~7.16 mV/ms in the ramp and is unavailable at threshold20.
DO3 RMS=0.561/0.879 ms for Saline/Cocaine (38/38 and 37/37 pairs); DO2 errors <1ms.
Full Cocaine video decode matched 72,008 tracking/timestamp rows; no camera-clock
gaps, three native piezo gaps. QC screenshots are `.validation_infusion_real`.
Validation reused explicitly selected existing cleaned DLC; no inference,
training, source mutation or automatic human-QC approval occurred.

## Infusion group trials and editable popup figures (2026-10-04)

The infusion group workflow uses one **LFP trial per distinct infusion recording**,
keyed by mouse/date/source recording (session ID fallback), including different
recordings from the same raw neuron. Dataset rows, individual selectors, movement
heatmap rows and CSV/HDF5 units retain trial identity and readable mouse/date/neuron/
source labels. One LFP region per selected mouse is resolved on copied metadata:
RSP aliases RSC, missing values inherit a unique known region, and conflicts block
analysis. Saved intermediates are never changed. Vm and ramp grouping remains per
mouse/date/raw cell; behavioral movement rates remain per mouse.

All LFP paired metrics, PSD/heatmaps, moving summaries and movement traces use
separate trials, equal trial means and SEM, with distinct mouse counts alongside
trial counts. These LFP results are descriptive; do not run Wilcoxon or present
trial SEM as across-mouse uncertainty. The movement event minimum applies per
LFP trial/period. Linked later sweeps attach to the original infusion trial,
including movement results, without increasing N.

Figure previews are popup-only. Each applicable step has **Preview / Save figure**;
tracking has **Preview tracking / Save image**. Drag application dock headers to
rearrange sections and borders to resize, or use **Panels / Reset layout**. The
figure popup edits inches, export DPI, axes/colorbar rectangles, title/caption and
legend positions. Numeric controls or dragging the selected panel work; drag its
lower-right corner to resize. Window resizing affects the viewport, not export
inches. PNG/SVG/PDF preserve the edited canvas dimensions without tight cropping.

Figure presets are keyed by family and structure (safe hashed HDF5 keys), stored
under `figure_layouts_v1` in QSettings, and restored on subsequent previews. Popup
window/editor-dock geometry and application dock arrangements use independent
versioned keys; controls provide a layout reset. Group saves snapshot presets in
`display_settings.json` and HDF5, and batch PNG/SVG exports apply the same presets.
Display edits do not recalculate metrics or invalidate movement reviews. Source
checks and invalidation prevent saving stale selections. Tracking remains a
synchronized read-only video/trace popup with rearrangeable panels and PNG capture.

New group output is `infusion_group_v9`; v1/v2/v3/v4 intermediate readers remain.
The 13 tabs include Tracking / video at step 2: moving controls are step 7, power
and LFP filter controls step 8, SD step 9, intrinsic/Optopatch steps 10/11, ramps
step 12 and Vm/LFP traces step 13. Earlier dated notes below describe the previous
UI numbering or schema where indicated. The legacy Go/NoGo LFP workflow still
uses mice as its statistical units.

Validation: the complete suite passed (473 tests, six existing warnings). After
the final popup zoom and tracking snapshot adjustments, 64 focused GUI tests
passed; the final 18 trial/layout/link checks also passed. Synthetic offscreen
power, intrinsic and synchronized tracking views were visually inspected.
Tests cover separate LFP acquisitions from one neuron, trial/mouse counts,
follow-up association, movement thresholds, dock restoration, stale-source
blocking, exact export dimensions and saved layout roundtrips through HDF5.
No experimental analysis outputs were overwritten. Generated test and preview
artifacts were removed after verification; live desktop interaction and a full
experimental group run were not performed.

## Infusion group movement extension (2026-09-24)

`infusion_group_movement.py` adds reviewed movement detection from the saved
WaveSurfer-aligned cam0 metrics. The detector uses pre-infusion-referenced signed
pupil diameter changes and saved whisker/face displacement z-scores; actual
camera timestamps, blink flags, camera gaps and analysis_view masks guard onsets.
The GUI edits threshold (3 z), minimum separation (1 s), quiet baseline
(0.2 s, mean below 0.2 z), and event epoch settings (-1..+2 s, baseline
-1..-0.5 s). Each recording and event type must be approved or rejected after
preview; decisions are keyed by source revision and criteria in local QSettings.
Movement selection is independent of Vm/LFP/ramp selection. PRE/POST event rates
use valid camera seconds and mouse-weighted groups. Infusion-period events are
reviewed/exported only. Complete event-aligned epochs use applied AP removal for
Vm and the configured LFP filter, with unit means/SEM and individual-unit heatmaps.
The individual QC panel order is Vm, LFP, pupil, whisker, face (Vm omitted if
unavailable). Group exports advance to infusion_group_v6 and include movement
decisions, event lists, epochs, rates and group traces.

## Optional ramps and infusion group analysis (2026-09-16)

PRE and POST availability is independently Recorded/Not recorded in pairing.
The latter requires no files and skips only that ramp's queue/QC gate. A recorded
test with missing files or failed QC remains blocking. `missing_ramp()` stores
status=not_recorded, mean_pA=NaN, zero counts and empty sweeps. Present old ramp
results default to recorded; v3 has additive status fields/CSV columns, not a
new incompatible schema. Characterization and Optopatch rules are unchanged.

`infusion_group.py`, `infusion_group_plots.py`, and `infusion_group_gui.py` add
the independent **Infusion group analysis** launcher mode (`--infusion-group`).
Metadata-only catalog, independent Vm/LFP selections, explicit duplicate-revision
resolution, sequential validated dataset loading, native analysis_view signals.
No videos, DLC, legacy runners or real source writes are needed. Acquisition
identity for revision detection is mouse/date/source_recording_id (fallback WS
filename/session ID); this does not alter deferred video cache source matching.

Editable half-open PRE bounds use first measured DO2 onset; POST uses final
measured offset. Defaults: -60..0 / 0..60 s and 80% requested coverage, never a
shortened denominator for recordings with missing ends. AP removal uses the configurable
infusion_group_ap helper on contiguous finite Vm segments only. Group LFP now
defaults to an editable 1–50 Hz fourth-order SOS Butterworth band-pass, applied
forward/backward (zero phase) separately per finite run. Exclude 3/low_hz seconds
at both edges; short runs stay NaN and coverage losses are reported. Disable the
filter to use unfiltered LFP. Never AP-clean LFP. Raw inputs/masks/clocks remain
unchanged; this does not alter legacy LFP paths. Pair complete recording
means, then equally average repeats in a cell/condition for Vm. LFP recordings
remain separate trials within each condition. Vm identity is mouse+acquisition date+raw ID, not raw ID alone. Separate
treatment/dose/region, additionally cell type for Vm; never restrict LFP by type.

Power uses native-rate periodograms in complete, editable periodic Hann windows:
defaults 2 s window / 0.5 s step = 75% overlap (updated 2026-09-17). Common centers
are integer multiples of the selected hop relative to first onset, with constant detrend,
density scaling and no padding. Reject every window crossing an exclusion,
nonfinite sample or recording boundary. Use shared 1/window_s frequency bins in
1–10 Hz (0.5 Hz by default; no artificial 0.1 Hz detail). Only band endpoints and
native sample rounding need interpolation. Save actual native spacing. PRE/POST
PSD means require >=80% of requested complete windows plus sample coverage;
integrate density with trapezoidal integration for band power in mV²/uV².
This is Welch-style averaging of modified periodograms; each heatmap column is a
single segment spectrum. No whole-recording z-score or baseline-relative dB.
Filtering attenuates power near the cutoffs, including the 1 Hz display boundary.

Pre/post trace SD is population SD (ddof=0) of AP-removed Vm or processed LFP,
using the same windows/coverage. Average complete metric pairs within biological
units; never pool samples. Trace SD is distinct from across-unit SEM. Independent
Ramp checkboxes select saved reviewed rheobase means without rerunning detection.
Require >=1 accepted sweep and a finite mean each side, or optional strict 3/3
each side. Counts/reasons are shown in the ramp tab and ramps.csv; missing ramps
do not block Vm/LFP, and unavailable continuous signals do not discard ramps.
Ramp units are cells split like Vm, not characterization step rheobase.

The twelve group tabs include movement review/results, SD, intrinsic properties,
Optopatch, ramp rheobase, Vm/LFP traces and raw/AP-removed Vm. Native
traces load on demand from the unchanged source; every native sample is retained
in previews and exports, with line-path simplification disabled. No downsampling
or min/max envelopes. Display ranges are relative to first onset and never crop the
segments used for filtering. Purple=QC/nonfinite gap, orange=filter guard/short
segment, grey=infusion. Recorded Vm (APs retained) is above filtered LFP, sharing
time but using independent voltage axes. Single-signal sessions show one panel;
LFP before/after remains a separate shared-axis diagnostic. Source stamp changes require reload.

Updated 2026-09-21: the Vm tab also contains recording and group interval
time courses for mean Vm, mean processed LFP, integrated band power for both,
and Vm firing rate. Bins are half-open, aligned to first infusion onset across
the full recording, and assessed against the full selected duration at boundaries.
Duration is editable in step 3 (default 10 s), with Apply/recalculate. Shared
sample boundaries avoid duplicate/omitted samples for decimal interval lengths.
Existing coverage (default 80%) applies separately to means/rates and complete
spectral windows. Power averages complete Hann windows fully within each bin,
then integrates the editable band (default 1-10 Hz). PRE/POST comparisons have a
separate shared editable band (default 1-4 Hz), and Vm/LFP spectrum ranges are
independently editable (default 1-10 Hz). Longer-than-bin Hann windows give unavailable bin power.
Means/PSD use applied AP settings/filtering. Rate uses unique peaks detected
before interpolation within original finite Vm runs, divided by valid seconds;
valid silent bins are zero, insufficient/missing bins unavailable. Detector is
the per-recording configurable dV/dt method (defaults CIN 10, others 15 mV/ms, 2 ms separation).
Average Vm recordings within cells before metric-specific mean/SEM/N; LFP
recordings remain separate descriptive trials with distinct-mouse counts. Export additive HDF5 bins and
bins_recordings/bins_units/bins_groups CSVs with validity and coverage provenance.

Updated 2026-10-01: step 6 replaces the interval results above with centered
overlapping moving windows. Width and step are editable (defaults 10 s and 1 s);
centers align to first measured infusion onset, and only complete in-recording
windows are shown. Native-sample means, unique AP count / valid Vm seconds, and
complete Hann PSD windows inside each moving window provide the three metrics.
Signal-specific QC exclusions invalidate crossing windows. Each metric subtracts
its own selected recording PRE baseline before repeat and equal-biological-unit
averaging. Group and Individual previews remain separate; Compare overlays any
two distinct curves with matching signal and metric, including mixed levels.
Batch saves `moving_recordings`, `moving_units`, `moving_groups` CSVs and HDF5
schema `infusion_group_v8` at that time (now v9); the legacy interval helper remains callable for old
scripts but does not drive step 6 or its exports. General Qt settings use
`setup_v4`, mapping an older saved `interval_s` to moving width when migrating.

Voltage, power and rate interval plots show each recording's metric minus its selected PRE-window
baseline, before repeat/unit averaging. Compute baselines directly from that
window, independently of bins: valid processed-sample voltage mean, integrated
mean PSD in the same editable band, or unique AP count / valid seconds. Baseline
coverage is metric-specific; absent baselines make deltas unavailable while
absolute values remain. Persist absolute/baseline/delta values, reasons and
coverage. Independent SD-window controls in step 5 default to -60..0 relative
to first onset / 0..60 relative to final offset; they affect only SD comparisons.
Store sd_windows and export their absolute boundaries/coverage separately from
other PRE/POST results. Heatmap time range and per-signal linear color limits
redraw without analysis; both signals use automatic PSD limits starting at zero
in mV²/Hz (Vm) or µV²/Hz (LFP). Display settings
are saved in display_settings.json and HDF5 and applied to exported figures.

Validation of editable controls/native traces: 236 relevant regression tests
passed, plus a background Apply/recalculate GUI test (237 distinct tests).
Compilation and package import passed. Custom 2.5 s intervals, SD windows,
heatmap color/time ranges and native trace previews/exports were inspected in
`.validation_infusion_controls_views_01`, including all 23 PNG/SVG choices.
The existing WaveSurfer reader-version warning remains; source files were not
modified. Decimal interval tests verify no duplicated/omitted boundary samples.

Characterization step rheobase now requires firing at the next 25 pA level,
without falling back to an isolated firing level. All detected APs at rheobase
are measured with the existing characterization peak floor and 20 mV/ms smoothed
threshold convention. Amplitude is peak minus threshold; half-width is the
interpolated rising-to-falling width at threshold plus half amplitude. Respect
injection/neighbor/gap boundaries, retain per-AP reasons and separate valid
counts, and average equally per AP across repeats. Show the summary in the
characterization resistance review and save additive rheobase_AP_properties and
intrinsic CSV columns. Older datasets load without recalculating historical
intrinsics; missing new values are unavailable. Ramp analysis is unchanged.

Validation for this update: 210 relevant infusion regression tests passed, then
the expanded 17-test AP/bin suite passed (212 distinct tests total). Package
compilation/import and offscreen GUI checks passed. Synthetic HDF5/CSV and all
23 PNG/SVG figure choices were exported; controls, firing-rate and dual-trace
screenshots were inspected in `.validation_infusion_bins_views_01`. Existing
WaveSurfer-version warning remains. No source datasets were overwritten.

Updated 2026-09-22: group spectra/heatmaps retain physical density (Vm mV²/Hz,
LFP µV²/Hz); PRE/POST comparison power is absolute mV²/µV². Interval power is
interval minus recording PRE mean power in the same band, before unit averaging.
No z-score fields are computed in group v5. Missing PRE blocks interval deltas,
not valid absolute POST spectra; constant valid PRE remains usable.
Heatmap bin width defaults to 1 Hz independently of the 2 s Hann window / .5 s hop;
never use display bins finer than native spacing. Integrate/average density over
display bins without changing comparison power. Captions distinguish actual native
frequency spacing from heatmap bin width and identify a shorter final display bin.
Remove fraction/N auxiliary panels while exporting counts.
Individual shading uses actual DO2 ON intervals; group shading
is proportional to the fraction of contributing units infusing, preserving
variable pulse durations and keeping infusion-period data. Vm and ramp
figures show paired cells, means/SEM and unadjusted two-sided paired Wilcoxon
(N<2 unavailable, all-zero differences p=1). No between-condition or heatmap-pixel
tests. Figures preview in Qt with navigation; output is a NEW
Infusion_Group/run_NNN with selection/parameters JSON, numerical group_results.h5
(group schema v9), recordings/ramps/units/statistics/skipped/moving and movement CSVs and optional SVG/PNG. Figure folders use
Whole_cell/<region> or LFP/<region>. Completion is published last; cancellations
leave incomplete runs rather than overwriting old ones. Parameter/selection edits
invalidate displayed results, preventing stale exports.

Updated 2026-10-01: infusion group heatmaps omit both individual TTL shading and
group infusion-fraction shading/legends. PSD during infusion remains plotted;
measured intervals and group fractions remain in numerical results. Other
time-course previews keep their existing infusion markers.

The group tabs are now Datasets, AP removal, Movement detection QC, Individual movement QC,
Movement groups, Moving summaries / compare, Power, SD, Intrinsic properties, Optopatch, Ramps, Traces.
Updated 2026-10-01: group-analysis numerical controls moved out of Datasets.
Step 6 owns moving timing/band and shared minimum coverage; step 7 owns Hann
timing, LFP filtering/cutoffs, spectrum ranges and comparison band. PRE/POST
periods are editable from both steps 6 and 7 through synchronized widgets over
the same GroupParameters fields (PRE from first onset, POST from final end).
Step 8 retains independent SD periods; step 11 owns the strict ramp acceptance
toggle. Changing any analysis control invalidates results, and each Apply action
reanalyzes and returns to its tab. Saved settings and result schemas are unchanged.
Updated 2026-09-28: the two saved-test tabs immediately precede Ramps. They work
before group analysis and independently of signal inclusion, with separate
dataset-revision, raw-cell, recording and sweep selectors. Repeated sessions
share one cell entry per dataset; revisions are never merged. Read only the
selected cell's characterization/Optopatch branches and intrinsic summaries,
not its infusion/video arrays. Source stamps are checked before/after loading
and before cached redraws; changed selections and cancelled loads clear previews.
Vm is above saved current or measured optical TTL, on native sweep-relative time;
saved resistance baseline/injection windows remain visible. Show saved F-I
points, resistance/rest/sag/step-rheobase/AP summaries, counts, unavailable fields,
rejected-sweep decisions and optical classification/override/skip reasons.
No detection, classification, inclusion or metric is recalculated or edited.
LFP-only sources have no cell-test entries. The toolbar exports the visible figure;
group results and intermediate schemas are unchanged.
Validation: 131 focused infusion regressions passed in ephys_behavior_analysis;
the nine saved-test checks also passed after the final QC-title adjustment.
Synthetic offscreen GUI views and PNG/SVG exports were inspected under
`C:\CodexWorkspace\test\infusion_saved_test_views_20260928`. Real saved
experimental cell tests were not supplied for this extension.
Step 2 loads Vm immediately from selected catalog rows, before analysis. Per-recording
controls expose dV/dt threshold, onset/recovery padding, minimum separation, and
advanced onset/peak/recovery search limits. Correct the former peak-based onset
search: find the threshold crossing before the detected upstroke, then voltage
recovery after the peak. Deduplicate peaks, merge cuts, and interpolate only within
finite runs with valid anchors; missing anchors stay NaN and search fallbacks are
flagged. Defaults CIN 10 mV/ms + 1.5/2.5 ms padding; other types 15 + .5/1 ms;
separation 2 ms; searches 5/5/20 ms. Legacy AP functions stay unchanged.
Preview has raw/cleaned panels, spike markers, cut shading, native samples and
matched axes. Apply and preview persists per-recording settings; edits invalidate
downstream results. All Vm metrics and firing-rate detections share the applied
helper. Source intermediates stay read-only. Group v5 exports AP parameters,
peaks/onsets/recoveries, half-open native cut indices and processing flags.
Ramp rheobase (step 11) retains native saved ramp Vm/current with reviewed thresholds and QC.
General settings now use setup_v3; migration preserves valid parameters/time/bins
and resets obsolete LFP z-score colors. AP overrides are separate ap_recordings_v1
entries keyed by hashed source path/revision and cell/session identity. Changed
revisions do not inherit overrides. Tests use isolated settings stores.

AP review and physical-power revision validated 2026-09-22: 262 tests passed
against the exact staged code, with two unavailable local-example checks skipped.
Compilation and the GUI launcher check passed. AP removal, delta-power plots,
physical LFP heatmaps and frequency captions were inspected; 27 PNG/SVG figure
pairs were exported. Tests cover per-recording AP persistence and invalidation,
upstroke/threshold recovery, duplicate detections, finite-run boundaries, shared
firing-rate detections, known sinusoid power, and display-bin/native-spacing labels.

Vm/LFP units correction validated 2026-09-22: 251 tests passed against the staged
code; two local-example checks skipped. Compilation and GUI launcher checks passed.
Vm interval power and Vm/LFP heatmaps were visually inspected; 27 PNG/SVG figure
pairs exported. Tests verify physical Vm power with constant/missing PRE, LFP-only
z-score fields, v4 export units, and migration of existing settings.

Power/viewer update validated 2026-09-21: 313 distinct tests passed against an
isolated copy of the staged infusion workflow and required shared components;
four environment/example-dependent checks skipped. Compilation and GUI launcher
checks passed. The seven-tab GUI, ramp threshold markers and native trace viewers
were visually checked; 27 PNG/SVG figure pairs exported in
`.validation_infusion_zscore_views/Infusion_Group/run_002`. No lab data were modified.

Synthetic figure previews were inspected in `.validation_infusion_group_views_02`.
Validation: 306 tests passed (six existing warnings); compilation, launcher check
and CLI flag check passed. The 34 added tests cover optional-ramp combinations,
real GUI acceptance without ramps, saved masks, rates/units/known signals,
revision selection, statistical units, exports and background GUI operations.
The smoke script supplies DejaVu Sans only when offscreen Qt has no system fonts.
This does not change the application's normal font. No real saved group dataset
was available in the example directory; group numerical validation is synthetic.
The supplied smoke script can inspect explicitly selected real intermediates
read-only. Existing real WaveSurfer reader tests remain part of the full suite.

Group extensions verified 2026-09-17: **340 tests passed**, six existing warnings,
plus compilation and launcher checks in ephys_behavior_analysis. The 34 new
tests cover editable timing/Welch equivalence, filter transfer/phase/gaps/guards,
population SD, metric-specific counts, both ramp policies and independent ramp
selection, LFP-only exclusions, source revision guards, exports and Qt background
previews. Synthetic six-tab previews and all 13 exported PNG/SVG figures are in
`.validation_infusion_group_extensions_views_01`; filter/heatmap/ramp displays were
visually inspected. No real group dataset was analyzed. Protected legacy runners,
video cache matching and DLC worker/training hashes match the pre-change state.

## Standalone infusion-video workflow (updated 2026-09-14)

`run_gui.bat` launches the analysis environment; the first screen chooses Videos
only, Videos with WaveSurfer (new infusion GUI), Infusion group analysis, or Previous intermediate / analysis
workflows. `video_session.py` loads standalone
cam0 sessions, validates every decoded frame against timestamp rows and tracking,
and computes pupil diameter, Whisker_1/face_2 displacement, and piezo baseline
z-scores. Baseline is all finite samples before the first DO2 rising edge, using
population SD. Empty/constant baselines produce unavailable/NaN normalized values.
Pupil closures remain NaN, and displacement across camera-clock gaps is excluded.

The video clock is the actual `host_elapsed_s` column, including its nonzero
origin and irregular intervals. Piezo `harp_elapsed_s` was confirmed by the user
to share session zero with video/DO2. Camera nanosecond timestamps diagnose gaps;
host jitter and differences in camera-pulse counts cannot alone establish drops.
Potential missing-frame detection uses only `camera_timestamp_ns`, the camera's
accurate hardware timestamp. PC `host_elapsed_s` jitter is diagnostic only; it
does not change detected gap rows or missing-frame estimates. Host timestamps
still place the detected frame pairs on the existing session display axis.
Some acquisition CSVs omit `frame_index` and `pulse_index`. For a missing
`frame_index`, the loader assigns saved-frame row ordinals in memory and still
requires the decoded AVI count to match timestamp rows; those ordinals do not
establish acquisition continuity. Without `pulse_index`, the camera-pulse
index-discontinuity audit is unavailable rather than zero. Recorded clock
columns remain required and are never synthesized.
Do not apply the WaveSurfer frame/FPS conversion rules to this standalone branch.

Harp replay handling (2026-10-08): read-only inspection of
`MTH158_Saline_2026-10-07T16-23-17` found 316 identical piezo rows replayed at
101.069394–101.384370 s and 63 identical cam0 pulse rows over the same interval.
`video_session._read_harp_csv` now skips only later exact full-row matches, and
then requires the retained clock to be strictly increasing. It never sorts,
shifts clocks or changes source files; conflicting values, unique out-of-order
samples and unresolved resets remain errors with file/CSV-line diagnostics.
Video timestamp rows retain their strict original count/order rules. Harp QC
stores original/retained counts and duplicate-to-retained CSV line ranges;
repaired piezo data also carry `source_csv_line`. Warnings and audit metadata
survive standalone output and infusion alignment/HDF5. All unique native sample
values remain unchanged and replayed rows cannot double-weight baseline statistics.
Validation: 184 video/infusion alignment, trimming, linked-session, queue and
optional-DLC tests passed, plus package import/compile and offscreen infusion QC.
Read-only checks of all six MTH158 October 7 recordings confirmed only the
reported replay rows were skipped; all 12 piezo/cam0-pulse source hashes were
unchanged. The full experimental pipeline was not rerun. Restart the GUI to
load this fix; save accepted work first, since unfinished queue drafts are
memory-only and saved HDF5 reopening is for inspection, not queue resumption.

`video_gui.py` has three top panels (pupil/whisker/face), two bottom panels
(piezo/video), explicit synchronized time ranges, timestamp-driven playback,
tracking points, infusion overlays, and raw/z-score viewing. Its wider lower
panels require explicit x-range synchronization: pyqtgraph setXLink aligns screen
pixels and would show different time windows across these unequal-width panels.
The existing WaveSurfer QC APIs and layouts are unchanged.
The visible overlay legend distinguishes yellow dashed camera-gap boundaries
(possible missing acquisitions) from the solid yellow current-frame time marker;
red shading is infusion TTL ON and grey pupil shading is eye closure.

Tracking runs in `run_video_tracking.py` under the separate DEEPLABCUT interpreter.
It reuses the sibling project's model configuration, DLC analyze/filter calls,
and `clean_dlc_tracking`, with user-drawn safe zones. It never calls the destructive
shared-temp runner. Each session output has independent tracking/analysis run
directories with completion markers published last; raw/filtered predictions,
cleanup settings, scorer/config, and ROIs are retained. Reopening reuses completed
matching tracking; explicit retracking creates a separate run. See README for
output files and validation commands. No group statistics are introduced here.

Server video and sidecars are now copied with SHA-256 verification into
`C:\DLC\VideoCache`, under treatment/dose/date-mouse folders. `video_storage.py`
is shared stdlib code usable by both environments. A session keeps original
source identity separate from its local processing video and records both in
parameters. Never compare the local path/mtime with the original server identity
when deciding whether tracking belongs to this recording.

Verified copies and digest reads use extended Windows drive/UNC paths internally.
Long DLC filenames plus `.partial` can exceed MAX_PATH even when the final name
fits; this must work with `LongPathsEnabled=0`. Preserve ordinary paths in source
identities and publication metadata. A failed publication can be retried from
completed local tracking into the next numbered run without rerunning DLC.

Direct tracking output also uses extended paths (2026-10-05). The MTH157 error
after 48,009 frames was reproduced with a 262-character metadata file path:
ordinary Windows writes failed, while extended-path writes succeeded. The worker
passes extended output paths into DLC inference/filtering and uses them for
cleanup, HDF5 validation, model snapshots and the final completion marker.
Source identity and config provenance keep their ordinary paths. A failure at
this first metadata write precedes saved predictions, so retry must rerun that
recording in a new reserved run. The existing GUI loads the updated worker on
**Retry failed item**; keep it open to retain the queue and completed reviews.
Validation: 61 targeted tests passed, including synthetic inference outputs at
240/262/310 characters, filtering/cleanup, retained failed runs, and actual
DEEPLABCUT-environment metadata/HDF5 I/O without loading a model. The real network
recording was not rerun.

Publication/refinement follow-up (2026-10-05): MTH157 Cocaine3 exposed ordinary
`Path.is_file()` silently returning False for long source filenames. Publication
retained raw/cleaned HDF5 but omitted metadata/full pickles and filtered HDF5;
the original completed `tracking_work` run still contained every file. Publication
now enumerates/checks extended source paths and rejects missing manifest-referenced
HDF5 files before publishing. Regression coverage includes long source paths,
in addition to the earlier long destination-path tests.

The refinement worker stages raw predictions plus matching pickle sidecars before
project registration/extraction. If an older publication omitted them, it uses
only its recorded `local_run`, checking the completed manifest's recording/model
identity and matching model-config/cleaned/raw hashes. It records that source in
the preparation manifest and never alters either tracking run or fabricates
metadata. Existing validated labels can be reopened without requiring metadata
for a new extraction. Genuine missing/mismatched sources fail before model/project
changes. The fresh worker loads this recovery fix in the current GUI: **Retry
failed item**, then **Refine tracking** in QC. Save the completed batch before
restarting the GUI to load the publication change in its analysis process.

Validation: 74 targeted tests passed, including the actual DLC readers and jump
detector on synthetic recovered output with model lookup/image writes intercepted.
A separate read-only check of the real Cocaine3 recording recovered and loaded all
48,000 frames and DLC metadata into temporary workspace files; original/published
file hashes were unchanged. No real inference, extraction, labels or training ran.
Generated validation files were removed afterward.

Durable outputs use `<Treatment>/<dose>mg_kg/YYYY-MM-DD_MouseID`, adding `_2`,
`_3`, etc. for different source sessions with the same date/mouse. Reopening an
identical source reuses its assigned folder. Undosed Saline is 0 mg/kg by explicit
user choice. `tracking/run_001`, `analysis/run_001`, and numbered action/log
folders replace UUID output names. Legacy manifests remain readable.

Only face_2 is displayed on the QC video, alongside pupil and Whisker_1; all eight
model points remain saved. `baseline_z` uses the mean AND population SD of valid
samples before the FIRST DO2 rising edge. The brief proposed whole-recording SD
change was withdrawn by the user and must not be implemented.

The QC refinement action prepares/reuses raw outliers with read-only image-path
checks and launches `whisker_dlc.refine_launch` as a directly owned
DLC process. A durable project video is registered in `video_sets` before training.
After napari saves/closes, the GUI asks whether to merge/train/evaluate using the
existing training settings with guarded versioning (see below). Successful training triggers new tracking
and QC. A failed/cancelled training leaves a session-level `inference_model.json`
pointing to the prior completed tracking's immutable model config, even if the
live project iteration advanced. Raw results and prior models are preserved.

Refinement subset fix (2026-09-16): MTH147 Cocaine10 saved 18 CollectedData rows
for 20 extracted images; img63352.png and img63383.png were intentionally omitted.
The old count-equality gate incorrectly blocked both retraining and reopening.
`run_video_refinement.validate_refinement_labels` now accepts saved subsets,
checks table readability/coordinate columns and unique existing frame paths in
the selected folder, and still requires CollectedData before training. It never
adds predictions as labels, edits points, deletes images, or requires every
bodypart to be visible. Both prepare and retrain use the same rule. Successful
training manifests retain label counts and omitted image names. The training
workflow still merges existing project labels; only the saved rows from this
recording contribute. Sibling tracking code/model files are not edited.
Validation: 248 tests passed (six existing warnings), compilation passed, and
the actual 18-row file passed read-only validation in DEEPLABCUT. File digests
confirmed labels, extracted images and config were unchanged; no training ran.

Follow-up native-library regression: the subset validator opened pandas HDFStore
before importing `whisker_dlc.training` (which imports h5py). On this DEEPLABCUT
environment, h5py 3.16/HDF5 2.0.0 cannot load after PyTables 3.8/HDF5 1.14.2.
Initialize h5py inside the validator BEFORE importing pandas/opening HDFStore.
Reproduced both orders in fresh processes; h5py-first allows label validation,
the full training-helper import and both HDF5 readers to work. Do not reinstall
packages or alter model/label files for this import-order issue. Native startup
tests must use a fresh DEEPLABCUT subprocess, not only the analysis test process
where h5py may already be loaded. Never call retrain as part of these checks.
Verification: 250 tests passed (six existing warnings), compile passed, and the
actual 18-row labels plus full training-helper import passed in DEEPLABCUT with
the GUI-style inherited analysis PATH. No real training or project changes.

Iteration safety fix (2026-09-16): the user's retrain_003 exposed a separate bug:
DLC merge_datasets warned about unfinished MTH146 Cocaine10 labels and returned
without advancing 27. The sibling wrapper then recreated/trained iteration-27.
The user stopped it. Dataset/model configs/logs had been rewritten; inspected
checkpoints still had September 14 modification dates. This fix does not restore
or claim byte-for-byte preservation of files touched by that earlier run.

`video_training.py` now replaces that unsafe wrapper in this worker only; sibling
code is unchanged. In this installed DLC, merge_datasets merely advances the
iteration after a global-folder check; create_training_dataset does the actual
label merge. We explicitly reserve an unused iteration above all live/dataset/
model/evaluation numbers, select registered videos with saved CollectedData for
the project scorer, then call the same create/train/evaluate functions/settings.
Unfinished folders remain on disk and remain registered in the live config.
No predictions substitute for human labels. The selected recording must qualify.

A temporary project-root config contains the new iteration and eligible videos.
Before training, compare the merged HDF5 with all selected source rows/coordinates
and check source digests plus resolved project/iteration. Failure/cancellation
leaves live config/old iterations untouched; a partial new iteration is occupied
and skipped on retry. Only successful training/evaluation with new checkpoints
activates the new iteration, atomically updating live config while retaining ALL
video_sets entries. Live config therefore stays 27 while iteration-28 is training.
Each run saves training_plan.json, effective_training_config.yaml and before/
after project configs. Explicit GUI confirmation and h5py-first order remain.
Real read-only preflight selects 28/shuffle7, 594 saved rows in 22 folders including
MTH147's 18, and skips only unfinished MTH146 Cocaine10. No training was started.
Validation: 272 tests passed (six existing warnings), including silent/no-op
creation, wrong-iteration guards, merged-row/coordinate mismatches, cancellation,
failed evaluation, missing checkpoints, concurrent edits and occupied retries.
A fresh DEEPLABCUT subprocess exercises the actual YAML writer/reader and label
merger on a synthetic project with model operations stubbed. The actual 594-row
label merge was also verified in `.validation_training_real_labels_01` only;
source-label/config digests stayed unchanged. No real training or DLC project
writes occurred during validation.

DLC 3.0.0rc9's `auxiliaryfunctions.read_config` unconditionally rewrites
`project_path` to the config file's parent. Passing the saved config directly
from refinement/cache or tracking/output therefore searches the wrong project
and can create an empty shuffle registry there. `video_dlc.dlc_config_path` gives
refinement and fallback tracking a temporary config directly in the real project
root, with the selected snapshot's settings; it does not replace live config.yaml
or edit saved provenance. The temporary file is removed on normal/exception exit.
Validated against MTH146 Cocaine10 tracking: shuffle 7/snapshot 130 resolved, all
72,008 predictions loaded, and 3,110 jump candidates reached the real DLC extraction
handoff. Validation intercepted image/label writes; no actual retraining occurred.

Explicit local-cache cleanup closes QC, checks active OS locks and durable output,
and removes only the selected managed session's payload folders. Completed but
unsaved local tracking blocks cleanup; partial cancelled runs may be discarded.
Training-project videos live outside the cache and must never be removed by it.

Validation on 2026-09-14: 103 tests passed. The restored project at
`C:\DLC\Pupil_Whisker_movement-MTH-2026-01-07\config.yaml` tracked a 200-frame
example clip from `C:\DLC\VideoCache` using DEEPLABCUT, iteration 27/shuffle 7,
snapshot-best-130. Video, timestamp, and prediction counts matched; verified
publication and five-panel QC rendering passed. Artifacts are in
`.validation_video_local_02`. This was not full-recording inference or actual
human label correction/retraining; real model weights and labels were unchanged.

## Module map
- `config.py` — sampling rates (`WS_FS=20000`, `CAM0_FS=200`, `CAM1_FS=60`),
  amplifier gains, sound-index maps, movement-detection thresholds, tone-exclusion
  window. Single source of truth.
- `io_utils.py` — `decode_data`, `normalize_bonsai_dataframe`, `load_h5_to_dict`,
  `h5_dict_pd`, `merge_h5_files`, dialog/path helpers.
- `ephys_processing.py` — AP removal (two variants), AP analyzers, WaveSurfer
  sweep handling, `datasortedbytime` (both flat and v2 signatures).
- `behavior_alignment.py` — `align_gostate_behavior` (handles BOTH old and new
  Bonsai formats), trial/whitenoise epochs, lick alignment, `normalize_epoch_data`.
- `dlc_kinematics.py` — bodypart kinematics, pupil-diameter + eye-closed
  detection, z-score movement onsets, tone-exclusion filter. See below.
- `pupil_face_analysis.py` — higher-level: per-sweep pupil/face/whisker analyzer
  that wires the DLC kinematics + tone events into events + tone-aligned epochs.
- `pupil_face_qc.py` — PyQt 3-panel QC preview (pupil-Z, face_2-Z, Whisker_1-Z
  with behavior-event overlays) and the `DLCQCRunner` ask-once gate around
  `analyze_dlc_sweep`.
- `lfp_spectral.py` — bandpass, Welch PSD, FFT, band power.
- `plotting.py` — `classify_expertise`, `get_mean_sem_n`, `safe_sem`, `dataplotting`.
- `interactive_preview.py` — PyQtGraph QC viewers (optional GUI).
- `bonsai_convert.py`, `bonsai_compat.py` — old/new Bonsai format bridge.
- `pywavesurfer/` — vendored WaveSurfer `.h5` reader (BSD-3, Janelia).
- `analysis_helpers.py`, `analysis_plotting.py` — domain-specific helpers used
  by `run_analysis.py`.

## DLC tracking layout (matches the whisker_dlc project)
Bodyparts in the DLC project (8): `Pupil_up`, `Pupil_down`, `Pupil_left`,
`Pupil_right`, `face_1`, `face_2`, `face_3`, `Whisker_1`.

The tracking `.h5` files this package consumes are produced by the
**whisker_dlc** pipeline (the trained model + good-tracking save). Column layout
is the standard DLC MultiIndex `(scorer, bodypart, coord∈{x,y,likelihood})`,
which all helpers below expect via `df_dlc.columns[0][0]` for the scorer.

## Pupil + face + whisker analysis (`pupil_face_analysis.py`)
For each cam0 sweep with a tone-event list (`sound_ws_indices`, in WaveSurfer
samples — exactly what `run_analysis.py` already builds from the Bonsai decode),
compute:

- **Pupil diameter** (open-eye only). Closed-eye frames are detected by
  pupil-point likelihood consensus (configurable; defaults match
  whisker_dlc/blinkcheck: `p_thresh=0.25`, `min_open=3`, `min_close_frames=2`)
  and **set to NaN in the diameter column**. Two event sets:
  - **Tone-aligned epochs** — slice diameter around each tone event
    (`±baseline/record`); closed frames inside an epoch are NaN so they don't
    contaminate averages.
  - **Spontaneous change events** — z-score crossings on `|Δdiameter|`
    (computed only over open-eye frames), then run the same tone-window
    exclusion as the existing movement detector.
- **face_2 movement** — z-score-of-distance threshold crossings (same pipeline
  as the existing Whisker_1 code, just bodypart='face_2'), excluding tone.
- **Whisker_1 movement** — unchanged pipeline; uses the same generic
  `compute_bodypart_kinematics` + `detect_movement_onsets` +
  `filter_spontaneous_movements`.

### Usage
```python
import pandas as pd
from sippylab_analysis import analyze_dlc_sweep, DLCQCRunner

df_dlc = pd.read_hdf(r"<...>_GoodTracking\<stem>.h5")
# `sound_ws_indices` is the Bonsai-derived tone-event list already built by
# run_analysis.py (Wavesurfer samples). `behavior_df` is the per-sweep state-
# transitions DataFrame (has columns 'Wavesurfer' + 'state_id'), used by the
# QC preview to overlay Go/NoGo/CatchGo/Hit/FalseAlarm onto the plots.

# --- Option A: one shot, no preview -----------------------------
res = analyze_dlc_sweep(df_dlc, sound_ws_indices)

# --- Option B: preview-gated loop (recommended for a real session)
runner = DLCQCRunner()                # asks once per cell until you say NO
for cell_id, df_dlc, sound_ws, beh in cells:
    res = runner.analyze(df_dlc, sound_ws,
                         behavior_df=beh, cell_id=cell_id)
    # ...use res as below
# DLCQCRunner asks "Preview cell N?" on each call. Saying NO at any point
# silences future asks for the rest of the session (call runner.reset() to
# re-enable). Analysis runs on every call regardless.

# Pupil
res['pupil_df']                  # per-frame diameter, eye_closed, Z-score_DiameterChange
res['tone_aligned_pupil']        # trials x frame_offsets (NaN where closed)
res['pupil_spont_ws_indices']    # spontaneous open-eye dilations/constrictions (ws-idx)

# Face_2 / Whisker_1 movement (already tone-excluded)
res['face_spont_ws_indices']
res['whisker_spont_ws_indices']
```

Or call the building blocks directly:
- `compute_pupil_diameter(df_dlc, ...)` — diameter + eye_closed mask.
- `compute_bodypart_kinematics(df_dlc, bodypart, ...)` — generic distance + Z-score.
- `pupil_tone_aligned_epochs(pupil_df, sound_ws_indices, ...)`.
- `spontaneous_pupil_events(pupil_df, sound_ws_indices, ...)`.
- `spontaneous_movement_events(df_dlc, bodypart, sound_ws_indices, ...)`.
- `qc_preview_dlc_sweep(df_dlc, behavior_df=..., ...)` — the PyQt preview
  alone (no question, no analyze). Useful for ad-hoc inspection.

### QC preview panels + overlays
`qc_preview_dlc_sweep` opens a 3-panel pyqtgraph window (linked x-axis, time in
seconds), all signals in z-score:
1. **Pupil |ΔDiameter|** — open-eye change-Z (closed-eye spans shaded grey).
2. **face_2 distance** — Z-score of frame-to-frame distance.
3. **Whisker_1 distance** — Z-score of frame-to-frame distance.

A horizontal dashed line marks `MOVEMENT_THRESHOLD_Z` (the detector threshold).
`face_2` is green and `Whisker_1` is blue everywhere in DLC QC: movement
traces, accepted/rejected onset markers, video tracking dots, and legends share
one color mapping. Accepted events remain filled and tone-excluded events remain
hollow/dim in the same body-part color.
Behavior events from `behavior_df` are drawn on every panel:
- Go (red) / NoGo (green) / CatchGo (purple) / Tone (grey) → filled vertical bars
- Hit (gold) / FalseAlarm (magenta dashed) → vertical infinite lines

`behavior_df` must have columns `Wavesurfer` (sample index) and `state_id`
(string outcome / state) — the same DataFrame format the existing
`Behavior_ephys_preview` already uses.

## Lessons learned (do not relearn these the hard way)

### GUI plotting uses Agg plus embedded Qt previews
`run_gui.py` intentionally forces Matplotlib's non-interactive `Agg` backend so
figures are not duplicated in native Matplotlib windows. During each cell run,
`MatplotlibPreviewPatch` intercepts analysis-level `plt.show(...)` calls and
renders requested previews inside interactive `QtFigureDialog` windows; normal
SVG/PNG saving still runs through `save_figure_multi(...)` before the preview.
Preview dialogs must be parented to the active GUI window and explicitly
raised/activated on Windows. They are persistent **non-modal** windows: never
call `QDialog.exec_()` for analysis previews, because it was observed to return
`result=1` immediately without displaying. Instead show one non-modal dialog and
wait in a dedicated `QEventLoop`; closing it or clicking Next quits the loop, so
the next figure appears sequentially. Retain the active dialog in
`_QT_FIGURE_WINDOWS`. Its action buttons must not be Qt defaults.
Do not call `plt.show()` after `run_cell()` returns: the preview patch is no
longer active at that point, so `Agg` can only issue a non-interactive-canvas
warning. Every new analysis must be runnable from the GUI, honor its Save and
Preview settings, and run/report its associated statistics from the GUI step.

Every analysis figure must save through `save_figure_multi(...)`. The saver
wraps axes titles/suptitles to the available panel width and exports both SVG and
PNG with `bbox_inches='tight'` plus padding, preventing long titles or other
outside-axis artists from being clipped. Any unavoidable legacy direct save must
use the same tight bounding-box and padding convention.

### Movement-onset QC: pass CAMERA FRAMES, never WaveSurfer samples (2026-07-09)
`qc_preview_dlc_sweep(..., onset_frames=...)` marks the detected movement onsets on
the pupil/face/whisker panels so you can check they are labeled correctly (Step 8 =
Section 3.1, Steps 15/16 = passive movement). Same 2×2 layout: panels + video with
DLC tracking overlay.

- The movement panels are **camera-native**. `onset_frames` values must be camera
  frames. Onset detectors return `*_onset_frames` (camera, pre-exclusion) **and**
  `*_spont_ws_indices` (WaveSurfer, post-exclusion) — mixing them silently shifts
  every marker by the per-sweep clock offset (seconds).
- Use `ws_indices_to_cam_frames(ws, offset=...)` to map the KEPT onsets back, with
  the **same `offset`** the analysis used (`DLCQCRunner.analyze(..., offset=)`).
  Both Section 3.1 and the passive helper estimate their sweep's offset from
  paired `Wavesurfer`/`cam0_index` metadata and pass it through every stage.
- `onset_frames_from_result(res, offset=…)` builds the dict; pupil is split into
  Dilation/Constriction via `directional_pupil_onsets` (the magnitude detector in
  `analyze_dlc_sweep` does not preserve direction).
- **`DLCQCRunner.analyze` runs the analysis BEFORE the preview** — previewing first
  would have no onsets to mark. Don't "restore" the old order.
- Pass the per-sweep offset as `offset=` to `DLCQCRunner.analyze`; the runner
  threads that one value through tone exclusion, returned WaveSurfer indices,
  and QC marker mapping. Before the 2026-07-10 fix, `onset_offset=` affected only
  the marker mapping while `analyze_dlc_sweep` silently excluded with offset 0.
- Passive Whitenoise/Chords movement uses the same rule as GoNoGo: estimate the
  offset from that sweep's paired `Wavesurfer`/`cam0_index` metadata and thread it
  through analysis, QC, tone exclusion, returned WS indices, and Vm slicing.
  Missing paired alignment is a skip/error condition, never an `offset=0` fallback.
- Kept onsets render filled; rejected ones hollow (they sit inside a shaded window).

### Representative figures: raw trials + mean, NO SEM band (2026-07-09)
`plot_passive_level_panels` branches on `unit`:
- `unit='cell'` (GROUP)  → mean + across-cell SEM band; per-cell traces NOT drawn.
- `unit='animal'` (LFP GROUP) → mean + across-animal SEM band; each input trace
  is already the animal mean after pooling all eligible recordings/trials.
- `unit='mouse'` (MOVEMENT GROUP) → mean + across-mouse SEM band; each input
  trace is the mouse mean after pooling tone-aligned trials from its cells.
- `unit='trial'` (REPRESENTATIVE) → that cell's raw trials + their mean, **no SEM**.
  One cell's trial-to-trial spread is not a population estimate, so a SEM band there
  is misleading.

For any group unit, N=1 draws the mean only: no individual-sample overlay and no
artificial SEM band, because SEM is undefined for one sample.

The representative **intrinsic current-step** figure follows a different raw
acquisition convention: concatenate characterization records in acquisition
order and plot one continuous black Vm line with the matching continuous current
injection beneath it. Do not overlay/reset individual 2 s sweeps to time zero.
Section 4.5 prompts for a current range (`MIN:MAX`, one exact value, or `ALL`)
and concatenates only qualifying sweeps. GUI Step 13 / Section 4.6 concatenates
all Optopatch records in acquisition order, reports the available continuous
duration, and prompts for a time range in seconds (`START:END` or `ALL`). The
cropped Vm/light plot keeps the requested absolute time on its x-axis. These
must remain literal `input()` prompts so terminal runs ask interactively and
`run_gui.py` can expose the same values through `_INPUT_FORMS`.

GoNoGo Steps 12-14 expose display-only axis limits. Step 12 owns one y-limit per
intrinsic metric plus F-I x/y limits; categorical x positions stay automatic.
Step 13 owns representative F-I x/y and independent continuous current-step
time, Vm, and injected-current limits. Step 14 owns absolute-time, Vm, and light
limits for the selected Optopatch clip. `None`/`AUTO` preserves established
autoscaling (including the raw representative F-I -200..200 pA fallback). Axis
limits never crop the data used for metrics or statistics.

One characterization WaveSurfer file is stored as one flat master row containing
many 2 s protocol sweeps. Before intrinsic metrics or representative plotting,
remove only exact duplicate rows (same mouse/cell/sample rate and byte-identical
Vm/current traces), keeping the last copy so its summary metrics survive. Split
each remaining row into complete 2 s sweeps once and ignore an aborted trailing
fragment. Representative output stems use compact identifiers (`C`, `FI`,
`Char`, and `Opto`) and omit the redundant word `representative`; the enclosing
`Representative` directory already supplies that context. The representative
F-I curve is recalculated from those complete raw sweeps so recorded negative,
zero, and positive current steps are retained; its displayed current axis is
fixed at -200..200 pA, without inventing a point for an unrecorded step.

### Randomized QC preview sampling (2026-07-13)
GoNoGo Step 6 spontaneous-lick QC, GoNoGo Section 3.1 DLC QC, and the passive
Whitenoise/Chords movement steps prompt for how many QC samples to preview. A
blank answer defaults to **5**; a nonnegative integer requests that many; `ALL`
previews every eligible cell. Build candidates from unique cells with the data
needed by that QC (Vm + lick traces for Step 6; matching DLC tracking for
movement), shuffle the complete candidate list, and preview only the selected
subset. The scientific analysis must still run for every eligible cell. Keep a
literal `input()` in each QC cell for script mode and the shared
`"qc samples to preview"` entry in GUI `_INPUT_FORMS`, so GUI users can type the
same value. Print the randomized selection to the terminal/log for auditable QC
bookkeeping within that run.

### Go/No-Go selected comparisons and standalone steps (2026-07-17)
The Go/No-Go representative-outcomes cell is displayed immediately after the
manual comparison as Step 5. The former Steps 5-8 are displayed as Steps 6-9:
first lick, spontaneous lick + QC, movement QC/dataset construction, and
movement visualization/statistics.

After the shared Steps 1-3 have built the pooled datasets, every later Go/No-Go
cell must be runnable without executing the manual-comparison Step 4. Shared
whitelists/context therefore belong to Step 3, not to a Step 4 side effect.
Movement visualization is the only analysis that needs derived DLC datasets;
the GUI automatically runs the same movement QC/builder when those datasets are
missing or its visible QC/parameter/exclusion configuration changed.

First-lick, spontaneous-lick, and movement visualization now produce exactly
one form-selected Group A/Group B comparison. They preserve their established
trace/histogram layouts and add two-panel cell/mouse heatmaps. Mann-Whitney uses
independent eligible units; Wilcoxon retains exact shared identities
(`Mouse_ID:Cell_counter` for Whole-cell, `Mouse_ID` for LFP/mouse-level
movement) and keeps paired heatmap rows aligned. Ordered row mappings, heatmap
values, and per-bin p-values are saved beside the figures. These steps do not
emit the manual comparison's scalar ΔVm/slope/AUC figures.

Spontaneous-lick QC and movement QC retain the literal `0`/number/`ALL` prompt,
randomized preview subset, and all-eligible-data analysis rule. A direct
movement-visualization run invokes that same QC implementation rather than a
second silent builder.

### Catch trials NEVER anchor a tone-exclusion window (2026-07-09)
On a catch trial **no sound is played**. So a lick or movement occurring near a
catch trial is *spontaneous* — there is nothing for it to have been evoked by.
Including catch rows in the tone list silently deleted good spontaneous data.

- Build every tone-exclusion list from **`config.SOUND_PLAYED_STATES`**
  (`'Go', 'NoGo', 'Tone'`). Never hand-write `isin(['Go','NoGo','CatchGo',...])`.
- This feeds `spontaneous_lick_onsets(..., sound_ws_indices)` (Section 2.2) and,
  via `analyze_dlc_sweep`, `spontaneous_movement_events` /
  `directional_pupil_onsets` / `filter_spontaneous_movements` (Section 3.1).
- Catch trials are still **trials**: they remain in trial grouping/boundaries
  (`behavior_alignment.py` `gonogo_df`, `STIMULUS_STATES`) and in the QC overlays
  (which read `behavior_df`/`state_id`, not the tone list — catch bars still show).
  Only the *exclusion anchor* drops them.
- Passive (Whitenoise/Chords) sweeps have no catch trials, so they are unaffected.

### Selected passive group comparisons (updated 2026-07-21)
Whitenoise/Chords group and movement steps each expose one selected Group A and
an optional Group B. A group specifies `Cell_type` (D1/D2/CIN/`All`), behavior
(`Naive`/`Expert`), and Go tone (`All`/5.6/11 kHz). Solo mode plots A only;
comparison mode overlays A/B and supports Mann-Whitney, exact-identity Wilcoxon,
or no test. GoNoGo retains its own selected-comparison controls.

The metadata-selected **LFP** path is the explicit exception: LFP has no neuronal
cell type, so figures split by behavior group only and use one animal as the
statistical unit. Do not label an LFP row D1/D2/CIN or report recording/trial N as
animal N.

- The behavior group comes from the per-cell `Group` metadata column via
  `classify_expertise(Group)` (`sippylab_analysis/plotting.py`) — a substring
  match on "expert" / "naive", else `'Other'`.
- `Group` is stamped on **every** sweep row by `run_intermediate_structure.py`
  regardless of `Sweep_type`, so it is available on passive sweeps even though
  `dataset_cells` / `Behavior_Category` (built in Section 1) are empty in passive
  mode — that branch skips the GoNoGo pooling loop entirely.
- Cells classifying as `'Other'` are **dropped**, not lumped into a third bucket.
  This matches GoNoGo Section 2, which only ever loops `['Naive', 'Expert']`.
- A concrete cell type keeps cells as the statistical unit for passive response
  and movement Family B figures. `All` pools every selected cell within a mouse
  before minimum-trial eligibility, producing one mouse mean. Movement Family A
  always uses mice; its cell-type selector controls which recordings contribute.
  A specific-type-vs-`All` comparison is visual only because its statistical
  units differ.
- Only make the output directory **after** the `n_cells == 0` guard — with the
  split there are 2× the combinations and most are empty for any given dataset.

Go-tone filtering is available for either behavior group in both passive tasks
and both movement families. `All` does not require a recovered assignment;
choosing 5.6 or 11 kHz excludes and logs mice without a usable GoNoGo tone row.

Passive Chords Sound IDs are eight real frequency bands (there is no ID-9
`No Chord` bucket): 2=4.0-5.7, 3=5.1-7.3, 4=6.5-9.4, 5=8.3-12,
6=10.6-15.3, 7=13.6-19.6, 8=17.4-25, and 9=22.2-31.9 kHz. Keep
`config.CHORD_MAP` as the canonical label source for response, movement, and
representative panels.

Selected passive Chords panels use the Go/NoGo `bwr` heatmap style and original
font sizes. A solo Group A trace is black; in A-vs-B mode, A is blue and B is
red. Panels use compact frequency-plus-`n` headings and sample-counted filenames
(for example,
`Chords_D1_Naive_dVm_by_band_group_n10`). Keep their output directory shallow
because the dated lab-share path is already close to the Windows path limit.
Passive movement outputs follow the same rule: no group-name directory, compact
sample-counted stems, abbreviated `TA`/`On` folders and signal names, and
path-safe `_pvals.csv`/`_samples.csv` companions. **Keep output filenames
abbreviated** throughout future work; the dated UNC lab-share prefix is already
long, so never reintroduce verbose phrases when a clear short token exists.
GoNoGo Step 9 tone-aligned movement stems must include the selected
`movement_tone_signal` value using the abbreviated token `MovTone_<signal>`.

Analysis output hierarchy is recording type before brain region:
`<date>/<Analysis>/Whole_cell/<region>` and
`<date>/<Analysis>/LFP/<region>`. Never place the brain region directly beneath
the analysis folder. This shared hierarchy applies to GoNoGo, Whitenoise, and
Chords.

- Go/NoGo tone assignment is **counterbalanced per mouse**, so the tone is a
  property of the MOUSE, not of a sweep — and there is **no metafile column** for
  it. `_mouse_go_tone(mouse)` recovers it from the Bonsai `'Go'` state row of that
  mouse's **GoNoGo** sweeps (Sound ID 29/30 → `config.TONE_MAP`), which are present
  in `final_master_dataset` even when `ANALYSIS_TYPE == 'chords'`. Passive sweeps
  carry chord/noise Sound IDs, so the tone can never be read from them. Cached per
  mouse (`_GO_TONE_CACHE`), including the `None` result.
- A mouse with passive sweeps but **no usable GoNoGo sweep** has no derivable Go
  tone; it remains eligible for `All` and is skipped/logged for a specific tone.
- `_tone_tag('5.6 kHz') -> '5p6kHz'` for paths/filenames (no spaces or dots);
  `_group_display('Expert_5p6kHz') -> 'Expert, 5.6 kHz Go tone'` for figure titles.
  Never put the raw label in a path.

### Per-cell brain-region storage + selected Whole cell/LFP routing (2026-07-14)
`run_intermediate_structure.py` now records the region for each accepted cell,
instead of treating the Excel `Brain Region` column as one global recording map:

- During the intrinsic pre-check, GUI and script mode require a **Whole-cell
  brain region for every accepted cell**. The first nonblank Excel region is only
  a default. Rejected cells receive no stored ID or region.
- Characterization and Optopatch rows store `[whole_region, null]`; Optopatch
  copies the accepted Characterization cell's region and hard-fails if its raw
  filename cell ID has no accepted mapping.
- For GoNoGo, Whitenoise, and Chords, the first accepted sweep that keeps LFP
  requires an LFP region. It is cached per cell and reused across behavior sweep
  types. A kept-LFP row stores `[whole_region, lfp_region]`; an excluded-LFP row
  stores `[whole_region, null]`.
- In the intermediate GUI that cached LFP region remains editable on every
  behavior sweep. Correcting it updates the per-cell cache, all previously
  retained LFP rows for that cell, and subsequent retained rows, preventing one
  cell from acquiring conflicting LFP-region metadata mid-session.
- Every new row carries `Brain_Region_Schema = "whole_lfp_pair_v2"`. The two
  positions are fixed and never inferred from list length. `RSP` and `RSC`
  canonicalize to `RSC` before storage, prompting, filtering, grouping, paths,
  and reports.
- New ingestion does **not** write `Recording_Info_JSON`. Analysis compatibility
  precedence is: versioned fixed pair, then old `Recording_Info_JSON`, then the
  original legacy `Brain_Region` convention. Any nonblank disagreement between
  sources raises a descriptive error instead of silently choosing a region.

Step 3 asks for one **Whole-cell brain region** and then one **LFP brain region**
available within those selected Whole-cell cells (`NONE` skips LFP). The GUI uses
dependent dropdowns: changing the Whole-cell region refreshes the valid LFP
choices. The Whole-cell/Vm pipeline uses every selected Whole-cell-region cell,
while every later LFP loop is restricted to the one selected LFP region. Outputs
are isolated as:

- `<mode>/<whole-region>/Whole_cell/...`
- `<mode>/<whole-region>/LFP/<lfp-region>/...`

`recording_selection.csv` records mouse, stored cell ID, Whole-cell region, LFP
region, metadata source, and selected-row count. GUI and script execution use the
same resolver and output structure.

Whole-cell and LFP exclusions are independent. `EXCLUDE_MICE` and
`EXCLUDE_CELLS` affect Whole-cell results; `LFP_EXCLUDE_MICE` affects only LFP
animal-level results, including Section 3 movement processing. The GUI exposes
both lists in separate fields. LFP plot limits are also independent and GUI
editable: `lfp_ylim` / `lfp_heatmap_vlim` for GoNoGo group plots,
`lfp_onset_ylim` / `lfp_onset_heatmap_vlim` for lick/movement-onset plots, the
per-step `wn_group_lfp_ylim` / `ch_group_lfp_ylim` and representative LFP
limits, per-step Whole-cell/LFP passive heatmap limits, and the passive movement
LFP onset limits for Whitenoise/Chords. `None` or `AUTO` retains automatic
scaling.

GoNoGo LFP trial eligibility is independently editable through
`gonogo_lfp_min_trials`. Each passive Whitenoise/Chords group and movement step
owns its own Whole-cell/LFP threshold pair (`*_vm_min_trials` and
`*_lfp_min_trials`), so those four steps remain independently configurable and
runnable. Passive group steps also own independent x-limits, separate
Whole-cell/LFP trace y-limits, and separate Whole-cell/LFP heatmap color ranges.
A wider passive x-limit expands the extracted epoch automatically; the
scientific baseline subtraction remains `-0.2..0 s`. Representative figures
show every available trial and deliberately ignore population minimum-trial
thresholds.

Whole cell preserves the established per-cell pipeline. LFP uses
`Sweep_ws_LFP` in physical µV, with raw baseline subtraction only—no AP removal,
spike detection, bandpass, or spectral transform in this path. Pool trials from
all eligible recordings/cells belonging to an animal first, then emit exactly one
animal mean for GoNoGo, Whitenoise, Chords, first/spontaneous lick, and movement-
aligned analyses. QC remains randomized and recording-level; statistics and SEM
are animal-level. LFP scalar outputs are signed early mean (20–50 ms), early
slope, signed mid/late means, and mid/late AUC; firing/AP and intrinsic/F-I/
rheobase/Optopatch cell analyses are skipped. Chords retains the Expert Go-tone
split. Passive representative LFP figures pool all selected-animal recordings
and remain saveable/previewable through the same GUI figure path.

Whenever a representative, group, movement, or statistics figure is added or
changed, verify all three GUI guarantees before handoff: it can be previewed one
figure at a time, it honors the save controls, and its statistical unit/output
location is documented in this file. Terminal mode must retain literal prompts
for inputs that the GUI exposes.

`analysis_parameters.txt` remains the reproducibility record. The runner does
not render a separate `analysis_pipeline` figure; parameter snapshots are text
only.

### Event ↔ WaveSurfer alignment — THE canonical rule (read this before touching any slicing)
There are **two clocks** in every sweep. They are offset by seconds and some
recordings also have a different effective cam0 rate than the configured/video-
header value. Fit the stored pre-aligned pairs as
`Wavesurfer = slope * cam0_index + offset`; do not force
`slope = WS_FS/CAM0_FS`. MTH066, for example, fits about 199.992 WS samples per
frame, or 100.004 Hz at `WS_FS=20000`, although its AVI header reports 200 FPS:

- **WaveSurfer clock** (`WS_FS = 20000`): Vm, LFP, the lick analog trace
  (`Sweep_ws_Vm` / `Sweep_ws_LFP` / `Sweep_ws_licks`), and the tone
  **`Wavesurfer`** column in `Bonsai_StateTransitions`.
- **Camera clock** (`CAM0_FS = 200` is the standardized output-grid default):
  all DLC / movement signals (pupil, whisker, face — one sample per native video
  frame). The video-aligned camera frame of each
  Bonsai row is the **`cam0_index`** column (built by `align_gostate_behavior`
  from `Camera_timestamp` / `Camera_harp_timestamp`).

**Rule: slice/place each event on the clock its TRACE lives on. NEVER mix.**

- Slicing a **camera-native** signal (movement, pupil) at a tone? Use the tone's
  **`cam0_index`** directly (`t = cam0_index / CAM0_FS`). Do **not** use
  `Wavesurfer / ratio` — that is off by the per-sweep offset (~2–9 s on real
  data; e.g. MTH084 cell1 ≈ 4.51 s ≈ 903 frames). `signal_epochs_by_outcome`
  and `pupil_tone_aligned_epochs(..., tone_cam_frames=...)` already do this;
  the naive `_ws_to_cam` is a **fallback only** for old data with no `cam0_index`.
- Detecting a movement onset in **camera frames** and then slicing **Vm**
  (WaveSurfer-native) around it? Map the frame to a WaveSurfer sample with the
  **per-sweep affine fit**: `ws = slope * cam_frame + offset`, with
  `cam_fs = WS_FS/slope`. The analysis passes that effective `cam_fs` plus the
  fitted `offset=` through
  `filter_spontaneous_movements` (threaded through `spontaneous_pupil_events`,
  `directional_pupil_onsets`, `spontaneous_movement_events`); `run_analysis.py`
  Section 3.1 computes `_cam_ws_offset` per sweep and prints an `[align]` line.
- Purely **WaveSurfer-native** work (spontaneous-lick onsets → Vm slicing in
  Section 2.2; tone-exclusion of lick bouts) needs **no conversion** — lick
  trace and Vm and `Wavesurfer` are all the same clock. Compare directly.
- **QC overlays** (`_add_event_overlays`) take an explicit `clock=` argument:
  `'cam'` for the DLC movement panels + video (camera-native trace), `'ws'` for
  the lick/Vm panels (WaveSurfer-native trace). Auto-detecting `cam0_index` is
  the wrong default for a WS-native panel — pass `clock='ws'` there (this was the
  Section 2.2 lick-QC misalignment bug).

Tone-event source (unchanged): for GoNoGo/Chords sweeps, Bonsai state
transitions filtered to `state_id ∈ {Go, NoGo, CatchTrial, Tone}`; for
Whitenoise, the `Sound` column filtered to `{15,16,17,18}` (dB indices).

### WaveSurfer channel UNITS changed between recording generations (2026-07-09)
`loadDataFile(..., 'double')` returns each channel in its **native unit**
(`header['AIChannelUnits']`), because the reader divides the ADC volts by
`header['AIChannelScales']` (documented as **"V per native unit"**). That native
unit is a WaveSurfer *setting* and Mao-Ting changed it:

| | Vm (AI0) | LFP (ch1, behavior file) |
|---|---|---|
| OLD (MTH084/097/**098**) | `V`, scale **1.0** | `V`, scale **1.0** |
| NEW (MTH103+) | `mV`, scale **0.01** | `mV`, scale **0.1** |

When `scale == 1` the file holds plain ADC volts and the **amplifier gain is NOT
applied** → divide by the gain. When `scale != 1` the gain is **already folded
into the scale** (`0.01 V/mV` = 10 V/V = the x10 headstage), so the native value
IS the physical one. Hence:

- Vm→mV: old `x1000/VM_GAIN` (= **x100**); new **x1**.
- LFP→µV: old `x1e6/LFP_GAIN` (= **x10000**); new **x1000**.

Hardcoding `analogScans[0]*100` (as the original code did) gives **-7487 mV** on
MTH103. Use **`ephys_processing.ws_channel_factors(file)`** → `{'vm_to_mV',
'lfp_to_uV'}`, and read it **BEFORE** `del file['header']` (every call site in
`run_intermediate_structure.py` does this now, passing `vm_to_mV=` into
`wsdata_reader` / `process_and_append_sweeps`). Both helpers default to the
historical x100 when the header is absent, so old behavior is bit-identical.
Verified on real data: MTH098 → -92.8 mV, MTH103 → -72.1 mV (both physiological).
The `lfp_gain = 10` local in `run_intermediate_structure.py` is a legacy name —
the real gain is `config.LFP_GAIN = 100` (`V*100000/10` == `V*1e6/100`).

### Movement onset detector quirk
- `detect_movement_onsets` has a subtle issue carried over from the original
  inline code: the baseline-quiescence window **includes the onset frame
  itself** (`iloc[i-1-baseline*fs : i]`). For real signals (z≈4–8) this is
  fine, the spike averages out across ~40 baseline frames. But for synthetic
  *step* changes (z≈30) the onset frame alone shifts the baseline mean above
  `base_thres` and the onset gets rejected. So synthetic tests need gradual
  ramps; real recordings work as documented.

### Eye-closed / pupil pipeline
- This package consumes good-tracking files produced by the **whisker_dlc**
  pipeline (now pupil-aware: pupil points are masked but NOT interpolated, and
  likelihood is preserved). The eye-closed detector here re-derives `eye_closed`
  from likelihood inside this package, so it's robust even if a caller passes
  a file from a different cleaning pipeline.
- For tone/stimulus-aligned epochs in **GoNoGo, Whitenoise, and Chords**, we
  leave `eye_closed` frames as NaN inside the epoch — better than dropping the
  whole trial. `np.nanmean`/`nanstd` across trials ignore blinks naturally. If
  the complete pre-stimulus baseline is closed/NaN, that epoch is dropped
  because it cannot be baseline-corrected. Apply this rule before passive
  per-level trial/cell averaging as well as in GoNoGo outcome slicing.

### Bonsai compatibility
- `align_gostate_behavior` handles **both** old (`Id/ElapsedTime/Trial`, `CatchTrial`)
  and new Bonsai formats by calling `normalize_bonsai_dataframe` first. Don't
  branch on Bonsai format in caller code; let this function handle it.

### State filtering — `Lick` rows (new acquisition)
- The newer **Python** acquisition (`maotinghsu/gonogo_task`, the port of the
  `2p_GoTone_modifiedLickTask` Bonsai workflow) writes an explicit **`Lick`**
  state row to `GoTone_StateTransitions.csv` at *every* detected lick (from the
  ITI loop, the Go response window, and the NoGo response window). These are
  sensor events, NOT trial outcomes — they MUST be filtered out before trial
  grouping / alignment or they corrupt iloc-based stimulus/outcome indexing.
- Filtered in three places (all updated 2026-06-23): `config.UNWANTED_STATES`,
  the two local drop-lists in `behavior_alignment.py`
  (`align_gostate_behavior` line ~115 and `process_behavior_and_ephys` line
  ~466), and the SECTION 2.5 QC-overlay drop-list in `run_analysis.py`.
- That same acquisition **no longer emits `ITIProlonged`** (the lick that caused
  prolongation is captured by a `Lick` row); `ITIProlonged` is kept in the
  filters anyway for backward-compat with older Bonsai data — harmless no-op on
  new data. There is **no `Blink` state** in `gonogo_task` — don't filter it.
- Canonical state_id set (from gonogo_task): `ITI, Lick, Go, NoGo, CatchGo,
  CatchNoGo, Hit, Miss, CorrectRejection, FalseAlarm, CatchHit, CatchMiss,
  Penalty, ManualReward, PostSessionCapture`. New `state_id` values are safe
  (consumers use whitelists / `.get(...,grey)`), but new NON-trial sensor rows
  like `Lick` need adding to the drop-lists above.

### Misc
- The `dlc_kinematics.py` originals (per `README.md`) were lifted from inline
  procedural code, not clean function defs. The newly added pupil + generic-
  bodypart helpers reuse the same z-score-of-distance recipe, so any future
  fix to that recipe should be applied to all of them.
- `WaveSurfer` files are read by the **vendored** `pywavesurfer` (workaround
  for a version-parsing bug in the pip-distributed copy when reading
  WaveSurfer 1.0.2 files). Use `from sippylab_analysis import loadDataFile`.

## Diagnostic workflow (debugging "why didn't event X fire?")
1. Inspect kinematics: `kin['Z-score_Distance']` (or `Z-score_DiameterChange`
   for pupil). Look at the max and where it lands relative to the expected
   event time.
2. Compare against thresholds in `config.py`: `MOVEMENT_THRESHOLD_Z` (default
   3.0), `MOVEMENT_BASELINE_THRESHOLD` (0.2), `MOVEMENT_MIN_ITI_SEC` (1.0).
3. If detections fire but get filtered: print the raw onset list before
   `filter_spontaneous_movements` and the `sound_ws_indices` list. Tone window
   is `±0.3 s / +1.0 s` around each sound (configurable via the env constants).
4. For pupil specifically: check `pupil_df['eye_closed'].sum()` and the
   distribution of likelihoods. The detector zeros out closed frames before
   z-scoring, so a closed-eye sweep will produce no onsets (correct).

## HPC notes
- Headless-friendly: kinematics, alignment, ephys, LFP, plotting (`Agg` backend).
- NOT headless: `interactive_preview.py` (PyQtGraph), any GUI file dialogs.

## Current status
- **2026-07-02 — clock-alignment overhaul (see "Event ↔ WaveSurfer alignment").**
  Fixed the systemic camera-vs-WaveSurfer clock mixing: tone-aligned movement and
  tone exclusion now use `cam0_index` / the per-sweep `offset` (previously off by
  ~2–9 s per sweep). `_add_event_overlays` got an explicit `clock=` arg — the
  Section 2.2 lick QC was drawing tone/outcome bars on the camera clock over a
  WaveSurfer-native lick trace; now `clock='ws'`. DLC QC uses `clock='cam'`.
  Section 3.1 Family B now also drops movement onsets within
  `FAMILYB_LICK_EXCL_SEC` (= 1.0 s) of a lick onset via the new
  `filter_events_near_licks` (WS-vs-WS, no conversion). NOTE: Section 3.1/3.2
  movement results changed vs. earlier runs because of the corrected alignment.
- Pupil/face/whisker analysis added 2026-06-21: `compute_pupil_diameter`,
  generalized `compute_bodypart_kinematics`, plus `pupil_face_analysis.py` with
  per-sweep `analyze_dlc_sweep` and tone-aligned epoch extraction.
- All existing whisker code (`compute_whisker_kinematics`, etc.) preserved as
  thin wrappers — existing `run_analysis.py` continues to work unchanged.
- Synthetic end-to-end test passes: eye_closed detection, NaN-blanking,
  tone-aligned epoch shape, z-score detection, tone-window exclusion.
- Not on GitHub (vs. whisker_dlc which is at `maotinghsu/Pupil_whisker_tracking`).

## Open items / roadmap
- Verify on one real sweep that pupil event counts match expectations from a
  fresh whisker_dlc good-tracking file.
- Extend tone-aligned analysis to face_2 / Whisker_1 if needed (the building
  blocks support it: pass any bodypart through `compute_bodypart_kinematics`
  and slice around tone events the same way as pupil).
- Consider adding a small `run_pupil_face_analysis.py` at the project root as
  a runnable example, parallel to `run_analysis.py`.
