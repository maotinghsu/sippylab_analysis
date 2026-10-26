# Infusion + WaveSurfer workflow

This is a new, separate intermediate format. It does not invoke or change
`run_intermediate_structure.py` or `run_analysis.py`. The previous workflows and
the standalone videos-only workflow remain available in the opening mode dialog.

## Start and review

Double-click `run_gui.bat`, then choose **Videos with WaveSurfer — infusion**.
Alternatively run `python run_gui.py --infusion-wavesurfer` in the analysis env.
The launcher sets this environment's native DLL path and initializes SciPy LAPACK
before OpenCV: the reverse order caused a Windows native crash during smoothing
on this workstation. It does not change packages or activate two conda envs.

### PCs without DeepLabCut

DeepLabCut is optional. The normal analysis environment can open saved infusion
HDF5s, run group analysis, show QC and reuse completed cleaned tracking without
the `DEEPLABCUT` environment, a trained model or napari. Keep **New tracking / redraw ROIs**
unchecked to reuse tracking. Video playback still requires the matching video;
group plots use the saved HDF5 traces.

On a new PC, create the analysis environment with
`conda env create -f environment.yaml`, activate `sippylab_analysis`, run
`pip install -e .`, then `python run_gui.py`. To use `run_gui.bat`, set
`SIPPYLAB_PYTHON` to that environment's `python.exe`; the batch default is the
existing workstation's `ephys_behavior_analysis`. OpenCV, PyQt5, pyqtgraph and
the HDF5 readers are analysis dependencies included in `environment.yaml`.

Only new/forced tracking, refinement preparation, label editing and retraining
check **DLC Python (optional)**. The check runs in a short separate process and
reports a missing interpreter or packages before starting the action. Saved
data stays available. If tracking is required by a queue item, fix the selected
environment and use **Retry failed item**; completed items are retained. A
rejected refinement request leaves the current QC review open.

For tracking, select a separate Python containing DeepLabCut and the existing
`whisker_dlc` helper, plus a valid trained-project config. The helper can be
installed in that environment or available in the sibling
`Pupil_whisker_tracking` checkout. Refinement/label editing also requires napari
and the original project/label files. No tracking packages are imported by the
analysis GUI. Availability checks do not run inference or verify GPU/model
compatibility; actual worker errors remain in the job log.

Optional-DLC validation (2026-09-23): the isolated commit snapshot passed **351
tests**, with four checks skipped for unavailable optional DLC/local fixtures.
The 22 new tests cover startup with tracking imports blocked, missing Python
or packages, saved HDF5/group previews, preserved QC, queue failure/retry,
worker launch failure, and cancellation/timeout cleanup. Compilation and the
Windows batch launcher passed with a nonexistent DLC path. No real inference,
label extraction, training or experimental-data writes were performed.

### LFP-only recordings (no patched cell)

1. Enter **Mouse information**. Whole-cell region, genotype and cell type are not
   required for an unpatched recording.
2. Go directly to **Session pairing** and click **Add LFP-only recordings (no
   characterization, Optopatch or ramps)**. Select one or multiple behavior HDF5s.
   Filenames must start with the mouse ID plus `_`; any remaining identifiers are
   source provenance, not invented biological cell IDs.
3. Double-click each row. Select its video folder and confirm session ID,
   treatment/dose/date and **LFP region**. Cam0 AVI, VideoTimestamps_cam0.csv,
   DO3Pulses.csv, DO2Pulses.csv and Harp PiezoTrace.csv are still required.
4. Choose a durable output root, then **Start alignment / QC**. Characterization,
   Optopatch and PRE/POST ramps are not applicable. Local video copying, tracking
   reuse/DLC, alignment, refinement and QC acceptance work as before.
5. QC shows LFP, pupil, whisker, face, piezo and video, with **no Vm panel**.
   Exclusions offer **LFP only** (default) and **All aligned signals**. The cyan
   selector is on LFP. Accept QC, then save from **Save / reopen**.

A mouse dataset may contain both patched cells and LFP-only sessions. Adding
either type does not reset the other. Patched sessions still require their own
accepted characterization and Optopatch review/explicit skip. PRE and POST ramps
are independently optional: explicitly choose **Not recorded** for missing tests.
All pairing rows must be confirmed, and all recorded patched-session ramps reviewed,
before starting the combined alignment queue; unrelated unpaired cells do not gate it.
Recording type cannot be changed once processing has started.

### Patched-cell recordings (Vm + LFP)

1. **Mouse information:** enter metadata manually, or import the recording
   workbook and select/confirm an `Information` row. For MTH146, choose the
   appropriate date/treatment row, not automatically the first row. Import is
   read-only; source identity, worksheet and Excel row are retained. The sheet's
   Brain Region is only a Whole-cell default. Sheet treatment/dose are provenance,
   not global session assignments. Mouse metadata is locked when the first roster
   or LFP-only recording is added.
2. **Characterization:** select files for all cells together; for example
   `MTH146_3_0001-0031.h5` and `MTH146_4_0001-0033.h5`. Click **Build cell roster**.
   Raw IDs are inferred and numerically sorted; cells 3 and 4 stay 3 and 4 even
   if one is rejected. Duplicate/overlapping acquisitions and mixed mice are errors.
   Review each continuous Vm/current overview at native sample rates, with sweep
   boundaries. Choose cell type, AP peak height (default −15 mV), selected step,
   and Whole-cell region. Keep the cell and review its per-sweep resistance QC,
   or reject it with a reason. **LFP region is not required at this stage.**
3. **Optopatch:** after all characterization reviews, bulk-select Optopatch files
   (examples: cell 3 `0032-0036`, cell 4 `0034-0038`). Review accepted cells' sweep
   inclusion, then genotype eligibility, per-file evidence and final type. Missing
   recordings can be explicitly skipped with a reason and manually resolved type.
   Rejected cells are not added to this queue. See the classification rule below.
4. **Session pairing:** bulk-add behavior HDF5s (examples: cell 3 `0040`, cell 4
   `0042`). Optionally bulk-select ramp files into the source pool. Double-click
   each table row, select its video folder, assign recorded PRE and POST ramps explicitly
   or choose **Not recorded** independently for either period,
   and confirm session ID, treatment, dosage and **LFP region**. Filenames must
   agree with mouse/raw cell ID. One confirmed LFP region is shared by each cell's
   sessions. No list-order pairing or automatic PRE/POST role assignment occurs.
   Pair one single-sweep behavior HDF5 with one folder containing one cam0 AVI.
5. **Ramps:** review only recorded PRE and POST ramps. If neither was recorded,
   proceed directly to alignment/QC. Example
   cell-3 PRE=`0037-0039`, POST=`0041-0043`; cell-4 PRE=`0039-0041`, POST=`0043-0045`.
   Reject artifacts/change dV/dt thresholds and recalculate before accepting.
   Blank injection intervals use unambiguous stimulus metadata; otherwise enter
   explicit `start,end` seconds. Complete all ramp reviews before alignment.
6. **Alignment / QC:** choose a durable output root in **Save / reopen**, then
   start the alignment/tracking queue. Normal tracking reads the original cam0
   video; `C:\DLC\VideoCache` is staged only for requested refinement. Completed
   matching cleaned tracking is reused; missing tracking uses the existing model,
   ROI selection and cleanup in a separate **DEEPLABCUT** process. The analysis
   GUI itself stays in **ephys_behavior_analysis**. Review each session's combined
   QC before the queue proceeds. **Refine tracking** retains the existing
   napari/explicit training-confirmation workflow, before accepting the session.
   Closing QC pauses; **Continue queue** reopens the candidate without retracking.
   Use **Edit exclusions** to omit bad periods (instructions below). A current QC
   view can be saved as PNG. Accept combined QC to add the session.
7. Save under **Save / reopen**. Each save creates a new numbered run, never
   overwrites the previous run. Reopening an infusion HDF5 permits inspection or
   exclusion editing and does not replace an in-progress mouse dataset. It uses
   stored tracking and alignment without rerunning DLC; the same video must be available for
   playback. Relocated playback files require explicit selection and content/
   frame-count checks.

**Continue queue** resumes pending/paused items and leaves failed items for
**Retry failed item**. **Stop queue** cancels the current worker or pauses its
review; already completed cells/sessions remain in memory. A closed QC is never
an acceptance or scientific rejection. Wait for cancellation to finish before
continuing. Save/close napari yourself before stopping its label-editing stage.
All queue/draft resumption is within the current window: saved HDF5s reopen for
QC/exclusion editing, not cross-restart batch resumption. A partial save publishes accepted
numerical data plus review metadata; unfinished numerical drafts remain in memory.

If tracking reaches 100% and fails writing a long `*_meta.pickle` filename,
the updated tracking worker supports long Windows drive/network output paths.
Dismiss the error with **OK**, then select **Retry failed item** in the existing
window. This loads the worker fix without restarting the GUI or losing the queue.
Inference must rerun for that failed recording because its predictions were not
saved; completed tracking and reviews remain available. The retry uses a new run
folder and preserves the failed run for inspection.

If **Refine tracking** instead reports **No metadata found**, an older publication
may have omitted long DLC filenames even though the original tracking completed.
The updated preparation worker recovers those files from the matching original
completed run after identity and hash checks; it does not rerun tracking.
Click **OK**, **Retry failed item**, then **Refine tracking** in the reopened QC.
Keep the window open to retain accepted items. After completing and saving the
batch, restart the application to load the publication fix for future recordings.
If the original files are unavailable or do not match, recovery stops and the
existing cleaned tracking remains available for review.

Refinement retraining always reserves an unused DLC iteration. After iteration 27,
the next run uses 28 unless it is already occupied; failed/partial runs are never
overwritten. The log shows the selected iteration and folders omitted because
they have no saved human CollectedData. Those folders/images stay untouched and
registered; your saved 18-of-20 labels are accepted alongside historical labels.
The merged rows/coordinates are verified before training. Live project config
advances only after training/evaluation succeeds; it remains at 27 while 28 trains.
After stopping, use **Continue queue** for a paused item or **Retry failed item**
for a failed one, then **Refine tracking**, save/close napari and confirm training.
Worker-only fixes are loaded by the new process; a GUI restart is not required.

Pairings lock after their numerical processing starts. A different source
selection or a changed accepted cell requires a new window, protecting reviewed
results from accidental reassignment. Full paths remain available in table
tooltips and the pairing editor.

The strict source-path matching behavior of the existing video cache/output
allocator is unchanged. A recording opened from a different source path may still
get a new date/mouse suffix; that previously reported matching fix is deferred.
No duplicate folders are merged or deleted. The new window deliberately does not
expose the old standalone cache-cleanup action, whose durability checks depend on
the old output format.

## Group analysis of saved intermediates

### Main tabs and independent runs (updated 2026-10-06)

The shared dataset selector is above four main tabs; click its heading to collapse
it after selecting recordings. Each analysis tab has its own **Run** and **Save
this category** actions. Switching tabs retains results and selections.

Panel areas now scroll vertically when they exceed the available window height.
Use the scrollbar to reach lower controls, results and figure selectors. Movable
panels, the Panels menu and saved layouts remain available.

| Main tab | Pages |
| --- | --- |
| QC | Tracking / video, AP removal, Movement detection QC, Individual movement QC |
| Movement-related analysis | Pupil dynamics, Whisker / face intervals, Movement groups |
| Infusion-aligned Vm/LFP analysis | Vm / firing-rate intervals, Moving summaries / compare, Power / heatmaps, PRE / POST SD |
| Intrinsic property analysis | Ramp rheobase, Intrinsic properties, Optopatch, Vm / LFP preview |

**Pupil dynamics:** select a saved recording and click **Preview / Save figure**.
Choose native diameter in pixels (default) or its saved z-score. The popup preserves
blinks/exclusions, camera gaps and measured infusion shading; no video or movement
approval is required. Inspect these dynamics alongside your recording observations
when assessing infusion. There is no pupil dilation/constriction event analysis.

**Fixed intervals:** Whisker / face intervals and Vm / firing-rate intervals each
have their own editable duration, initially **5 s**. Bins include PRE, infusion and
POST, anchored to the first measured onset. Their coverage requirement defaults
to 80% of the requested interval. Reviewed movement counts are divided by valid
camera exposure; zero events with adequate exposure means zero rate. The PRE/POST
group minimum of five events does not apply here. Rates pool counts/exposure
within each mouse, then weight mice equally. Vm bins show AP-removed mean voltage
and the rate from the same AP peaks used for removal. They start in absolute units;
select **Subtract recording PRE baseline** for differences. Both forms are exported.
The separate Moving summaries page retains its current moving-window calculations.

**Ramps:** the minimum accepted sweep count is editable, initially **3 per side**.
Every qualified saved sweep contributes to the cell average, including when more
than three qualify. No AP threshold is recalculated. In **Individual**, choose
**PRE / POST / Following → Mouse ID → Neuron ID**, load the cell's sweeps, then
choose **Sweep ID**. Exactly one sweep is plotted; labels include date, recording
and acceptance/rejection.

The **Group** figure shows reviewed PRE/POST rheobase (or original PRE/Following)
on its own. To compare changes between treatments such as Saline and Cocaine,
open **Figure selection -> Compare changes**, select the first and second group,
and click **Preview / Save figure**. The second list contains different
treatments/doses with the same region, cell type and timepoint. Choose DS in both
groups to compare pooled DMS + DLS cells.

Each point is one eligible cell's **POST - PRE** change in pA. Repeated recordings
are pooled within cells using the existing ramp rules; all exclusions and
minimum-sweep requirements apply. Following groups compare the matching Following
timepoint minus original PRE. Figures show individual cells and mean +/- SEM.
For independent groups, the two-sided Mann-Whitney U p-value is unadjusted and
requires at least two complete cells per group. Shared cells or insufficient
counts display a reason instead of a p-value. Save this category includes all
compatible comparisons, their figures, and ramp_comparisons/ramp_comparison_cells
CSVs plus HDF5 data.

**Ramp group exclusions:** before running analysis, check **Exclude PRE** and/or
**Exclude POST** for an original recording, or **Exclude Following** for an
individual later recording. Checked means excluded from ramp group analysis
only, including DS. Missing periods and LFP-only recordings cannot be checked.
The table identifies each mouse/date/neuron/recording and the original source
for Following. All timepoints start included.

An excluded POST leaves its original PRE available for Following comparisons.
An excluded PRE removes that baseline from every comparison depending on it.
Following 1 and Following 2 remain separately numbered even when one is excluded.
Remaining repeats are pooled using only included sweeps, with the same minimum
accepted count; group figures/statistics use complete pairs and equal cell weights.
Saved values and acceptance decisions remain visible, and sweep previews remain
available. The results table separates saved eligibility from group-record
eligibility/reasons; pooled group eligibility/counts are exported at cell level.

Changing a checkbox requires rerunning **Intrinsic property analysis**. Other
analysis categories remain available. Existing mouse/cell exclusions still apply.
**Clear ramp exclusions** clears only this panel. Choices survive adding files
and clear with dataset selection; they are never application-wide defaults.
Each saved category includes ramp_exclusions.json/CSV and matching HDF5
configuration/audit, including original-source identities and dependent baseline
exclusions. Older results/callers without this configuration use no exclusions.

Saved follow-up links identify Following ramps automatically. For older unlinked
recordings, use **Following ramps — group-only source assignment**: choose the
later recording, choose its original source, and apply. Sources must have the same
mouse/date/neuron/condition. Later saved POST is labelled **Following**, its PRE is
ignored, and original PRE is the comparison baseline. Multiple Following recordings
remain separate timepoints. This assignment does not edit HDF5 inputs or Vm/LFP
infusion alignment. Select the original source's Ramp checkbox too.

**Intrinsic properties:** after loading the selected saved cell, use **Preview /
Save all sweeps** to overlay all its characterization recordings. Vm and current
start at each sweep's own time zero, with original samples and gaps. Rejected sweeps
are dashed and labelled. The single-sweep and F-I options remain available.

Pupil, ramps, intrinsic, Optopatch and native Vm/LFP previews work before analysis.
Vm/LFP previews with no measured infusion onset or saved timing link are labelled
**Seconds from recording start**. Edit the LFP band-pass in **Infusion-aligned
Vm/LFP analysis → Power / heatmaps**, also reachable from the native preview page.
Movement approvals only gate Movement-related analysis. QC shortcuts select the
current individual recording when available. Every applicable page keeps its
popup **Preview / Save** control and movable/resizable panels.

New outputs use `infusion_group_v10`, under `Infusion_Group/<Category>/run_NNN`,
and contain only that category's tables/figures. Added tables are
`bins_recordings/units/groups.csv` and `movement_bins_recordings/units/groups.csv`.
Existing moving and PRE/POST tables remain. `setup_v5` preserves moving defaults
while initializing the two independent fixed intervals to 5 s.

### Detailed controls

Open **Infusion group analysis — saved intermediates** from the launcher, or
`python run_gui.py --infusion-group` in `ephys_behavior_analysis`. Restart an
already-running GUI to load the new menu. This mode needs only saved numerical
intermediates, not videos, raw acquisitions, characterization files or DLC.

1. **Datasets:** select multiple saved infusion HDF5s or discover a folder.
   Infusion v1/v2/v3/v4 schemas are supported. Review the table's independent
   Vm, LFP, Ramp and Movement checkboxes; LFP-only rows cannot select Vm or ramps. Overlapping saved
   revisions start unchecked. Select ONE revision for each acquisition; choosing
   two blocks analysis instead of silently counting the recording twice.
   If more than one revision is selected for a category, the GUI highlights the
   conflicting rows and lists their source file paths before starting analysis.
   Keep one copy and uncheck Vm, LFP, Ramp and Movement on the other copies.
   Mouse/cell group exclusions retain individual recordings, so they do not
   resolve a duplicate-version selection.
   **Group exclusions** in the shared dataset selection area lets you check mice
   or individual cells to omit from group results. Mouse exclusions affect every
   group; cell exclusions affect Whole-cell and ramps only, using mouse/date/raw
   cell identity. LFP and behavioral rates remain eligible for an excluded cell.
   Individual results/previews remain available, and the table shows the scope.
   Exclusion edits require rerunning the desired category; Clear exclusions
   restores eligibility without changing the recording-selection checkboxes.
   Exclusions survive adding files in the current window and clear with dataset
   selection. Each saved run includes its configuration and recording/signal audit
   in group_exclusions.json/CSV and HDF5.
   Whole-cell group selectors also include **DS = DMS + DLS**, alongside DMS and
   DLS, for Vm/rate, power/PSD/heatmaps, movement-aligned Vm and ramps. DS averages
   repeats within cells, then equally weights eligible cells from both regions.
   Treatment, dose, cell type and ramp timepoints remain separate. DS can use the
   available region when only DMS or DLS is selected. LFP groups are unchanged.
   Analysis controls are in their corresponding tabs, not Datasets. PRE start/end
   are relative to the FIRST measured WS infusion ON and POST start/end to the
   FINAL measured WS infusion OFF; edit the synchronized Moving summaries or Power controls.
   Defaults are PRE=-60..0 and POST=0..60. Minimum coverage is shared by the interval
   and moving pages; Hann timing is in Power / heatmaps, and LFP filtering for
   voltage/SD/movement is in Moving summaries.
   Review AP removal and any selected movement events, then run the desired category.
   Calculations run in a worker; Stop cancels cooperatively without changing sources.
2. **AP removal:** available immediately after selecting Vm recordings, before analysis.
   Select a recording, adjust dV/dt threshold (mV/ms), before-onset and after-recovery
   padding (ms), and minimum upstroke separation (ms). Advanced controls expose
   onset, peak and recovery search limits. Click **Apply and preview** to inspect
   raw Vm above cleaned Vm with matched axes, detected peaks and shaded cuts.
   Full/custom time ranges preserve every native sample; processing uses full finite runs.
   Defaults: CIN 10 mV/ms with 1.5/2.5 ms padding; other cells 15 mV/ms with 0.5/1 ms.
   Separation is 2 ms; onset/peak/recovery searches are 5/5/20 ms. Reset to cell-type
   defaults is per recording. Overrides persist separately for each source revision.
   Detection changes also update firing rates; downstream results require reanalysis.
   The corrected onset search starts at the detected upstroke, not the voltage peak.
   Recovery is the first sample after the peak at/below onset voltage. Deduplicate peaks,
   merge padded cuts, and linearly interpolate between valid surrounding samples.
   Missing two-sided anchors leave NaNs; search-limit and anchor failures are flagged.
   LFP-only rows skip this step; LFP is never AP-cleaned.
   **Movement detection QC:** select a movement recording, edit the z threshold,
   minimum separation, quiet baseline and event-epoch settings, then preview only
   the selected whisker or face trace and markers. Approve or reject each
   type separately. Decisions persist for the saved source revision and criteria;
   a changed source or criterion requires another review. Individual movement QC
   navigates detected events with Vm, LFP, whisker and face from top to bottom.
   Approval saves the QC decision but does not calculate groups. After both
   types are approved or rejected for each selected movement recording, click
   **Run Movement-related analysis**. Then choose a
   result from the Movement groups **Group** or **Individual** sub-tab. Group
   previews show PRE/POST mouse-weighted event rates and cell-weighted Vm or
   trial-weighted LFP event-aligned traces/heatmaps. Individual previews show
   recording rates, recording event-aligned averages and a separate event browser.
   The editable minimum defaults to 5 events per Vm cell / LFP trial / rate mouse
   and period, applies to rates and traces, and does not invalidate detection approvals. Repeated
   recordings pool Vm events within cells and rate events/exposure within mice;
   LFP events stay within each recording trial; titles
   report included PRE and POST event totals. A shared camera/LFP source counts
   once across cell rows. Vm, Power and Ramps also separate
   existing Group and Individual result lists; SD remains group-only and Traces
   remains individual-only.
3. **Moving summaries / compare:** select a treatment/dose/Whole-cell-region/cell-type result.
   Review paired cell means, means/SEM and POST−PRE change. Complete recording
   pairs are averaged equally within each mouse/date/raw-cell before group
   summaries. Mice counts are reported alongside cell N.
   The **Moving summaries / compare** tab offers recording and group time
   courses for mean Vm, mean filtered LFP and Vm firing rate.
   Edit shared PRE/POST periods here or in Power / heatmaps; both copies stay synchronized.
   Set **Moving window (s)** and **Step (s)** in the tab, then apply/recalculate.
   Defaults are 10 and 1 seconds. Window centers align to first infusion onset;
   only full windows inside the recording are shown. Mean Vm uses AP-removed Vm. Firing rate
   counts unique AP peaks on recorded Vm using the applied per-recording AP
   detector and divides by valid recorded seconds; silent valid windows are zero.
   **Minimum valid coverage** defaults to 0.80 and is shared with other metrics.
   LFP filter enable/cutoff controls here affect voltage, SD and movement metrics.
   Power has its own unsmoothed time courses in Power / heatmaps. Minimum coverage applies to full
   selected-duration windows; windows crossing QC exclusions remain unavailable.
   Voltage and firing-rate curves show **moving value minus that recording's PRE baseline**.
   PRE is the shared period editable in Moving summaries and Power / heatmaps. Baselines use native
   processed-sample means or
   AP count / valid seconds. They are calculated directly from PRE, independently
   of moving boundaries. Missing baseline coverage makes differences unavailable;
   valid silent baselines are zero. Absolute values and baselines remain exported.
   Group curves average repeats within cells for Vm and retain each LFP recording
   as a separate trial, with metric-specific N and distinct mouse counts. Group, Individual and Compare preview tabs
   separate result lists; Compare overlays any two distinct curves with the same
   signal and metric, including one group plus one recording. Exported
   moving_recordings/moving_units/moving_groups CSVs and HDF5 contain absolute values, baselines, differences,
   counts, coverage and unavailable-value reasons. Differences are formed within
   recordings before averaging repeats and biological units.
4. **Power / heatmaps:** choose individual or group heatmaps, pre/post PSD curves
   or shared editable-band power comparisons (default **1–4 Hz**): absolute mV²
   for Vm and absolute µV² for LFP. Spectra/heatmaps use mV²/Hz and µV²/Hz, respectively.
   Edit shared PRE/POST periods here or in tab 7; PRE uses the first measured
   infusion onset and POST uses the final infusion end. Hann window/step default
   to **2 s / 0.5 s** (75% overlap). All power/PSD/heatmaps use **recorded Vm with
   APs retained** and **recorded LFP without additional bandpass filtering**.
   The unsmoothed power time-course band defaults to **1–10 Hz**: integrate each
   complete Hann PSD independently, retaining absolute values without a moving
   average or PRE subtraction. The LFP filter in Moving summaries affects only
   voltage/SD/movement, never spectral values, coverage or edge validity.
   Vm/LFP frequency ranges are independent, initially **1–10 Hz**. Apply/recalculate
   changes these analysis ranges or the comparison band. Vm uses cells; all LFP group
   averages use the earliest selected infusion trial per mouse/treatment/dose across
   dates, with no replacement for missing metrics. Choose by acquisition date/time,
   falling back to unique filename acquisition counters; ambiguous order requires
   selecting one candidate. Later trials remain individually available. Group PSD
   shows frequency-wise mean ± SEM across cells or retained mice (N > 1); PRE and POST
   are independently available. Individual offers PRE/POST comparison-band power
   (default 1–4 Hz), averaged PRE/POST PSD without SEM, and a separate PRE / immediate
   POST / later follow-up power figure for each selected linked follow-up. Preview /
   Save and batch exports use the same figures and saved layouts.
   Trial means/SEM are descriptive, with no inferential LFP p-values. One LFP
   region is allowed per mouse (RSP aliases RSC); missing region values inherit
   a unique known region, and conflicts block analysis without editing inputs. LFP groups never filter by cell type.
   In this tab, uncheck **Full heatmap time range** to set start/end seconds
   relative to first infusion onset. Vm and LFP each have automatic/manual color
   limits on a linear scale. Both signals use nonnegative PSD colors; automatic limits
   start at zero. **Heatmap bin width (Hz)** is
   independently editable per signal, default **1 Hz**, and must be at least native
   FFT spacing. It averages absolute density over frequency bands;
   it does not change the Hann window or integrated comparison power. Display
   edits redraw without re-analysis and apply to exports. Captions distinguish
   **Native frequency spacing** (actual fs/window-sample-count) from **Heatmap bin width**
   (display setting). A shorter final display bin is identified explicitly.
   Interval/PSD captions report their native spacing and relevant frequency band.
   Infusion-fraction and
   N-valid auxiliary panels have been removed throughout the group figures.
5. **Pre/post SD:** compare within-window population SD (`ddof=0`) of spike-removed
   Vm (mV) or filtered LFP (µV). This is trace variability, not the SEM error bars
   across cells/trials. Average complete recording-level Vm SD pairs within cells;
   retain each complete LFP trial pair separately;
   never pool samples or pair a PRE-only recording with another's POST-only data.
   Edit PRE/POST start/end directly in this tab, then **Apply / recalculate SD**.
   These windows affect SD only; other comparisons and moving baselines retain
   the shared periods from Moving summaries / Power. Defaults are PRE=-60..0 from first infusion onset and
   POST=0..60 from final infusion offset. SD-specific bounds and coverage are exported.
6. **Intrinsic properties and Optopatch previews:** after loading
   intermediates, select a **Dataset / revision**, **Raw cell**, and **Load saved tests**.
   These tabs work before group analysis and are independent of Vm/LFP/ramp
   selection checkboxes. Each raw cell appears once per dataset, even with multiple
   infusion sessions; source revisions remain explicit separate choices.
   Select **Recording** and **Sweep** to inspect every native sample, with Vm above
   injected current or measured optical TTL and time from the test sweep's start.
   Intrinsic previews shade stored baseline/injection windows and offer a **Saved
   F-I (all cell sweeps)** view using stored points without averaging.
   The scrollable summary shows stored resistance, resting Vm, sag, step rheobase,
   available AP amplitude/half-width values, counts, and sweep QC reasons.
   Optopatch shows saved ON/OFF means, response difference, thresholds, genotype,
   proposed/final type, confirmation and override/skip reasons. Rejected sweeps
   remain browsable. Older absent fields display **Not saved**, and missing tests
   or LFP-only datasets show explanatory messages rather than fabricated results.
   These are read-only previews: no reanalysis, classification or QC edits, no new
   approval gates, and no source-file writes. Use the plot toolbar to zoom/pan or
   save the displayed figure; these previews are separate from bulk group exports.
7. **Ramp rheobase:** inspect saved reviewed means, actual accepted/expected
   counts and eligibility reasons. The editable minimum is 3 per side by default;
   all qualified sweeps are averaged, with source sweeps counted once. Missing ramps
   only exclude this comparison. Ramp-only selection works without continuous signals.
   The unit is mouse/date/raw-cell, grouped by treatment/dose/region/type.
   Thresholds are not recalculated and step rheobase is never substituted.
   The Individual period/mouse/neuron/sweep selectors plot one native sweep with
   measured current, injection shading, original threshold and saved QC. Rejected
   sweeps remain inspectable. Following assignment and comparisons follow the rules
   above; later PRE is ignored in summaries and bulk ramp exports.
8. **Vm / LFP preview:** select a recording and click **Load / refresh traces**.
   Recorded Vm with APs is above filtered LFP, with shared time and independent
   voltage axes; a single available signal uses one panel. The separate LFP
   before/after selector choice retains filter diagnostics. Grey is infusion, purple is
   QC/nonfinite gaps, orange is filter edge guards or segments too short to filter.
   Uncheck Full recording and enter relative-to-first-onset start/end seconds to
   inspect a shorter range. Filtering still uses full valid segments; zoom never
   changes metrics. Every native Vm/LFP sample is plotted, with original time and
   NaN gaps retained. There is no downsampling or line-path simplification in
   either previews or exports, including the LFP before/after diagnostic.

After analysis, **Save new group-analysis run:** select the output parent and whether to save
PNG/SVG figures. Parameter/selection changes invalidate prior results until
recalculated. Every save creates a new `Infusion_Group/run_NNN`.
Heatmap display-only edits retain numerical results; display_settings.json
and the HDF5 preserve the applied display choices.

Successful analysis settings and valid heatmap settings persist between launches
in user-local Qt settings (`Sippylab/InfusionGroup`, `setup_v5`). Migrate older
settings while retaining analysis parameters and display time/bin controls; reset
old z-score colors to automatic nonnegative PSD limits. Recording selections and
paths are not stored. AP overrides use separate `ap_recordings_v1` entries keyed by
hashed source path, revision stamp, cell/session identity and cell type; changed
revisions start with cell-type defaults. General reset restores analysis/display
settings; **Reset to cell-type defaults** resets the selected recording's AP controls.

All calculations use saved exclusion-aware signals. Power/PSD/heatmaps retain Vm
APs and use LFP without additional bandpass filtering. Voltage/SD/movement use
the infusion-specific AP remover on finite Vm segments; legacy AP routines stay unchanged.
For voltage/SD/movement, enabled LFP filtering is fourth-order Butterworth SOS forward/backward
(zero phase), separately in each finite segment. Drop `3 / low_cutoff` seconds
at BOTH ends of every segment (3 s with the default 1 Hz cutoff), a conservative
edge policy rather than a universal transient guarantee. Too-short segments stay
unavailable. Validate `0 < low < high < fs/2`; failure excludes filtered LFP metrics, with a
reported reason. Filter-disabled LFP SD uses the unfiltered trace. Power always
uses the recorded signal; filter failures preserve valid raw power.
Exclusions/missing samples are never joined or interpolated across. PRE/POST
means need 80% of the REQUESTED window by default, not 80% of a shortened recording.
Unavailable metrics remain NaN with coverage/reasons in the log and output tables.

Spectra default to 2-second Hann-window density-scaled periodograms, constant
detrending, 0.5-second spacing (75% overlap), native acquisition rate and no padding.
Window and step are editable, with `0 < step <= window`. Centers lie on a common
hop grid relative to the first measured onset. Native FFT bin spacing is about
`1 / window_seconds` (0.5 Hz by default); use that common spacing, not artificial
0.1 Hz interpolated detail. Only band endpoints and small sample-rounding differences
need interpolation. Actual native spacing and effective window duration are saved.
Reject windows crossing
any missing/excluded sample or boundary. Average eligible PRE/POST periodograms
only when both sample coverage and complete-window coverage meet the selected
threshold. This averaging of overlapping modified periodograms is **Welch-style**;
each heatmap column is one segment's spectrum, not a separate multi-segment Welch
average. Integrating the chosen band yields power. Absolute PSD (mV²/Hz or µV²/Hz)
and power (mV² or µV²) are used for plots and exports. No group power z-scores
are computed. Heatmaps average density within their display bands. PRE/POST plots
show absolute values. Power time courses integrate each individual periodogram,
with no temporal smoothing or PRE subtraction. Missing PRE does not suppress
otherwise valid absolute time-course power or POST spectra. Moving voltage/rate
differences still require their respective PRE baselines.

Heatmaps show the PSD without infusion TTL shading or a TTL legend. Infusion-period
power values remain in the data; measured intervals and group infusion fractions
remain in numerical exports. Time zero is first measured onset. Variable durations and QC gaps are not
silently aligned to a made-up common infusion end.

Paired two-sided Wilcoxon is reported for Vm means, Vm SD/band power, ramp
rheobase (cells), and behavioral movement rates (mice). LFP summaries are
descriptive means/SEM across mice using the first selected trial per mouse,
treatment and dose, with both retained-trial and mouse counts and no
inferential p-values. P-values are unadjusted; no between-treatment or
per-heatmap-pixel testing is performed. N<2 is unavailable; all-zero paired
differences give p=1. SEM is unavailable for N=1.

### Adjusting panels and saving figures

Every applicable group-analysis step offers **Preview / Save figure**. Figures
open in separate windows. Select a panel, colorbar, title/caption or legend in the
editor; use normalized position/size fields, or enable dragging. Drag a selected
panel's lower-right corner to resize it. Set overall width/height in inches and
export DPI separately from the preview window's size. Save as PNG, SVG, PDF or
**Adobe Illustrator (*.ai)**;
the saved canvas retains the selected dimensions and layout.

SVG labels remain editable text, with Arial as the default font for consistent
Illustrator/Inkscape import. Explicit font choices are retained; custom fonts
must be installed in the editor. Images are embedded and panels remain grouped.
Use Illustrator's **File > Open** to edit the SVG or AI, then its Type tool to
change individual labels. Re-export older outlined SVGs to get editable text.

Native AI saving requires Adobe Illustrator installed on Windows. It uses
Illustrator's own save command and verifies the resulting file before replacing
the destination. Finish any open Illustrator dialogs before saving. For group or
pupil-comparison batches, enable **Also save AI** beside **Save PNG + SVG figures**
to produce matching AI copies. PNG/SVG/PDF saving works without Illustrator.

Step controls/tables/summaries are dock panels: drag their title bars to move or
float them, and drag borders to resize. **Panels** reopens hidden panels and
**Reset layout** restores defaults. Figure layouts are remembered by figure type
and structure, without depending on which mouse is selected. They are restored
next session and applied to batch PNG/SVG exports; the run saves a layout snapshot
in display_settings.json and HDF5. Layout edits do not change analysis values or
movement approvals. Source or selection changes clear obsolete previews.

Tracking/video uses a separate synchronized, read-only popup. Its video and trace
panels can be moved and resized inside the window. **Save current combined QC view
as PNG** captures that arrangement, the displayed frame and aligned traces.

Saved output:

```text
Infusion_Group/run_NNN/
  parameters.json, selection.json, display_settings.json
  group_results.h5             # infusion_group_v12; first-trial selection, PSD SEM, raw power, layouts, moving/movement results
  recordings.csv              # bounds, means, SD, coverage, power, processing, reasons
  ramps.csv                   # reviewed means, accepted/expected counts, eligibility
  units.csv, statistics.csv, skipped.csv
  bins_recordings.csv, bins_units.csv, bins_groups.csv
  moving_recordings.csv, moving_units.csv, moving_groups.csv
  power_recordings.csv, power_units.csv, power_groups.csv  # unsmoothed absolute power and input/window provenance
  movement_reviews.csv, movement_events.csv, movement_recordings.csv
  movement_units.csv, movement_groups.csv
  movement_bins_recordings.csv, movement_bins_units.csv, movement_bins_groups.csv
  Movement/<event_type>/<region>/*.png, *.svg
  Whole_cell/<region>/*.png, *.svg
  LFP/<region>/*.png, *.svg
  complete.json                # published last; absent on an interrupted export
```

Native Vm/LFP traces are read from the selected intermediate on demand for previews and
trace-figure exports; accepted event epochs are stored on the 1 kHz group grid.
If a source changes after
selection, reload/reanalyze before previewing it. Exported trace figures cover the
full recording; an interactive shorter preview range is display-only.

Group v10 numerical structure:

```text
analysis_category                            # movement, infusion or intrinsic
records[]/signals/vm/bins/                   # absolute/delta values, baseline, coverage/reasons
records[]/movement/types/{whisker,face}/bins/ # counts / valid exposure, coverage/reasons
movement_bin_groups[]/                      # within-mouse pooled exposure, equal mouse weights
records[]/ramp/                             # minimum_sweeps, reference, comparison, following_index
records[]/metadata/{trial_id,trial_label}       # original infusion identity for linked followups
records[]/metadata/ap_removal/                  # effective per-recording settings
records[]/signals/{vm,lfp}/spectrum/
  psd, pre/post_psd, normalization=none, psd_units, power_units
  pre/post_comparison_power, coverage, windows, reason
  native_frequency_spacing_hz, effective_window_s
  input_signal=recorded, ap_removal_applied=False, lfp_filter_applied=False, temporal_smoothing=none
records[]/signals/{vm,lfp}/power_series/
  power, time_s, start_s, end_s, window_s, effective_window_s, step_s
  power_low_hz, power_high_hz, power_units, coverage, reason
  input_signal=recorded, ap_removal_applied=False, lfp_filter_applied=False
  smoothing=none, normalization=none
records[]/signals/{vm,lfp}/moving/
  start_s, end_s, time_s, window_s, step_s, coverage, reasons, means and mean_delta
  Vm firing_rate and firing_rate_delta
records[]/signals/vm/ap_removal/
  parameters/, method, sampling_rate_hz
  peak_indices, onset_indices, recovery_indices
  removal_windows, merged_windows               # half-open native sample indices
  flags, flagged_spikes, window_convention
display_settings/figure_layouts/               # popup and batch figure geometry
groups[]/
  unit_type, mouse_count, contributing_units, contributing_mice
  units[]/{trial_id,trial_label}                 # LFP only; unit_type=trial
  power_normalization=none, comparison_power_statistics, units[]/comparison_power_pair
  native_frequency_spacings_hz, power_series/{time_s,mean,sem,units,contributing_units,contributing_mice}
records[]/movement/
  approvals, events (including infusion-period detections), types/{event_type}/periods/{pre,post}/
  count, valid_duration_s, coverage, rate_hz, traces/{vm,lfp}/events, mean
movement_group_parameters/min_events_per_unit_period
movement_groups[]/                              # pooled-within-unit rates/traces, eligibility and included PRE/POST events
heatmaps/{recordings,groups}/                   # exact exported display grids
  frequency_edges_hz, frequency_hz, time_s, psd
  native_frequency_spacing_hz, frequency_bin_hz, frequency_bin_widths_hz
  units, normalization=none                    # mV²/Hz or µV²/Hz
```

Original intermediate schemas v1/v2/v3 are unchanged and remain readable.
V4 adds same-cell no-pulse follow-up links, source -60..0 s baseline statistics,
the original cam0 path, and HDF5 tracking readback verification. Use **Link
accepted follow-up** under Save / reopen to combine already accepted sessions
from one or two saved HDF5 revisions into a new numbered revision. The group
analysis preserves saved tracking/video and offers group-only pupil blink cleanup
in that viewer (see below), plus a later follow-up window
(default 0..60 s from that sweep's start). Its PRE/immediate POST/follow-up
plots and exports retain one neuron in N. Cache cleanup after publication
requires reachable matching original video and durable tracking; otherwise the
cache remains for later verification.

### Group pupil blink cleanup

In **QC > Tracking / video**, open the saved recording and use **Pupil blink
cleanup**. Enable it, adjust before/after padding (100/200 ms by default), and
Preview the result. Cyan dashed segments identify interpolation; the optional
gray trace shows the original pupil values. The interval table starts with saved
blink marks. Select a row to inspect it, edit its start/end WS seconds, or enable
the cyan trace selection and use Add selection for a missed blink. Uncheck Use
to disable an interval. Padding also applies to manual intervals.

**Apply** saves settings for this recording and source revision; **Reset** discards
unapplied edits. Restore saved blink marks/default padding is a separate draft
action. The maximum interpolation span defaults to 1 s, measured between the
valid samples on either side. Longer blinks, missing anchors, camera gaps, QC
exclusions and unavailable coverage remain gaps. Cleanup preserves original
files, all sample timestamps and the saved pre-infusion normalization.

**Movement-related analysis > Pupil dynamics** uses the same applied settings
when reloaded. Preview/Save exports the cleaned figure; **Export pupil samples
and blink settings** saves CSV plus JSON with original/cleaned values, flags,
intervals, settings and source identity. Other analysis categories are unaffected.

### Cocaine minus saline pupil size within each mouse

Open **Movement-related analysis > Pupil dynamics > Cocaine − Saline**. Choose
the cocaine and saline doses, then select one recording for each treatment in
each mouse's row. Dates, session IDs and source files identify the recordings;
multiple candidates require your selection. Uncheck Include to omit a pair.
Both recordings must have their own measured infusion onset. No video or
whisker/face QC approval is needed.

Click **Run cocaine − saline pupil comparison** inside this tab. Shared Run and
Save actions also use this comparison while its tab is selected. The default
1-second bins are aligned to each recording's first infusion onset and include
available PRE time. Each bin calculates cocaine's mean saved pupil z-score minus
saline's mean saved pupil z-score. Applied blink settings are used; baseline
normalization stays unchanged. Edit bin width or the default 80% minimum valid
coverage as needed. Partial boundary bins and bins crossing camera/QC gaps stay
unavailable; both treatments must be eligible for subtraction.

**Mouse preview** shows cocaine and saline above their difference. **Group preview**
shows mouse differences with the equally weighted mean ± SEM and contributing
mouse count per bin. Positive means higher standardized pupil size under cocaine.
Mouse group exclusions preserve individual results; cell/ramp exclusions do not
affect this behavioral comparison. SEM requires at least two mice in the bin.

Use **Export pupil comparison** to create a new numbered folder under
`Infusion_Group/Pupil_Comparison`, containing mouse/group CSVs and pairing/settings
JSON. The shared Save PNG + SVG figures checkbox controls batch figure export;
each popup can also save its displayed figure. Changed pairs, bin settings, blink
cleanup or relevant exclusions require rerunning this comparison. Source files
are preserved.

Neither missing PRE/POST ramps nor absent Vm in LFP-only sessions blocks this
analysis. Cell metadata/regions must be available for selected signals. The new
revision-selection check does not change the deferred source/cache matching bug.

Validation of the group extensions (2026-09-17): **340 tests passed**, six existing
warnings; compilation and launcher checks passed. Synthetic GUI previews and
PNG/SVG exports were inspected under `.validation_infusion_group_extensions_views_01`.
This validates calculations and interactions on synthetic data/test intermediates,
not the scientific results of a real experimental group. Raw data, previous outputs,
legacy runners and DLC workflows were not changed.

## Calculations

### Trim bad periods in infusion QC

1. Open the combined QC and click **Edit exclusions (optional)**.
2. Enter **Start** and **End** in absolute **WaveSurfer seconds**, or enable
   **Show draggable cyan selection on Vm** (on **LFP** for no-patch recordings)
   and drag the band/edges. Cyan is only
   a selection; it does not exclude data until added and applied.
3. Choose **Vm only** (default), **LFP only**, **Vm + LFP**, or **All aligned signals** and enter
   a reason. Click **Add interval**. For loss of the cell, click a trace at the
   loss time, then use **Exclude from cursor to recording end**. Disable the cyan
   selector first to seek with a Vm trace click; playback also moves the cursor.
4. Add multiple intervals as needed. Edit table values directly, or select a row,
   change the fields and choose **Update selected**. **Remove**, **Undo**, and
   **Reset all** are available. Full cell text is shown in tooltips.
5. Click **Apply exclusions and recompute affected baselines**, inspect the gaps
   and sample counts, then accept combined QC. Purple bands mean applied
   exclusions on the affected panels. The optional grey overlay shows excluded
   raw values, never values used for analysis. Video playback remains available,
   with current exclusion status beside the infusion label.

For LFP-only recordings, only **LFP only** (default) and **All aligned signals**
are offered; unavailable Vm has no trace, mask, sample count or intrinsic values.

All intervals are half-open `[start, end)` within `[0, number_of_WS_samples/fs)`.
Overlaps are combined independently for each signal. There is no deletion,
time compression, AVI cutting, frame renumbering, realignment, pulse removal, or
interpolation across excluded periods. Native arrays, clocks and tracking stay
unchanged. Analysis-ready values are NaN where unavailable; sample masks and
counts accompany them. A displacement crossing an excluded period is unavailable
even when no camera frame lies inside that period. Display lines are also broken
across between-sample exclusions without deleting otherwise valid samples.

**Vm only** leaves LFP, behavior and piezo normalization unchanged. **LFP only**
excludes just LFP, leaving Vm, behavior and piezo normalization unchanged. **Vm + LFP**
leaves behavior/piezo unchanged. **All aligned signals** also masks pupil,
whisker, face and Harp piezo and recalculates their affected baselines using
remaining finite samples before the **original first measured WS DO2 onset**:

```python
baseline_mean = np.mean(valid_pre_first_infusion_values)
baseline_std = np.std(valid_pre_first_infusion_values, ddof=0)
z_scores = (values - baseline_mean) / baseline_std
```

The same baseline normalizes post-infusion values. Excluding the first infusion
does not move the baseline anchor to a later pulse. Fewer than two valid baseline
samples or zero SD yields NaN z-scores and a warning; zero finite usable samples
is also reported and requires explicit confirmation. Characterization, Optopatch,
MSN resistance and the separate PRE/POST ramp results are unchanged. This update
does not introduce continuous Vm/firing-rate property calculations.

Closing new-session QC keeps applied exclusions and unapplied table edits in the
current window's draft and pauses the queue. **Continue queue** restores them.
Refinement that rebuilds tracking reapplies the saved WS intervals to the new
values and requires renewed QC; unapplied table edits are also retained. Drafts
are not saved until applied and accepted.

For existing results, use **Save / reopen → Reopen**, select the cell/session,
then **Edit exclusions** and **Apply**. Click **Review exclusions and save a NEW
version** and select the output root. This saves the **whole mouse** in the next
`run_NNN`, with all other cells/sessions retained and the prior file untouched.
It does not rerun DLC or alignment or replace an in-progress mouse dataset.
Closing this editor with unsaved changes asks whether to discard them.

Implementation: `infusion_trimming.py` (validation/masks/baselines),
`infusion_trim_editor.py` (table/selection), `InfusionQC` (plots/queue), and
`infusion_saved_qc.py` (isolated versioned editor).

### Characterization peak height and Optopatch typing

The per-cell characterization `peak_height_mV` (default −15 mV) is passed to
both F-I spike counting and AP-property detection. It does not change the
independent ramp peak floor/dV/dt settings. Rest/sag and resistance keep their
established selected-step / MSN-level definitions.

Step rheobase is the lowest positive current with APs also present at the next
25 pA level. An unconfirmed firing level is unavailable, never a fallback.
At rheobase, all detected APs across repeated sweeps contribute equally to
the mean amplitude and half-width when measurable. Amplitude is peak minus
threshold voltage; half-width is the linearly interpolated width at threshold
plus half amplitude. The threshold uses the existing smoothed 20 mV/ms convention.
Incomplete/nonfinite neighborhoods or missing crossings retain explicit reasons
and unavailable values, with separate amplitude/width counts. The resistance
review shows the characterization summary; HDF5 saves per-AP measurements under
`rheobase_AP_properties`, and intrinsic CSVs include means/counts. Older saved
characterization remains unchanged until rerun. PRE/POST ramp rheobase is separate.

Automatic Optopatch typing applies only to cells initially identified as `MSN`.
Explicit D1/D2/CIN/FSI/other assignments are preserved. The reviewer confirms
whether the recorded genotype is eligible positive, negative, or unknown;
arbitrary '+' characters are not treated as sufficient genotype evidence.

For each file separately, using its included sweeps and finite paired samples:

```python
light_on = optical_ttl_V > 1.0
light_off = optical_ttl_V < 1.0  # exactly 1 V is excluded from both states
delta_mV = mean(vm_mV[light_on]) - mean(vm_mV[light_off])
candidate = "D2" if delta_mV > 5.0 else "D1"
```

The 5 mV threshold is editable. With a confirmed eligible positive genotype,
all accepted valid files must agree; files are not pooled by duration. An
accepted file without finite ON/OFF samples, missing data, or an unknown genotype
makes the proposal unavailable. Negative genotype suggests `Undetermined MSN`.
Conflicting files require manual resolution. Final type is always explicitly
confirmed; overrides/unavailable evidence require a written reason. Missing
data never silently becomes D1. A file with all sweeps excluded does not vote.
Store per-file ON/OFF means/counts, delta, inclusion decisions, thresholds,
genotype eligibility, proposed/final type and override reasons.

Implementation: `infusion_intrinsic.characterization`, `classify_optopatch`,
`confirm_optopatch`. GUI queues/input helpers are in `infusion_batch.py`;
human-facing metadata/overview/type dialogs are in `infusion_reviews.py`.

### Protocol series, total and membrane resistance (2026-10-26)

Use **Intrinsic property analysis > Resistance analysis** in the group GUI.
In the infusion workflow, these measurements are calculated during the existing
characterization resistance QC and saved with accepted cells.

The recorded examples inject current for 500 ms, beginning at sweep time 0.5 s.
All new measurement timing is relative to injection onset:

| Measurement | Definition |
|---|---|
| Baseline voltage | Mean over the 500 ms immediately before injection |
| Series resistance, Rs | 1000 × (Vm at +1 ms − baseline Vm) / nominal step pA |
| Total resistance, Rt | 1000 × (mean Vm from +200 to +500 ms − baseline Vm) / nominal step pA |
| Membrane resistance, Rm | Rt − Rs |

All resistances are MOhm. The +500 ms endpoint is excluded, so the current-off
sample is never averaged. At the example timing, the total window is sweep time
0.7–1.0 s. The 1 ms value uses the native sample or linear interpolation between
its two finite neighboring samples. Missing current, invalid windows and rejected
sweeps yield NaN with a reason. Negative values remain visible with a QC warning.
Do not substitute the historical full-step estimate for the new membrane result.

MSN-family aggregation retains the nominal -200..-25 pA levels: average accepted
repeats within each level, then equally average available levels. Non-MSN uses
the first accepted selected-step sweep per recording and the existing -200 pA
fallback. The same accepted sweeps contribute to all three resistance metrics.

1. Load intermediate datasets, open Resistance analysis, and click **Load
   characterization recordings**. Repeated infusion sessions do not duplicate
   their shared characterization recordings; LFP-only sessions have no entries.
2. Choose the recordings/revisions to include. Review Date, Treatment and Dose.
   If multiple session conditions could apply, the condition remains blank until
   assigned. Set the Period for each separate characterization recording to PRE,
   POST, Following 1, or another explicit label. Filename order does not assign
   treatment timing. The default Characterization label pools selected repeats.
3. **Analyze / reuse saved resistance** calculates missing results and reuses
   compatible saved results. **Reanalyze from saved traces** forces recalculation.
   Baseline, series delay and total-window controls are editable in milliseconds;
   changes invalidate prior results. Saved sweep QC remains authoritative.
4. Preview individual recordings, native sweeps or groups. Select two groups, a
   measurement and independent/paired mode; **Add selected comparison** retains
   that contrast for export. Clear comparisons removes the retained contrasts.
5. **Export resistance results** saves a new intrinsic group run. **Save enriched
   intermediate revisions** instead creates new intermediate runs with the new
   calculations and recording assignments. Original files are never overwritten.

Each group averages repeated records within mouse/date/raw cell and then weights
cells equally. Conditions, doses, cell types, regions and periods stay separate;
DS is available alongside DMS/DLS. Group-only mouse/cell exclusions preserve the
individual results. Independent tests use two-sided Mann-Whitney U with no shared
cells; paired tests use complete matching cells and two-sided Wilcoxon. Minimum
sample size is two cells per side or two pairs. P-values are labelled unadjusted.
Report means, SEM (unavailable for N < 2), cell counts, mouse counts and reasons.

Intermediate storage is additive to supported v1–v4 files:

```text
cells/<raw_cell>/intrinsic_properties/resistance_analysis/
  method_version = resistance_v1
  parameters/{baseline_s,series_delay_s,total_start_s,total_end_s}
  input_signature, QC_decisions, units, current_denominator
  summary/{series_MOhm,total_MOhm,membrane_MOhm,counts,per_level,...}
  per_recording/<recording_id>/{series_MOhm,total_MOhm,membrane_MOhm,...}
  per_sweep_results/<recording__sweep>/
    series_MOhm, total_MOhm, membrane_MOhm, accepted, exclusion_reason, warning
    baseline_samples, total_samples, series_time_s, series_sample_indices
    baseline_mean_mV, series_voltage_mV, total_mean_mV, current_level_pA, measured_step_pA
  assignments/<recording_id>/{recording_date,treatment,dose_mg_kg,period}
```

Compatibility checks include method, timing, cell conventions, QC and native
signal digests. Intermediate summary CSVs add the three protocol metrics and
`resistance_recordings.csv`. The old `membrane_resistance_MOhm` column remains the
legacy estimate, also named explicitly as `legacy_full_step_resistance_MOhm`.
Group v13 outputs contain the `resistance` HDF5 branch, resistance_recordings,
resistance_sweeps, resistance_units, resistance_groups, resistance_comparisons
and resistance_pairs CSVs, plus selection and parameter JSON. Optional PNG/SVG
and native AI figures follow the existing preview, font and layout controls.

Programmatic entry points: `infusion_resistance.analyze_resistance` and
`ensure_resistance`; `infusion_group_resistance.discover_resistance_rows`,
`analyze_resistance_rows`, `compare_resistance_groups`, `save_resistance_results`
and `save_resistance_intermediates`. The new group workflow does not require
ramps, movement approval, external raw files or a video to analyze saved traces.

### Legacy full-step MSN resistance

Applies to `MSN`, `D1`, `D2`, and `Undetermined MSN`.

For each accepted complete sweep at −200, −175, −150, −125, −100, −75, −50 or
−25 pA:

```python
baseline_mean_mV = mean(vm_mV[500_ms_before_injection])
injection_mean_mV = mean(vm_mV[full_500_ms_injection])
resistance_MOhm = 1000 * (injection_mean_mV - baseline_mean_mV) / current_step_pA
```

The measured plateau-minus-holding current identifies its nominal 25 pA step,
with a ±5 pA assignment tolerance. The nominal level is the denominator; both the
measured amplitude and assigned level are stored. Repeated sweeps are averaged
**within each level first**, then those valid level means receive equal weight.
Missing/rejected levels are reported; available levels are used; no valid levels
means NaN. A pooled voltage/current fit or pooled sweep average is not substituted.
Non-MSN cells retain the selected-step method (including −200 pA fallback when the
requested step is absent). Resting Vm and sag retain their selected-step definitions.

Implementation: `infusion_intrinsic.membrane_resistance` and
`legacy_step_properties`. All new intrinsic calculations use the acquisition fs.

### Ramp rheobase

The first AP inside the selected ramp window is located using an AP peak
neighborhood and the first qualifying dV/dt threshold sample. Defaults are
20 mV/ms, a −15 mV peak floor, 10 mV prominence, 2 ms peak separation, and ±5 ms
neighborhoods. Savitzky–Golay smoothing is 11 points/polyorder 3 at 20 kHz,
approximately 0.55 ms at other rates. The saved voltage and current are the
**original measured samples at the threshold**, not the smoothed values or AP peak.
Native nA is converted to pA. Holding current is **not subtracted** from rheobase.

Pre and post means are separate, and separate from step `Rheobase_pA`. Means use
accepted valid sweeps; `valid_count` versus `expected_count=3` remains visible.
No valid AP produces NaN and a reason, not a fabricated high rheobase. QC can reject
sweeps or change their dV/dt threshold; artifacts still require human review.

Implementation: `infusion_intrinsic.first_ap` and `ramp_rheobase`.

### Alignment and z-scores

WaveSurfer sample 0 is time 0 for its behavior sweep. Actual fs comes from the
header. Channel 1 is Vm (mV), channel 2 is LFP (µV after unit-aware conversion),
channel 3 is Harp DO3 synchronization (V), and channel 4 is syringe DO2 (V).
All channel numbers here are human 1-based. Piezo is **not** a WaveSurfer channel.
In LFP-only mode channel 1 may be disabled, absent, or acquired but unused; no Vm
is stored or analyzed. Configured channel names (Cell/Vm, LFP, Harp/DO3,
Syringe/DO2) and `IsAIChannelActive` map required signals to acquired rows, so
disabling channel 1 does not shift LFP/TTL identities. The example's DAQ terminal
IDs are **0, 2, 19, 17**, not 0/1/2/3; these hardware IDs/device names are retained
in provenance, not confused with logical channel numbers. Unnamed full headers
use the confirmed configured order; a reduced header must explicitly name its
remaining signals. Each selected channel uses its own native units/calibration;
ambiguous/missing inputs or incompatible TTL units stop processing. Duration and
coverage use the common LFP/TTL sample count, never a dummy Vm array.

DO3 rising/falling pulses must be complete, ordered and nonoverlapping. Match
chronologically only after equal-count validation (at least three pairs). Fit
`ws_s = slope * session_elapsed_s + offset` robustly from rising edges with a
1 ms Huber scale. Both rising and falling residuals qualify each pair. Defaults:
at least 80% accepted, at least three accepted pairs, residuals ≤5 ms per accepted
pair, accepted-edge RMS ≤2 ms. Missing/extra/inconsistent pulses stop processing
instead of guessing correspondence. Tolerances are editable and saved.

Infusion onset/offset samples come from **measured WaveSurfer channel 4**.
Transformed DO2 CSV edges are an independent check; a discrepancy above 5 ms
requires an explicit QC acceptance note. Changing tolerances does not move the
measured infusion events. No `sounds.csv` or synthetic auditory events are used.

Camera-relative seconds are computed after subtracting the integer
`camera_timestamp_ns` origin. Robust camera→PC and DO3 PC→WS transformations are
composed. Native camera spacings and gaps remain irregular; there is no frame/FPS
replacement grid. Gap detection uses only camera hardware timestamps, with
intervals >1.5× the median flagged as potential missing acquisitions. Full decoded
video, timestamp and tracking counts must match before analysis.

Native Harp `harp_elapsed_s` and `voltage_v` are preserved. Harp elapsed time uses
the established shared session zero through the DO3 transform. **Limitation:**
DO3 CSV contains PC timestamps, not hardware Harp pulse timestamps; this is not
an independent hardware Harp→WS calibration. Camera→PC residuals include PC jitter
and transport latency. This uncertainty is stored and shown in QC.

If `PiezoTrace.csv` or `CameraPulses_cam0.csv` contains exact repeated rows,
the loader retains the first occurrence of each full row in memory and requires
the remaining timestamps to be strictly increasing. This handles replayed Harp
messages without modifying source CSVs, sorting samples or shifting clocks.
Conflicting values at the same time, other out-of-order rows and clock resets
still stop with the source filename and offending CSV lines. Video timestamp
rows are never deduplicated. The log/QC warning reports skipped rows; timing QC
records `source_count`, `count`, `removed_duplicate_count` and
`duplicate_csv_line_ranges` mapping each skipped range to its retained original
range. Repaired piezo samples carry `source_csv_line`. These additions are saved
in the existing HDF5 `piezo/gap_QC` and `video/cam0/gap_QC` branches; no schema
version change or reprocessing of previously saved intermediates is required.

Video and piezo retain different sample counts. Their `ws_sample_position` is a
floating-point correspondence, not resampled data. Samples outside WS coverage
retain original/raw values but receive unavailable sample positions and z-scores.

For pupil diameter, Whisker_1 displacement, face_2 displacement and Harp voltage:

```python
z_scores = (values - baseline_mean) / baseline_std
```

Both statistics come from finite, covered samples before the **first measured
WS DO2 onset**, with population SD (`ddof=0`). They normalize the entire trace,
including after infusion. Empty/constant baselines, pupil closure and movement
across camera gaps remain unavailable/NaN as appropriate. Vm and LFP are always
shown in physical units, never converted to behavior z-scores.

Implementation: `infusion_alignment.align_clocks` / `build_aligned_session` and
the shared `video_session.baseline_z`. `qc_video_result` is a display-only adapter;
it never overwrites native stored timestamps.

## Intermediate HDF5 structure

Output: `<output>/Infusion_Intermediate/MTH146/run_001/MTH146_infusion.h5`.
New datasets and reopened edits use `infusion_intermediate_v4`. V1 (no user
exclusions) and v2 (patched sessions with exclusions) remain readable without
changing their numerical values. V3 LFP-only and mixed patched/LFP datasets
also load directly, including in group analysis; they do not require conversion
or a new saved revision. Dataset and session validation accept LFP-only sessions
in both v3 and v4, while v1/v2 remain patched-only.
A sibling `session_summary.csv` lists **all**
sessions, recording type, optional raw cell ID, treatment/dose, region and
intrinsic status. `intrinsic_summary.csv` contains only patched-cell sessions;
it has headers but no rows for an all-LFP dataset. `complete.json` is published last.

```text
metadata/
  schema_version, created_utc, mouse_information, parameters, source_files
  mouse_information/recording_sheet_import/   # optional values + source/worksheet/Excel row
  cell_reviews/<raw_cell_id>/        # includes rejected cells and written reasons
  session_reviews/                  # pairing rows/status; no unfinished numerical drafts
  revision_source/                  # reopened edit: prior file, cell/session, edit UTC
cells/<raw_cell_id>/
  metadata/                         # initial/final type, peak height, regions, QC decisions
  characterization/recordings/<recording_id>/
    source, kind, clock_at_run_start
    sweeps/<sweep_id>/
      sampling_rate_hz, vm_mV, current_pA, injection_window_s
      acquisition_timestamp, window_source, provenance
  optopatch/recordings/<recording_id>/sweeps/<sweep_id>/
    sampling_rate_hz, vm_mV, optical_stimulation/voltage_V, provenance
  optopatch/QC_decisions/
  optopatch/classification/
    initial_type, genotype, genotype_eligibility, delta_threshold_mV, ttl_threshold_V
    per_recording/<recording_id>/    # ON/OFF means/counts, delta, validity, proposal
    status, proposed_type, final_type, override, review_reason, human_confirmed
  optopatch/skip_reason
  intrinsic_properties/
    characterization/
      step_rheobase/Rheobase_pA, resting_Vm, sag, AP_properties, F_I_curve
      parameters/peak_height_mV
    membrane_resistance/
      mean_MOhm, method, current_levels_pA, resistance_by_level_MOhm
      valid_level_count, expected_level_count, missing_levels_pA
      accepted_sweep_count, rejected_sweep_count, outside_range_sweep_count
      per_sweep_results/<recording__sweep>/
        current_level_pA, measured_step_pA, resistance_MOhm
        baseline_samples, injection_samples, baseline_mean_mV, injection_mean_mV
        accepted, exclusion_reason, QC_decision
      QC_decisions
    ramp_by_session/<session_id>/{pre,post}/
      mean_pA, valid_count, expected_count, method
  sessions/<acquisition_date_time>/
    metadata/                       # recording_mode=vm_lfp, treatment, dose, date, region, source pairing
    wavesurfer/
      sampling_rate_hz, acquisition_timestamp, provenance
      vm_mV, lfp_uV, do3_sync_V, do2_syringe_V
    alignment/
      parameters, clock_transforms, DO3_matches, DO2_validation
      coverage/{video,piezo}, QC_status, limitation
    video/cam0/
      source_paths, source_identity, local_identity, recording_info
      frames/{frame_index, camera_timestamp_ns, host_elapsed_s}
      metrics/
        frame_index, camera_timestamp_ns, host_elapsed_s
        ws_time_s, ws_sample_position, in_ws_coverage
        pupil_px, whisker_px, face_px, pupil_z, whisker_z, face_z
        eye_closed, acquisition_gap_before, infusion_on
      tracking/                     # numeric columns + DLC MultiIndex metadata
      tracking_provenance, baseline_statistics, pupil_settings, gap_QC
    piezo/
      source                        # Harp PiezoTrace.csv
      samples/
        harp_elapsed_s, voltage_v, ws_time_s, ws_sample_position
        in_ws_coverage, piezo_z, infusion_on
      baseline_statistics, gap_QC
    infusions/
      measured_WS/{onset_samples, offset_samples, onset_s, offset_s, width_s}
      original_DO2_CSV_events
    qc_exclusions/                  # present after applying the trimmer, even after reset
      intervals/                    # ordered {start_s, end_s, scope, reason} records
      clock, bounds, duration_s, revision, applied_utc, review_status
    analysis_data/                  # analysis-ready, native-sized; NaN for excluded values
      wavesurfer/{vm_mV, lfp_uV}
      video_metrics/                # aligned frame DataFrame, masked px/z, clocks retained
      piezo_samples/                # native Harp DataFrame, masked voltage/z, clocks retained
      included_masks/{vm, lfp, pupil, whisker, face, piezo}
      sample_counts/<signal>/       # total, included, user_excluded, outside_ws, finite_usable
      baseline_statistics/{pupil, whisker, face, piezo}
      warnings
    ramps/{pre,post}/
      mean_pA, valid_count, expected_count, method
      sweeps/<recording__sweep>/
        sampling_rate_hz, vm_mV, current_pA, injection_window_s, provenance
        threshold_sample, threshold_time_s, threshold_vm_mV, rheobase_pA
        peak_sample, peak_vm_mV, dvdt_threshold_mV_ms, smoothing_samples
        accepted, exclusion_reason, QC_decision
lfp_sessions/<session_id>/           # same mouse, but NOT attached to a cell
  metadata/
    recording_mode=lfp_only, intrinsic_status=not_applicable_no_patch
    lfp_region, treatment, dose_mg_kg, recording_date, source_recording_id
    source_pairing                  # no biological raw_cell_id; source filename retained
  wavesurfer/
    recording_mode=lfp_only, sampling_rate_hz, acquisition_timestamp
    lfp_uV, do3_sync_V, do2_syringe_V  # no vm_mV
    provenance/channel_map/         # configured channel/name, terminal/device, active row, units/scale/factor
  alignment/, video/cam0/, piezo/, infusions/  # same native/WS-aligned structure as above
  qc_exclusions/                    # optional; scopes lfp or all
  analysis_data/                    # optional; present after applying exclusions
    wavesurfer/lfp_uV
    video_metrics/, piezo_samples/, baseline_statistics/, warnings
    included_masks/{lfp, pupil, whisker, face, piezo}
    sample_counts/<available_signal>/
  # No characterization, Optopatch, ramps, intrinsic_properties or fake cell type.
```

Numeric arrays use HDF5 compression; integer camera nanoseconds stay int64.
DataFrame groups also contain their original `index`; column names/types are
described in attributes. DLC values are numeric `column_NNN` arrays with explicit
three-level column metadata, not pickles. Videos are referenced, not embedded.

Raw/untrimmed fields (`wavesurfer`, `video/cam0/metrics`, `piezo/samples`) remain
available for provenance, not exclusion-aware analysis. Read with the new loader
and use **`analysis_view`** for downstream calculations:

```python
from sippylab_analysis.infusion_dataset import load_dataset, iter_sessions
from sippylab_analysis.infusion_trimming import analysis_view

dataset = load_dataset(path)
for raw_cell_id, session_id, session in iter_sessions(dataset):
    # raw_cell_id is None for an unpatched LFP session, never a made-up cell number.
    usable = analysis_view(session)  # v1/v2/v3-compatible; uses reviewed masks
    lfp_uV = usable['wavesurfer']['lfp_uV']
    if 'vm_mV' in usable['wavesurfer']:
        vm_mV = usable['wavesurfer']['vm_mV']  # patched sessions only
    piezo = usable['piezo_samples']
    metrics = usable['video_metrics']
```

`included_masks` encode coverage and user exclusions (including crossing
displacements), not all signal-level validity. Existing blink/invalid-tracking
NaNs remain NaN; use finite values for statistics. The loader/save validator checks
review state, masks, native clocks, masked values, counts and baseline provenance.
Do not load this schema through the older intermediate-format reader.

The earlier review/classification fields were additive to v1. Trimming is the
v2 change; independent no-patch LFP sessions are the v3 change. Untouched legacy
sessions keep their original numerical results. The
previous intermediate format remains a separate pipeline.

## Verification performed

AP review and physical-power revision validated 2026-09-22: 262 tests passed
against the exact staged code, with two unavailable local-example checks skipped.
Compilation and the GUI launcher check passed. AP removal, delta-power plots,
physical LFP heatmaps and frequency captions were inspected; 27 PNG/SVG figure
pairs were exported. Tests cover per-recording AP persistence and invalidation,
upstroke/threshold recovery, duplicate detections, finite-run boundaries, shared
firing-rate detections, known sinusoid power, and display-bin/native-spacing labels.

Vm/LFP power-units correction (2026-09-22): 251 tests passed against an isolated
copy of the staged code; two local-example checks skipped. Compilation and launcher
checks passed, and 27 PNG/SVG figure pairs exported. Vm power remains physical
with constant/missing PRE references; LFP alone is normalized. GUI displays,
exported units and settings migration were checked.

Power z-score controls and trace viewers (2026-09-21): 313 distinct tests passed
against an isolated copy of the staged infusion code and shared dependencies;
four environment/example-dependent checks skipped. Compilation/import/launcher
checks passed. Seven-tab GUI screenshots and 27 exported PNG/SVG figure pairs
were reviewed. Tests cover baseline coverage/constant references, per-frequency
and band normalization, independent ranges, display binning, unit weighting,
settings persistence and native ramp/AP-removal previews. The existing AP removal
algorithm is reused unchanged. Validation outputs remain local and ignored.

Optional ramps and group analysis (2026-09-16): **306 tests passed**, six existing
warnings; compilation and launcher/CLI checks passed. Synthetic tests cover all ramp
combinations, full no-ramp acceptance/save/reopen, known Vm shifts, 2/8 Hz PSD and
physical power units, native rates, exclusions, variable pulses, cell/mouse
weighting, duplicate revisions, cancellation and Qt background load/analyze/save.
Rendered synthetic previews are in `.validation_infusion_group_views_02`. Real
saved group intermediates were not supplied in the example directory; validate
your selection with the GUI before interpreting experimental group results.

DLC iteration-safety update (2026-09-16): **272 tests passed**, six existing
warnings. Failure/cancellation tests preserve prior iterations/live config;
partial runs are skipped on retry. Actual DLC YAML/label merging was checked in
a fresh subprocess with synthetic model operations. Real 594-row label merging
was verified using workspace-only copies; source labels/config stayed unchanged.
No real model training was launched. The next confirmed real run selects 28.

No-patch LFP recording update (2026-09-16): **238 tests passed**, with the same six
existing warnings. The 36 new tests cover inactive/absent/unused Vm inputs,
recorded names versus nonsequential DAQ terminals, units/calibration, missing-input
errors, native alignment without Vm, LFP/all exclusions, empty-cell and mixed
datasets, v1/v2 compatibility, versioned edits, GUI pairing/queue pause-resume,
and adding either recording type without resetting existing work. Compilation
and launcher checks passed. Synthetic Qt previews were inspected under
`.validation_infusion_lfp_views_01`.

The real `MTH146_4_0042.h5` header/calibration was checked read-only: logical
Cell/LFP/Harp/Syringe map to terminals 0/2/19/17. Disabled/absent-Vm acquisition
files were tested synthetically; no real no-patch recording was supplied for
validation. No experimental datasets or sources were changed, and no DLC
inference, label extraction or training was launched.

LFP-only scope update (2026-09-16): **202 tests passed**, with six existing
warnings. Tests cover keeping Vm/behavior/piezo unchanged, LFP-only QC shading,
dropdown restoration, and HDF5 round-trip of the saved scope.

Trimming update (2026-09-15): **199 tests passed**, with six existing library/
version/deprecation warnings. Compilation and `run_gui.py --check-launcher`
passed. Synthetic tests cover native-time interval masks,
all scopes, overlap/boundaries/tail, baseline loss/constant SD, crossing-frame
displacements, undo/reset, draft pause/resume, refinement reapplication,
publication guards and isolated v1→v2 whole-mouse versioned saves. Read-only
`tests/infusion_trimming_smoke.py` verified the full 72,008-frame existing Cocaine
tracking and rendered `.validation_infusion_trim_views_01`. Demonstration
exclusions in those PNGs are **not scientific QC decisions**; no numerical
experimental dataset was saved, and no DLC job or source modification occurred.

Multi-cell update (2026-09-15): 175 tests passed in `ephys_behavior_analysis`
(six existing-library/version/deprecation warnings); compilation and
`run_gui.py --check-launcher` passed. New coverage includes shuffled/duplicate/
overlapping selections, screenshot metadata regression, rejection/pause/retry,
late cancellation results, explicit pairing/LFP validation, separate ramp and
alignment queues, two-cell HDF5 save/reopen, Optopatch edge cases, and per-cell
peak-height independence. The older preview test now waits for its visible
dialog instead of assuming a fixed 100 ms opening time; old runners are unchanged.

`tests/infusion_batch_smoke.py` reads the MTH146 workbook and cell-3/cell-4 files
without writing sources or accepting QC. Reviewed screenshots of the row import,
cell roster/continuous trace/resistance, Optopatch review, and pairing table are
in `.validation_infusion_batch_views_04`. No DLC inference/refinement/training
was run for this update. Actual review/acceptance of the experimental cells
remains a human decision.

Synthetic tests cover level weighting/rejections, full 500 ms windows, varying
sample rates, threshold-sample current, pulse mismatch failures, Huber fitting,
WS coverage, pre-infusion baselines, HDF5 round-trip/native dtypes, versioning,
QC acceptance guards, and the seven-panel Qt layout/playheads.

Real examples were read without changing acquisitions, labels or models:

| Example | MSN resistance | Pre ramp | Post ramp | DO3 accepted-edge RMS |
|---|---:|---:|---:|---:|
| MTH146 raw cell 3, Saline | 107.567 MΩ (8/8 levels) | 400.527 pA (3/3) | 337.501 pA (3/3) | 0.561 ms (38/38 pairs) |
| MTH146 raw cell 4, Cocaine10 | 49.097 MΩ (8/8 levels) | 520.460 pA (2/3) | 506.535 pA (3/3) | 0.879 ms (37/37 pairs) |

These are automatic candidates, **not human-approved intrinsic results**.
Cell-4 pre sweep 0039 has maximum ramp dV/dt about 7.16 mV/ms; no qualifying AP
at the default 20 mV/ms, so it is unavailable. Post-ramp waveforms still need human
artifact review. Both example DO2 checks are below 1 ms.

The full Cocaine cam0 AVI decoded 72,008 frames, matching timestamps and existing
cleaned DLC output. Hardware camera-gap estimate was zero, despite 72,004 camera
pulses; those pulse-count differences do not identify dropped frames. Native piezo
has three timing gaps. Seven-panel real QC and resistance QC were rendered under
`.validation_infusion_real/`. No new inference, label extraction or training ran.

Full suite: 129 tests passed (five pre-existing deprecation warnings).

Use `python -m pytest` for tests and
`python tests/infusion_example_smoke.py --render-qc` for the explicit read-only
example check. Run within the activated
analysis environment. The smoke script sets up the same Windows native-library
initialization as the launcher. GUI-driven human choices, actual refinement and
fresh full-recording inference remain interactive workflows, not automatically
approved by these tests.
