# -*- coding: utf-8 -*-
"""
analysis_helpers.py

Math, stats, and data-wrangling helpers for the Go/NoGo cell-level pipeline.
No matplotlib calls here — keep this module pure data/numerics so it can be
reused and unit-tested independently of any figure code.
"""
import ast
import hashlib
import json
import os
import re
import textwrap
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, sem

from sippylab_analysis.ephys_processing import find_ap_peaks


# =========================================================
# RECORDING METADATA CATALOG
# =========================================================
BRAIN_REGION_PAIR_SCHEMA = 'whole_lfp_pair_v2'


def recording_region_output_folders(base_dir, analysis_name, whole_region,
                                    lfp_regions=()):
    """Return output roots ordered as recording type, then brain region.

    Example: ``<date>/Chords_Passive_Analysis/Whole_cell/DMS`` and
    ``<date>/Chords_Passive_Analysis/LFP/RSC``.
    """
    root = os.path.join(str(base_dir), str(analysis_name))

    def _tag(region):
        return str(region).strip().replace(' ', '_')

    whole_folder = os.path.join(root, 'Whole_cell', _tag(whole_region))
    lfp_folders = {
        region: os.path.join(root, 'LFP', _tag(region))
        for region in lfp_regions
    }
    return whole_folder, lfp_folders


def canonical_brain_region(value):
    """Return a cleaned canonical brain-region label.

    The lab uses ``RSP`` and ``RSC`` for the same retrosplenial region.  Both
    therefore normalize to ``RSC`` everywhere (metadata, prompts, paths, and
    grouping).  Other labels retain their spelling after whitespace cleanup.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    label = re.sub(r'\s+', ' ', str(value)).strip()
    if not label:
        return None
    if label.upper() in {'RSP', 'RSC'}:
        return 'RSC'
    return label


def make_brain_region_pair(whole_region, lfp_region=None):
    """Return the version-2 ordered ``[Whole cell, LFP]`` region pair.

    The Whole-cell entry is required.  A missing LFP region is represented by
    ``None`` and becomes an empty string during the existing H5 string-array
    serialization.  Both positions use :func:`canonical_brain_region`, so RSP
    and RSC are always stored as RSC.
    """
    whole = canonical_brain_region(whole_region)
    lfp = canonical_brain_region(lfp_region)
    if whole is None:
        raise ValueError('Whole-cell brain region is required')
    return [whole, lfp]


def _brain_region_values(value):
    """Decode one scalar/array H5 Brain_Region value without assigning meaning."""
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        values = list(value)
    else:
        values = [value]
    out = []
    for item in values:
        if isinstance(item, bytes):
            item = item.decode('utf-8')
        # Some legacy H5/DataFrame round-trips stored an ordered region pair as
        # its Python string representation (for example
        # ``"['DMS', 'RSP']"``). Decode only list/tuple literals; ordinary
        # scalar region labels remain untouched.
        if isinstance(item, str):
            serialized = item.strip()
            if (len(serialized) >= 2
                    and serialized[0] in '[('
                    and serialized[-1] in '])'):
                try:
                    decoded = ast.literal_eval(serialized)
                except (SyntaxError, ValueError):
                    decoded = None
                if isinstance(decoded, (list, tuple)):
                    out.extend(_brain_region_values(decoded))
                    continue
        if isinstance(item, (list, tuple, np.ndarray)):
            nested = _brain_region_values(item)
            out.extend(nested)
            continue
        if item is None or (isinstance(item, (float, np.floating))
                            and np.isnan(item)):
            out.append(None)
            continue
        text = str(item).strip()
        out.append(None if text.lower() in {'', 'nan', 'none', 'null'}
                   else canonical_brain_region(text))
    return out


def parse_brain_region_pair(value, schema=BRAIN_REGION_PAIR_SCHEMA):
    """Parse one versioned fixed pair into ``(whole_region, lfp_region)``.

    Versioned rows are deliberately strict: they must decode to exactly two
    positions and position 0 must be nonblank.  This prevents a new pair from
    ever being interpreted by one of the historical global-list rules.
    """
    if isinstance(schema, bytes):
        schema = schema.decode('utf-8')
    if str(schema).strip() != BRAIN_REGION_PAIR_SCHEMA:
        raise ValueError(f'unsupported Brain_Region_Schema {schema!r}')
    values = _brain_region_values(value)
    if len(values) != 2:
        raise ValueError(
            f'{BRAIN_REGION_PAIR_SCHEMA} requires exactly two Brain_Region '
            f'positions, got {values!r}')
    whole, lfp = values
    if whole is None:
        raise ValueError('versioned Brain_Region pair has no Whole-cell region')
    return whole, lfp


def update_retained_lfp_region(dataset, cell_id, lfp_region):
    """Apply an edited LFP region to prior retained rows for one cell.

    ``run_intermediate_structure.py`` caches one LFP region per accepted cell.
    The GUI may correct that cached value on a later sweep, so previously
    appended rows that already retained LFP must be updated too.  Rows without
    LFP (Characterization, Optopatch, or explicitly excluded LFP) keep a blank
    second position.

    Returns the canonical region and the number of prior rows changed.
    """
    region = canonical_brain_region(lfp_region)
    if region is None:
        raise ValueError('LFP brain region is required')

    cells = dataset.get('Cell_counter', [])
    pairs = dataset.get('Brain_Region', [])
    schemas = dataset.get('Brain_Region_Schema', [])
    changed = 0
    for index, stored_cell in enumerate(cells):
        try:
            same_cell = int(float(stored_cell)) == int(float(cell_id))
        except (TypeError, ValueError):
            same_cell = str(stored_cell).strip() == str(cell_id).strip()
        if not same_cell or index >= len(pairs):
            continue

        schema = (schemas[index] if index < len(schemas)
                  else BRAIN_REGION_PAIR_SCHEMA)
        if isinstance(schema, bytes):
            schema = schema.decode('utf-8')
        if str(schema).strip() != BRAIN_REGION_PAIR_SCHEMA:
            continue

        whole, old_lfp = parse_brain_region_pair(pairs[index], schema)
        if old_lfp is None:
            continue
        pairs[index] = make_brain_region_pair(whole, region)
        changed += 1
    return region, changed


def normalize_recording_type(value, *, allow_missing=True):
    """Normalize an Information/Notes value to ``Whole cell`` or ``LFP``."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        if allow_missing:
            return None
        raise ValueError('recording type is missing')
    raw = re.sub(r'[\s_-]+', ' ', str(value)).strip().lower()
    if not raw:
        if allow_missing:
            return None
        raise ValueError('recording type is missing')
    if raw in {'whole cell', 'wholecell', 'patch', 'patch clamp',
               'whole cell patch', 'whole cell recording'}:
        return 'Whole cell'
    if raw in {'lfp', 'local field potential', 'local field potentials'}:
        return 'LFP'
    raise ValueError(
        f"unsupported Notes recording type {value!r}; use 'Whole cell' or 'LFP'")


def parse_cell_id_spec(value):
    """Parse an optional Information/Cells value into sorted integer IDs.

    Examples: ``'1-3, 5' -> (1, 2, 3, 5)`` and ``5 -> (5,)``.  Blank/missing
    means all cells and is returned as ``None``.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (list, tuple, set, np.ndarray)):
        merged = set()
        saw_all = False
        for item in value:
            parsed = parse_cell_id_spec(item)
            if parsed is None:
                saw_all = True
            else:
                merged.update(parsed)
        return None if saw_all and not merged else tuple(sorted(merged))
    if isinstance(value, (int, np.integer)):
        return (int(value),)
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and float(value).is_integer():
            return (int(value),)
        raise ValueError(f'Cells value must contain integer IDs, got {value!r}')

    text = str(value).strip()
    if not text or text.lower() in {'nan', 'none', 'all'}:
        return None
    text = text.replace('\u2013', '-').replace('\u2014', '-')
    ids = set()
    for token in re.split(r'[,;]', text):
        token = token.strip()
        if not token:
            continue
        range_match = re.fullmatch(r'(\d+)\s*-\s*(\d+)', token)
        if range_match:
            start, stop = map(int, range_match.groups())
            if stop < start:
                raise ValueError(f'descending Cells range is not allowed: {token!r}')
            ids.update(range(start, stop + 1))
            continue
        single_match = re.fullmatch(r'(\d+)(?:\.0+)?', token)
        if single_match:
            ids.add(int(single_match.group(1)))
            continue
        raise ValueError(
            f"invalid Cells token {token!r}; expected e.g. '1-3, 5'")
    return tuple(sorted(ids)) if ids else None


def recording_catalog_from_info(info_df, mouse_id=None):
    """Normalize an Excel ``Information`` DataFrame into one row/recording."""
    columns = ['Mouse_ID', 'Brain_Region', 'Original_Brain_Region',
               'Recording_Type', 'Cells', 'Cells_Raw', 'Info_Row', 'Legacy']
    if info_df is None or 'Brain Region' not in info_df.columns:
        return pd.DataFrame(columns=columns)
    rows = []
    for idx, row in info_df.iterrows():
        raw_region = row.get('Brain Region')
        region = canonical_brain_region(raw_region)
        if region is None:
            continue
        raw_notes = row.get('Notes') if 'Notes' in info_df.columns else None
        try:
            recording_type = normalize_recording_type(raw_notes)
        except ValueError as exc:
            raise ValueError(f'Information row {idx + 2}: {exc}') from exc
        raw_cells = row.get('Cells') if 'Cells' in info_df.columns else None
        try:
            cells = parse_cell_id_spec(raw_cells)
        except ValueError as exc:
            raise ValueError(f'Information row {idx + 2}: {exc}') from exc
        rows.append({
            'Mouse_ID': mouse_id,
            'Brain_Region': region,
            'Original_Brain_Region': str(raw_region).strip(),
            'Recording_Type': recording_type,
            'Cells': cells,
            'Cells_Raw': None if pd.isna(raw_cells) else str(raw_cells),
            'Info_Row': int(idx) + 2,  # Excel header is row 1
            'Legacy': False,
        })
    return pd.DataFrame(rows, columns=columns)


def recording_catalog_to_json(info_df, mouse_id=None):
    """Serialize the normalized recording catalog for row-aligned H5 storage."""
    catalog = recording_catalog_from_info(info_df, mouse_id=mouse_id)
    records = []
    for rec in catalog.to_dict('records'):
        cells = rec.get('Cells')
        rec['Cells'] = list(cells) if cells is not None else None
        records.append(rec)
    return json.dumps(records, ensure_ascii=False, separators=(',', ':'))


def _catalog_json_values(series):
    """Yield unique nonblank JSON strings from an H5-loaded column."""
    seen = set()
    for value in series:
        values = value if isinstance(value, (list, tuple, np.ndarray)) else [value]
        for item in values:
            if isinstance(item, bytes):
                item = item.decode('utf-8')
            if not isinstance(item, str) or not item.strip() or item in seen:
                continue
            seen.add(item)
            yield item


def recording_catalog_from_master(master_df):
    """Recover the per-mouse catalog from new or legacy analysis metadata."""
    columns = ['Mouse_ID', 'Brain_Region', 'Original_Brain_Region',
               'Recording_Type', 'Cells', 'Cells_Raw', 'Info_Row', 'Legacy']
    if master_df is None or master_df.empty or 'Mouse_ID' not in master_df.columns:
        return pd.DataFrame(columns=columns)
    rows = []
    for mouse, mouse_df in master_df.groupby(master_df['Mouse_ID'].astype(str)):
        parsed_new = False
        if 'Recording_Info_JSON' in mouse_df.columns:
            for raw_json in _catalog_json_values(mouse_df['Recording_Info_JSON']):
                try:
                    records = json.loads(raw_json)
                except (TypeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f'{mouse}: invalid Recording_Info_JSON: {exc}') from exc
                for rec in records:
                    region = canonical_brain_region(rec.get('Brain_Region'))
                    if region is None:
                        continue
                    cells = parse_cell_id_spec(rec.get('Cells'))
                    rows.append({
                        'Mouse_ID': str(mouse),
                        'Brain_Region': region,
                        'Original_Brain_Region': rec.get(
                            'Original_Brain_Region', rec.get('Brain_Region')),
                        'Recording_Type': normalize_recording_type(
                            rec.get('Recording_Type')),
                        'Cells': cells,
                        'Cells_Raw': rec.get('Cells_Raw'),
                        'Info_Row': rec.get('Info_Row'),
                        'Legacy': False,
                    })
                    parsed_new = True
        if parsed_new:
            continue

        # Backward compatibility: old H5 files stored only one or more region
        # strings. Recording type must be selected manually and blank Cells means
        # every Cell_counter for this mouse.
        if 'Brain_Region' not in mouse_df.columns:
            continue
        legacy_regions = []
        for value in mouse_df['Brain_Region']:
            vals = value if isinstance(value, (list, tuple, np.ndarray)) else [value]
            for raw in vals:
                region = canonical_brain_region(raw)
                if region is not None:
                    legacy_regions.append((region, str(raw).strip()))
        for region, raw in dict.fromkeys(legacy_regions):
            rows.append({
                'Mouse_ID': str(mouse), 'Brain_Region': region,
                'Original_Brain_Region': raw, 'Recording_Type': None,
                'Cells': None, 'Cells_Raw': None, 'Info_Row': None,
                'Legacy': True,
            })
    catalog = pd.DataFrame(rows, columns=columns)
    if catalog.empty:
        return catalog

    # A cell may legitimately be recorded simultaneously as Whole cell in one
    # region and LFP in another. Conflicts are only invalid within the SAME
    # recording type.
    explicit = catalog[catalog['Cells'].notna() & catalog['Recording_Type'].notna()]
    assignments = {}
    for _, rec in explicit.iterrows():
        for cell in rec['Cells']:
            key = (rec['Mouse_ID'], rec['Recording_Type'], int(cell))
            previous = assignments.setdefault(key, rec['Brain_Region'])
            if previous != rec['Brain_Region']:
                raise ValueError(
                    f"{rec['Mouse_ID']} cell {cell} is assigned to both {previous} "
                    f"and {rec['Brain_Region']} for {rec['Recording_Type']}")
    return catalog.drop_duplicates(
        subset=['Mouse_ID', 'Brain_Region', 'Recording_Type', 'Cells_Raw', 'Legacy']
    ).reset_index(drop=True)


def available_recording_types(catalog, brain_region):
    """Return Step-3 recording choices for one canonical region."""
    region = canonical_brain_region(brain_region)
    subset = catalog[catalog['Brain_Region'] == region]
    known = [x for x in ('Whole cell', 'LFP')
             if x in set(subset['Recording_Type'].dropna())]
    if subset['Recording_Type'].isna().any():
        return ['Whole cell', 'LFP']
    return known


def filter_master_by_recording(master_df, catalog, brain_region, recording_type):
    """Filter sweep rows using the selected region/type and optional Cells map.

    Returns ``(filtered_df, report_df)``. Legacy catalog rows (missing Notes)
    match the manually selected recording type. Blank Cells includes all cells.
    """
    region = canonical_brain_region(brain_region)
    rec_type = normalize_recording_type(recording_type, allow_missing=False)
    selected_parts, reports = [], []
    for mouse, mouse_df in master_df.groupby(master_df['Mouse_ID'].astype(str)):
        cat = catalog[(catalog['Mouse_ID'].astype(str) == str(mouse)) &
                      (catalog['Brain_Region'] == region)]
        cat = cat[(cat['Recording_Type'] == rec_type) |
                  cat['Recording_Type'].isna()]
        if cat.empty:
            continue
        explicit_sets = [set(cells) for cells in cat['Cells'] if cells is not None]
        # Any blank matching Cells entry means this region/type applies to every
        # recording for that mouse. Only narrow when ALL matching rows are
        # explicit.
        allowed = (None if cat['Cells'].isna().any() or not explicit_sets
                   else set().union(*explicit_sets))
        part = mouse_df.copy()
        if allowed is not None and 'Cell_counter' in part.columns:
            numeric = pd.to_numeric(part['Cell_counter'], errors='coerce')
            part = part[numeric.isin(allowed)].copy()
        if part.empty:
            reports.append({'Mouse_ID': str(mouse), 'Brain_Region': region,
                            'Recording_Type': rec_type, 'Cells': allowed,
                            'Rows': 0, 'Status': 'no matching cell rows'})
            continue
        part['Selected_Brain_Region'] = region
        part['Recording_Type'] = rec_type
        selected_parts.append(part)
        reports.append({'Mouse_ID': str(mouse), 'Brain_Region': region,
                        'Recording_Type': rec_type,
                        'Cells': sorted(allowed) if allowed is not None else 'ALL',
                        'Rows': len(part), 'Status': 'included'})
    filtered = (pd.concat(selected_parts, ignore_index=True)
                if selected_parts else master_df.iloc[0:0].copy())
    return filtered, pd.DataFrame(reports)


def recording_region_map_from_master(master_df):
    """Resolve one Whole-cell/LFP region mapping per mouse and stored cell ID.

    Metadata precedence is deterministic and backward compatible:

    1. versioned ``Brain_Region_Schema == whole_lfp_pair_v2`` rows;
    2. the current-generation ``Recording_Info_JSON`` catalog;
    3. the original scalar/ordered ``Brain_Region`` convention.

    New versioned mappings are never parsed with legacy rules.  Nonblank
    disagreements between available sources raise instead of silently assigning
    a recording to the wrong region.  Returns columns ``Mouse_ID``,
    ``Cell_counter``, ``Whole_Cell_Brain_Region``, ``LFP_Brain_Region`` and
    ``Metadata_Source``.
    """
    columns = ['Mouse_ID', 'Cell_counter', 'Whole_Cell_Brain_Region',
               'LFP_Brain_Region', 'Metadata_Source']
    if (master_df is None or master_df.empty or
            not {'Mouse_ID', 'Cell_counter'}.issubset(master_df.columns)):
        return pd.DataFrame(columns=columns)

    def _schema_value(value):
        if isinstance(value, bytes):
            value = value.decode('utf-8')
        if value is None or (isinstance(value, (float, np.floating))
                             and np.isnan(value)):
            return None
        text = str(value).strip()
        return text or None

    def _one_region(candidates, mouse, cell, signal, source):
        regions = sorted({canonical_brain_region(x) for x in candidates
                          if canonical_brain_region(x) is not None})
        if len(regions) > 1:
            raise ValueError(
                f'{mouse} cell {cell}: conflicting {signal} brain regions in '
                f'{source}: {regions}')
        return regions[0] if regions else None

    # Parse the old JSON catalog once; it is repeated on many sweep rows.
    catalog = recording_catalog_from_master(master_df)
    rows = []
    cell_rows = master_df.dropna(
        subset=['Mouse_ID', 'Cell_counter']).copy()
    cell_rows['_Cell_ID_numeric'] = pd.to_numeric(
        cell_rows['Cell_counter'], errors='coerce')
    cell_rows = cell_rows.dropna(subset=['_Cell_ID_numeric'])

    for (mouse, cell_num), group in cell_rows.groupby(
            [cell_rows['Mouse_ID'].astype(str), '_Cell_ID_numeric'], sort=False):
        cell = int(cell_num)
        v2_whole, v2_lfp = [], []
        legacy_whole, legacy_lfp = [], []

        for _, rec in group.iterrows():
            schema = (_schema_value(rec.get('Brain_Region_Schema'))
                      if 'Brain_Region_Schema' in group.columns else None)
            raw_region = rec.get('Brain_Region')
            if schema is not None:
                if schema != BRAIN_REGION_PAIR_SCHEMA:
                    raise ValueError(
                        f'{mouse} cell {cell}: unsupported Brain_Region_Schema '
                        f'{schema!r}')
                whole, lfp = parse_brain_region_pair(raw_region, schema=schema)
                v2_whole.append(whole)
                if lfp is not None:
                    v2_lfp.append(lfp)
                continue

            # Historical rows: Characterization/Optopatch held the Whole-cell
            # region as a scalar/singleton; behavior rows held the global ordered
            # [Whole cell, LFP] list when both were present.
            values = _brain_region_values(raw_region)
            if not values:
                continue
            sweep_type = str(rec.get('Sweep_type', '')).strip().lower()
            if values[0] is not None:
                legacy_whole.append(values[0])
            if sweep_type not in {'characterization', 'optopatch'} \
                    and len(values) > 1 and values[1] is not None:
                legacy_lfp.append(values[1])

        v2_pair = (
            _one_region(v2_whole, mouse, cell, 'Whole-cell', 'pair_v2'),
            _one_region(v2_lfp, mouse, cell, 'LFP', 'pair_v2'))
        legacy_pair = (
            _one_region(legacy_whole, mouse, cell, 'Whole-cell',
                        'legacy Brain_Region'),
            _one_region(legacy_lfp, mouse, cell, 'LFP',
                        'legacy Brain_Region'))

        cat = catalog[
            (catalog['Mouse_ID'].astype(str) == str(mouse)) &
            (~catalog['Legacy'].fillna(False).astype(bool))]

        def _catalog_region(recording_type):
            matches = []
            for _, item in cat.iterrows():
                item_type = item.get('Recording_Type')
                if item_type != recording_type:
                    continue
                cells = item.get('Cells')
                if cells is not None and cell not in set(cells):
                    continue
                matches.append(item.get('Brain_Region'))
            return _one_region(matches, mouse, cell, recording_type,
                               'Recording_Info_JSON')

        json_pair = (_catalog_region('Whole cell'), _catalog_region('LFP')) \
            if not cat.empty else (None, None)

        # Apply precedence independently to each fixed position. This matters
        # for partially migrated files: a new Characterization row can provide
        # the authoritative Whole-cell region while an older behavior row still
        # supplies the only LFP region. Any nonblank disagreement still raises.
        sources = [('pair_v2', v2_pair),
                   ('recording_json', json_pair),
                   ('legacy_brain_region', legacy_pair)]
        chosen_values = []
        used_sources = []
        for position, signal in enumerate(('Whole-cell', 'LFP')):
            observed = [(name, pair[position]) for name, pair in sources
                        if pair[position] is not None]
            distinct = {value for _, value in observed}
            if len(distinct) > 1:
                details = ', '.join(
                    f'{name}={value!r}' for name, value in observed)
                raise ValueError(
                    f'{mouse} cell {cell}: {signal} brain-region conflict: '
                    f'{details}')
            if observed:
                source_name, value = observed[0]
                chosen_values.append(value)
                if source_name not in used_sources:
                    used_sources.append(source_name)
            else:
                chosen_values.append(None)
        chosen = tuple(chosen_values)
        source = '+'.join(used_sources) if used_sources else 'unresolved'

        if chosen[0] is None:
            continue
        rows.append({
            'Mouse_ID': str(mouse), 'Cell_counter': cell,
            'Whole_Cell_Brain_Region': chosen[0],
            'LFP_Brain_Region': chosen[1],
            'Metadata_Source': source,
        })
    return pd.DataFrame(rows, columns=columns)


def annotate_master_with_recording_regions(master_df, region_map=None):
    """Attach resolved Whole-cell/LFP regions and metadata source to each row."""
    annotation_columns = [
        'Whole_Cell_Brain_Region', 'LFP_Brain_Region', 'Metadata_Source']
    if region_map is None:
        region_map = recording_region_map_from_master(master_df)
    if region_map.empty:
        out = master_df.drop(
            columns=annotation_columns, errors='ignore').copy()
        out['Whole_Cell_Brain_Region'] = None
        out['LFP_Brain_Region'] = None
        out['Metadata_Source'] = None
        return out
    # Step 3 is intentionally rerunnable in the GUI. Replace a prior annotation
    # instead of letting pandas create *_x/*_y columns on the second run.
    out = master_df.drop(
        columns=annotation_columns, errors='ignore').copy()
    out['_Cell_ID_numeric'] = pd.to_numeric(out['Cell_counter'], errors='coerce')
    mapping = region_map.copy()
    mapping['_Cell_ID_numeric'] = pd.to_numeric(
        mapping['Cell_counter'], errors='coerce')
    mapping = mapping.drop(columns=['Cell_counter'])
    out['_Mouse_ID_text'] = out['Mouse_ID'].astype(str)
    mapping['_Mouse_ID_text'] = mapping['Mouse_ID'].astype(str)
    mapping = mapping.drop(columns=['Mouse_ID'])
    out = out.merge(mapping, on=['_Mouse_ID_text', '_Cell_ID_numeric'], how='left')
    return out.drop(columns=['_Mouse_ID_text', '_Cell_ID_numeric'])


# =========================================================
# PARAMETER-SNAPSHOT READER  (analysis_parameters.txt)
# =========================================================
def read_parameter_file(path):
    """Parse a SECTIONED ``analysis_parameters.txt`` (written by
    ``run_analysis.save_analysis_parameters``) into an ordered mapping
    ``{section_name: {param: value}}``.

    File format: ``[Section name]`` headers group the following ``name = <repr>``
    lines; ``#`` comments and blank lines are ignored. Values are parsed with
    :func:`ast.literal_eval` (so ints/floats/tuples/lists/strings come back as
    real objects); anything that fails to eval (e.g. the ``'(not set yet)'``
    sentinel) is kept as its raw string. Lines before the first ``[header]`` go
    under a ``'General'`` section. Section order is preserved.

    Returns ``{}`` if the file is missing / unreadable (never raises).
    """
    import collections
    sections = collections.OrderedDict()
    try:
        with open(path, 'r') as fh:
            text = fh.read()
    except (OSError, TypeError):
        return {}
    current = 'General'
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        if s.startswith('[') and s.endswith(']'):
            current = s[1:-1].strip()
            sections.setdefault(current, collections.OrderedDict())
            continue
        if '=' not in s:
            continue
        name, _, raw = s.partition('=')
        name, raw = name.strip(), raw.strip()
        try:
            val = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            val = raw
        sections.setdefault(current, collections.OrderedDict())[name] = val
    # Drop an empty leading 'General' if the file started with a header.
    if 'General' in sections and not sections['General']:
        del sections['General']
    return sections


# =========================================================
# ANALYSIS WINDOWS  (single source of truth)
# =========================================================
ANALYSIS_WINDOWS = {
    'baseline': (-0.200, 0.000),
    'slope':    (0.020, 0.030),
    'early':    (0.020, 0.050),
    'mid':      (0.050, 0.150),
    'late':     (0.250, 1.000),
    'fr':       (0.000, 1.000),
}


def _ms_label(window):
    """Format a time window as a string like '20-50 ms'."""
    start_ms = int(window[0] * 1000)
    end_ms = int(window[1] * 1000)
    return f"{start_ms}-{end_ms} ms"


# Build METRICS with auto-generated time labels
METRICS = [
    ('early',       'EarlyDVm',    f'Early ΔVm ({_ms_label(ANALYSIS_WINDOWS["early"])})',          'ΔVm (mV)'),
    ('earlySlope',  'EarlySlope',  f'Early slope ({_ms_label(ANALYSIS_WINDOWS["slope"])}, mV/ms)', 'Slope (mV/ms)'),
    ('mid',         'MidDVm',      f'Mid ΔVm ({_ms_label(ANALYSIS_WINDOWS["mid"])})',              'ΔVm (mV)'),
    ('midAUC',      'MidAUC',      f'Mid AUC ({_ms_label(ANALYSIS_WINDOWS["mid"])}, mV·ms)',       'AUC (mV·ms)'),
    ('late',        'LateDVm',     f'Late ΔVm ({_ms_label(ANALYSIS_WINDOWS["late"])})',            'ΔVm (mV)'),
    ('lateAUC',     'LateAUC',     f'Late AUC ({_ms_label(ANALYSIS_WINDOWS["late"])}, mV·ms)',     'AUC (mV·ms)'),
    ('fr',          'FR',          f'Firing Rate ({_ms_label(ANALYSIS_WINDOWS["fr"])})',           'AP (Hz)'),
]

METRIC_KEY_MAP = {
    'early':      'early_dVm',
    'earlySlope': 'early_slope',
    'earlyAUC':   'early_auc',
    'mid':        'mid_dVm',
    'midAUC':     'mid_auc',
    'late':       'late_dVm',
    'lateAUC':    'late_auc',
    'fr':         'firing_rate',
}

OUTCOME_SUFFIX = {
    'Hit':              'Hit',
    'Miss':             'Miss',
    'Timeout':          'Timeout',
    'CorrectRejection': 'CR',
    'CatchHit':         'CatchHit',
    'CatchMiss':        'CatchMiss',
}


# =========================================================
# BASIC HELPERS
# =========================================================
def continuous_trace_or_none(value, *, min_samples=1):
    """Return a numeric 1-D trace, or ``None`` for a missing HDF scalar.

    Unsaved signals commonly load as scalar ``NaN`` values. Real traces may
    contain some NaNs, but must contain at least one finite sample.
    """
    if not isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        return None
    try:
        trace = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    if trace.ndim != 1 or trace.size < int(min_samples):
        return None
    return trace if np.isfinite(trace).any() else None


def safe_array_list(x):
    """Return a clean list of 1D numpy arrays from heterogeneous input."""
    if isinstance(x, list):
        return [np.asarray(i) for i in x
                if isinstance(i, (list, np.ndarray)) and len(i) > 0]
    elif isinstance(x, np.ndarray):
        if x.ndim == 2:
            return [np.asarray(i) for i in x if len(i) > 0]
        elif x.ndim == 1 and len(x) > 0:
            return [x]
    return []


def paired_trace_segments(vm_raw, stimulus_raw, segment_samples=None):
    """Return synchronized 1-D Vm/stimulus segments from stored row arrays.

    Master-dataset rows may hold one flat concatenated recording or a nested
    list of sweeps. ``segment_samples`` splits flat recordings into acquisition
    sweeps (used for the 2 s characterization protocol).
    """
    vm_nested = (isinstance(vm_raw, (list, tuple)) and len(vm_raw) > 0
                 and isinstance(vm_raw[0], (list, tuple, np.ndarray)))
    stim_nested = (isinstance(stimulus_raw, (list, tuple))
                   and len(stimulus_raw) > 0
                   and isinstance(stimulus_raw[0],
                                  (list, tuple, np.ndarray)))
    if vm_nested and stim_nested:
        raw_pairs = zip(vm_raw, stimulus_raw)
    else:
        raw_pairs = [(vm_raw, stimulus_raw)]

    pairs = []
    for vm, stimulus in raw_pairs:
        if vm is None or stimulus is None:
            continue
        vm = np.asarray(vm, dtype=float).ravel()
        stimulus = np.asarray(stimulus, dtype=float).ravel()
        n = min(len(vm), len(stimulus))
        if n == 0:
            continue
        if segment_samples is None:
            pairs.append((vm[:n], stimulus[:n]))
            continue
        width = int(segment_samples)
        if width <= 0:
            raise ValueError('segment_samples must be positive')
        for start in range(0, n - width + 1, width):
            pairs.append((vm[start:start + width],
                          stimulus[start:start + width]))
    return pairs


def parse_numeric_range(text):
    """Parse ``min:max``/``min,max``/``min to max``; ``ALL`` returns None."""
    raw = '' if text is None else str(text).strip()
    if not raw or raw.upper() in {'ALL', '*'}:
        return None
    raw = raw.replace('\N{MINUS SIGN}', '-').replace('\N{EN DASH}', '-')
    parts = re.split(r'\s*(?::|,|\bto\b)\s*', raw,
                     flags=re.IGNORECASE)
    try:
        values = [float(p) for p in parts if p != '']
    except ValueError as exc:
        raise ValueError(
            f"invalid numeric range {text!r}; use MIN:MAX or ALL") from exc
    if len(values) == 1:
        return values[0], values[0]
    if len(values) != 2:
        raise ValueError(
            f"invalid numeric range {text!r}; use MIN:MAX or ALL")
    return min(values), max(values)


def parse_integer_selection(text, available):
    """Select available integer IDs using ``1,3-5`` syntax; ``ALL`` keeps all."""
    available = [int(v) for v in available]
    raw = '' if text is None else str(text).strip()
    if not raw or raw.upper() in {'ALL', '*'}:
        return list(available)
    requested = set()
    for token in re.split(r'[\s,]+', raw):
        if not token:
            continue
        match = re.fullmatch(r'(\d+)\s*-\s*(\d+)', token)
        if match:
            start, stop = map(int, match.groups())
            lo, hi = min(start, stop), max(start, stop)
            requested.update(range(lo, hi + 1))
        elif token.isdigit():
            requested.add(int(token))
        else:
            raise ValueError(
                f"invalid sweep selection {text!r}; use 1,3-5 or ALL")
    if not requested:
        raise ValueError(
            f"invalid sweep selection {text!r}; use 1,3-5 or ALL")
    missing = sorted(requested.difference(available))
    if missing:
        raise ValueError(
            f"requested sweep(s) {missing} not available; available={available}")
    return [value for value in available if value in requested]


def current_step_pA(current_trace):
    """Infer the injected step level in pA from a baseline-plus-step trace."""
    current = np.asarray(current_trace, dtype=float).ravel()
    finite = current[np.isfinite(current)]
    if finite.size == 0:
        return np.nan
    active = finite[np.abs(finite) > 1e-15]
    level = float(np.median(active)) if active.size else 0.0
    # Historical rows store pA directly; tolerate SI-ampere rows as well.
    return level * 1e12 if 0 < abs(level) < 1e-6 else level


def parse_qc_sample_count(text, default=5):
    """Parse a QC sample count; return ``None`` for ``ALL``."""
    raw = '' if text is None else str(text).strip()
    if not raw:
        return int(default)
    if raw.upper() in {'ALL', '*'}:
        return None
    try:
        count = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"invalid QC sample count {text!r}; use a nonnegative integer or ALL"
        ) from exc
    if count < 0:
        raise ValueError("QC sample count must be nonnegative or ALL")
    return count


def randomized_qc_subset(items, sample_count='5', default=5, rng=None):
    """Shuffle all QC candidates and return the requested number (or all)."""
    items = list(items)
    if not items:
        return []
    count = parse_qc_sample_count(sample_count, default=default)
    rng = np.random.default_rng() if rng is None else rng
    order = rng.permutation(len(items))
    shuffled = [items[int(i)] for i in order]
    if count is None or count >= len(shuffled):
        return shuffled
    return shuffled[:count]


def _wrap_figure_titles(fig, chars_per_inch=11, min_chars=24):
    """Wrap axes/suptitles to their available width before figure export."""
    fig_width = max(float(fig.get_figwidth()), 1.0)

    def _wrapped(text, width):
        if not text:
            return text
        return '\n'.join(
            textwrap.fill(line, width=width, break_long_words=False,
                          break_on_hyphens=False)
            for line in str(text).splitlines())

    for ax in fig.axes:
        # Axes positions are fractions of the full figure width. Wrapping titles
        # to each panel's width keeps long group/comparison labels inside panels.
        width = max(min_chars, int(fig_width * ax.get_position().width
                                   * chars_per_inch))
        for loc in ('left', 'center', 'right'):
            title = ax.get_title(loc=loc)
            if title:
                ax.set_title(_wrapped(title, width), loc=loc)

    if fig._suptitle is not None:
        width = max(min_chars, int(fig_width * chars_per_inch))
        fig._suptitle.set_text(_wrapped(fig._suptitle.get_text(), width))


def path_safe_output_base(save_dir, save_name_base, extension='.png',
                          max_path_chars=259):
    """Shorten only overlong Windows output paths with a stable hash suffix.

    ``extension`` includes any trailing descriptor used by the caller. This is
    shared by figure and table exports so a Windows-safe PNG name cannot still
    fail when the matching ``_pvalues.csv`` file is written.
    """
    base = str(save_name_base)
    if os.name != 'nt':
        return base
    directory = os.path.normpath(str(save_dir))
    extension = str(extension)
    if extension and not extension.startswith(('.', '_')):
        extension = '.' + extension
    longest_path = os.path.join(directory, base + extension)
    if len(longest_path) <= int(max_path_chars):
        return base

    digest = hashlib.sha1(base.encode('utf-8')).hexdigest()[:10]
    available = (int(max_path_chars) - len(directory)
                 - 1 - len(extension))
    if available < len(digest):
        raise OSError(
            f'Output directory is too long for Windows ({len(directory)} '
            f'characters): {directory}')
    prefix_length = available - len(digest) - 1
    prefix = base[:max(prefix_length, 0)].rstrip(' ._-')
    shortened = f'{prefix}_{digest}' if prefix else digest
    print(f"[save] shortened overlong output filename: {base} -> {shortened}")
    return shortened


def _path_safe_figure_base(save_dir, save_name_base, max_path_chars=259):
    """Backward-compatible figure-specific wrapper."""
    return path_safe_output_base(
        save_dir, save_name_base, extension='.png',
        max_path_chars=max_path_chars)


def _compact_passive_group_tag(spec, *, ignore_cell_type=False):
    """Return a short file-safe tag for one selected passive group."""
    parts = [] if ignore_cell_type else [str(spec['cell_type']).strip()]
    parts.append(str(spec['behavioral_group']).strip())
    tone = str(spec.get('go_tone', 'All')).strip()
    if tone.casefold() != 'all':
        tone = tone.replace('kHz', '').strip().replace('.', 'p') + 'kHz'
        parts.append(tone)
    return '_'.join(re.sub(r'[^A-Za-z0-9]+', '', part) for part in parts)


def passive_group_output_base(sweep_type, group_a, n_a, group_b=None,
                              n_b=None, *, lfp=False):
    """Build a compact, sample-counted selected-passive output filename."""
    tag_a = _compact_passive_group_tag(group_a, ignore_cell_type=lfp)
    quantity = 'dLFP' if lfp else 'dVm'
    level_kind = 'band' if str(sweep_type).casefold() == 'chords' else 'level'
    if group_b is None:
        groups = tag_a
        counts = f'n{int(n_a)}'
    else:
        tag_b = _compact_passive_group_tag(group_b, ignore_cell_type=lfp)
        groups = f'{tag_a}_vs_{tag_b}'
        counts = f'nA{int(n_a)}_nB{int(n_b)}'
    return (f'{sweep_type}_{groups}_{quantity}_by_{level_kind}_group_'
            f'{counts}')


def passive_movement_output_base(sweep_type, family, signal_name,
                                 group_a, n_a, group_b=None, n_b=None,
                                 *, lfp=False):
    """Build a compact, sample-counted passive-movement output filename."""
    tag_a = _compact_passive_group_tag(group_a, ignore_cell_type=lfp)
    if group_b is None:
        groups = tag_a
        counts = f'n{int(n_a)}'
    else:
        tag_b = _compact_passive_group_tag(group_b, ignore_cell_type=lfp)
        groups = f'{tag_a}_v_{tag_b}'
        counts = f'nA{int(n_a)}-B{int(n_b)}'
    signal = {
        'PupilDilation': 'PupDil',
        'PupilConstriction': 'PupCon',
        'Whisker': 'Whisk',
    }.get(str(signal_name), str(signal_name))
    signal = re.sub(r'[^A-Za-z0-9]+', '', signal)
    if str(family).casefold() == 'tone_aligned':
        measurement = f'{signal}_TA'
    else:
        quantity = 'dLFP' if lfp else 'dVm'
        measurement = f'{quantity}_{signal}_On'
    return f'{sweep_type}_{groups}_{measurement}_grp_{counts}'


def save_figure_multi(fig, save_dir, save_name_base,
                      save_figures=True, save_svg=True, save_png=True,
                      png_dpi=300, title_pad_inches=0.2):
    """Save SVG/PNG without clipping titles or other outside-axis artists."""
    if not save_figures or save_dir is None or save_name_base is None:
        return
    _wrap_figure_titles(fig)
    save_name_base = _path_safe_figure_base(save_dir, save_name_base)
    export_kw = {
        'bbox_inches': 'tight',
        'pad_inches': float(title_pad_inches),
    }
    if save_svg:
        fig.savefig(os.path.join(save_dir, f"{save_name_base}.svg"),
                    format='svg', transparent=True, dpi=png_dpi,
                    **export_kw)
    if save_png:
        # White background (not transparent) so the saved PNG isn't see-through.
        fig.savefig(os.path.join(save_dir, f"{save_name_base}.png"),
                    format='png', dpi=png_dpi, transparent=False,
                    facecolor='white', edgecolor='none', **export_kw)


# =========================================================
# LICK DETECTION
# =========================================================
def detect_lick_events(lick_trace, fs, threshold=0.1, min_ili_sec=0.1,
                       pre_min_v=None, pre_win_sec=(0.002, 0.015),
                       slope_win_sec=None, slope_smooth_sec=0.003):
    """Detect lick-onset samples: threshold up-crossings with a refractory.

    Every rising crossing of ``threshold`` is a candidate; a crossing is kept only
    if it is at least ``min_ili_sec`` after the last KEPT onset (the refractory /
    minimum inter-lick interval, default 0.1 s).

    **Pre-rise baseline guard (OFF by default; ``pre_min_v``).** A REAL lick rises
    from a quiet baseline (~0 V), whereas a piezo RING re-crossing is preceded by
    the NEGATIVE trough of the previous lobe. When ``pre_min_v`` is set (e.g.
    ``-0.1``), a crossing is rejected if the MINIMUM voltage in the pre-window
    ``[t-pre_win_sec[1], t-pre_win_sec[0]]`` (default 15..2 ms before) is below it.

    **Positive-slope guard (OFF by default; ``slope_win_sec``).** A REAL lick is
    RISING at its onset (positive slope), whereas grooming / movement artifact
    crossings often occur on a FALLING part of a big messy oscillation. When
    ``slope_win_sec`` is set (e.g. ``0.005``), the trace is lightly smoothed
    (``slope_smooth_sec`` moving average, kills high-freq wobble) and a crossing is
    rejected if the smoothed slope across ``±slope_win_sec`` around it is negative
    (``< 0``) — i.e. the signal is trending DOWN there, so it isn't a clean lick
    rise.

    Both guards are used ONLY for spontaneous-lick detection
    (:func:`spontaneous_lick_onsets`); tone-aligned lick detection leaves them off
    (unchanged behavior). Onset indices are WaveSurfer samples.
    """
    lick_trace = np.asarray(lick_trace, dtype=float)
    n = lick_trace.size
    if n == 0:
        return np.array([], dtype=int)
    above = lick_trace >= threshold
    rising = np.where(np.diff(above.astype(int)) == 1)[0] + 1
    if len(rising) == 0:
        return np.array([], dtype=int)

    # Pre-rise baseline guard (spontaneous only): reject crossings whose signal
    # dipped below pre_min_v anywhere in the short pre-window (previous ring lobe's
    # negative trough). A real lick sits near baseline throughout that window.
    if pre_min_v is not None:
        lo = int(round(pre_win_sec[0] * fs))       # nearest sample before (e.g. 2 ms)
        hi = int(round(pre_win_sec[1] * fs))       # farthest (e.g. 15 ms)
        kept_rising = []
        for idx in rising:
            a, b = idx - hi, idx - lo
            if a < 0:
                kept_rising.append(idx)            # no history -> can't be a ring
            elif lick_trace[a:b].min() >= pre_min_v:
                kept_rising.append(idx)            # baseline quiet -> real rise
            # else: dipped below pre_min_v in the pre-window -> reject as ring
        rising = np.asarray(kept_rising, dtype=int)
        if len(rising) == 0:
            return np.array([], dtype=int)

    # Positive-slope guard (spontaneous only): reject crossings where the smoothed
    # signal is trending DOWN (grooming / artifact downswing, not a lick rise).
    if slope_win_sec is not None:
        k = max(1, int(round(slope_smooth_sec * fs)))
        if k > 1:                                   # light moving-average smooth
            sm = np.convolve(lick_trace, np.ones(k) / k, mode="same")
        else:
            sm = lick_trace
        w = max(1, int(round(slope_win_sec * fs)))
        kept_rising = []
        for idx in rising:
            a, b = max(0, idx - w), min(n - 1, idx + w)
            if sm[b] - sm[a] >= 0:                  # rising (or flat) -> keep
                kept_rising.append(idx)
            # else: falling across the onset -> reject as non-lick
        rising = np.asarray(kept_rising, dtype=int)
        if len(rising) == 0:
            return np.array([], dtype=int)

    min_samples = int(min_ili_sec * fs)
    keep = [int(rising[0])]
    for idx in rising[1:]:
        if idx - keep[-1] >= min_samples:
            keep.append(int(idx))
    return np.array(keep, dtype=int)


def get_first_lick_index(lick_trace, fs, threshold=0.1, min_ili_sec=0.1,
                         tone_baseline_sec=1.0, response_window_sec=1.0):
    lick_trace = np.asarray(lick_trace)
    if lick_trace.size == 0:
        return None
    tone_idx = int(tone_baseline_sec * fs)
    window_end_idx = int((tone_baseline_sec + response_window_sec) * fs)
    events = detect_lick_events(lick_trace, fs=fs,
                                 threshold=threshold, min_ili_sec=min_ili_sec)
    valid = events[(events >= tone_idx) & (events < window_end_idx)]
    return int(valid[0]) if len(valid) else None


def first_lick_probability_psth(lick_trials, fs, threshold=0.1,
                                min_ili_sec=0.1, tone_baseline_sec=1.0,
                                response_window_sec=1.0,
                                total_window_sec=(-1.0, 2.0), bin_ms=50):
    lick_trials = safe_array_list(lick_trials)
    if len(lick_trials) == 0:
        return None, None, 0, np.array([])
    n_trials = len(lick_trials)
    start_sec, end_sec = total_window_sec
    bin_edges = np.arange(start_sec, end_sec + bin_ms / 1000, bin_ms / 1000)
    counts = np.zeros(len(bin_edges) - 1, dtype=float)
    first_lick_times = []
    for tr in lick_trials:
        first_idx = get_first_lick_index(
            tr, fs=fs, threshold=threshold, min_ili_sec=min_ili_sec,
            tone_baseline_sec=tone_baseline_sec,
            response_window_sec=response_window_sec)
        if first_idx is not None:
            first_lick_times.append(first_idx / fs - tone_baseline_sec)
    first_lick_times = np.array(first_lick_times, dtype=float)
    if len(first_lick_times) > 0:
        counts, _ = np.histogram(first_lick_times, bins=bin_edges)
    prob = counts / n_trials
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    return bin_centers, prob, n_trials, first_lick_times


def spontaneous_lick_onsets(lick_trace, sound_ws_indices, fs=20000,
                            threshold=0.1, min_ili_sec=0.1,
                            tone_pre_sec=0.0, tone_post_sec=1.0,
                            bout_gap_sec=0.5, pre_min_v=-0.1,
                            slope_win_sec=0.01):
    """First-lick of each SPONTANEOUS lick bout across a whole recording.

    Operates on the whole-sweep lick analog trace (``Sweep_ws_licks``, WaveSurfer
    samples at ``fs``) — NOT on per-trial epochs. Detects every lick crossing,
    groups them into bouts (a new bout starts after a quiet gap of
    ``bout_gap_sec``), keeps each bout's FIRST lick, then drops any bout-onset
    that falls inside a tone window ``[tone - tone_pre_sec, tone + tone_post_sec]``
    around any event in ``sound_ws_indices``. This is the lick analogue of
    :func:`~sippylab_analysis.dlc_kinematics.filter_spontaneous_movements`: it
    yields licking that is NOT a tone-evoked / reward-window response, so the
    Vm sliced around these onsets reflects self-initiated (spontaneous) licking.

    Parameters
    ----------
    lick_trace : array
        Whole-recording lick analog trace (same length/axis as the cell's Vm).
    sound_ws_indices : list of float
        Tone-event WaveSurfer sample indices (already built by run_analysis.py).
    tone_pre_sec, tone_post_sec : float
        Exclusion window around each tone (default: 0 s before, 1.0 s after — i.e.
        "exclude tone trigger window (1 second after tone)").
    bout_gap_sec : float
        A lick begins a new bout only if >= this long after the previous lick;
        the first lick of each bout is the alignment point (matches "1st lick").

    Returns
    -------
    list of int — WaveSurfer sample indices of spontaneous bout-onset licks.
    """
    # Detect EVERY lick on the whole trace FIRST (threshold + refractory +
    # spontaneous-only guards: reject ring re-crossings preceded by a negative
    # trough (pre_min_v) and reject falling-slope crossings from grooming /
    # artifact (slope_win_sec). Tone-aligned detection does NOT use these guards.
    events = detect_lick_events(np.asarray(lick_trace), fs=fs,
                                threshold=threshold, min_ili_sec=min_ili_sec,
                                pre_min_v=pre_min_v, slope_win_sec=slope_win_sec)
    if len(events) == 0:
        return []
    # Exclude the individual licks inside a tone window BEFORE bout-grouping.
    # Doing the exclusion first means a tone-evoked lick can't share a bout with
    # a nearby spontaneous lick (or vice-versa) and drag it across the window
    # boundary — the boundary artifact seen when grouping ran before exclusion.
    pre = tone_pre_sec * fs
    post = tone_post_sec * fs
    sounds = list(sound_ws_indices or [])
    spont = [int(idx) for idx in events
             if all(not (s - pre <= idx <= s + post) for s in sounds)]
    if not spont:
        return []
    # First lick of each bout among the SURVIVING (spontaneous) licks
    # (new bout after a quiet gap of bout_gap_sec).
    gap = int(bout_gap_sec * fs)
    bout_onsets = [spont[0]]
    for idx in spont[1:]:
        if idx - bout_onsets[-1] >= gap:
            bout_onsets.append(idx)
    return bout_onsets


def firstlick_aligned_vm(vm_trials, lick_trials, fs=20000,
                         tone_baseline_sec=1.0,
                         lick_threshold=0.1, min_ili_sec=0.1,
                         exclude_pre_sec=0.2,
                         window=(-0.5, 0.5), return_events=False,
                         lick_debounce_sec=0.1):
    """Re-align tone-aligned Vm epochs to each trial's FIRST lick after the tone.

    Inputs are the TONE-aligned epochs already produced by the Section 1 build
    (``Vm_<outcome>_all`` / ``Lick_<outcome>_all``): t=0 = tone, the tone sample
    sits at index ``tone_baseline_sec*fs``, and the Vm epochs are ALREADY
    AP-cleaned and baselined to the -0.2..0 s pre-tone window by ``Datanormalizer``
    (so this function does NOT re-baseline).

    For each trial:
      * find the first lick crossing AFTER the tone (sample index > tone index);
      * DROP the trial if that first lick falls within ``exclude_pre_sec`` after
        the tone (too fast / overlaps the baseline edge — i.e. first lick in
        ``(0, exclude_pre_sec]`` s);
      * otherwise re-slice the Vm so t=0 is the first lick, over ``window``
        (seconds), e.g. (-0.5, +0.5).

    Trials whose lick window runs off either end of the tone epoch are skipped.

    Parameters
    ----------
    lick_debounce_sec : float
        Debounce for the ALL-lick times returned with ``return_events`` (default
        0.1 s = 100 ms): consecutive licks closer than this collapse to one count,
        so a single bout of rapid piezo oscillations is counted once. This is
        independent of ``min_ili_sec`` (which gates first-lick detection).

    Returns
    -------
    list of 1-D Vm arrays (length ``(window[1]-window[0])*fs + 1``), each aligned
    to the first lick. If ``return_events`` is True, returns
    ``(epochs, tone_times, lick_times)``:
      * ``tone_times`` — per kept trial, the TONE time relative to the first lick
        (s): ``-(first_lick - tone)`` = negative reaction time (how long BEFORE
        the lick the tone played; always <= -exclude_pre_sec).
      * ``lick_times`` — per kept trial, a list of ALL (100 ms-debounced) lick
        times within ``window`` relative to that trial's first lick (s); the first
        lick itself is at 0.
    """
    vm_trials = safe_array_list(vm_trials)
    lick_trials = safe_array_list(lick_trials)
    if not vm_trials or not lick_trials:
        return ([], [], []) if return_events else []
    tone_idx = int(round(tone_baseline_sec * fs))
    excl_idx = tone_idx + int(round(exclude_pre_sec * fs))
    pre = int(round(-window[0] * fs))
    post = int(round(window[1] * fs))
    debounce = max(min_ili_sec, lick_debounce_sec)
    out, tone_times, lick_times = [], [], []
    for vm, lk in zip(vm_trials, lick_trials):
        vm = np.asarray(vm, dtype=float)
        lk = np.asarray(lk, dtype=float)
        # First-lick detection uses min_ili_sec (the alignment point).
        events = detect_lick_events(lk, fs=fs, threshold=lick_threshold,
                                    min_ili_sec=min_ili_sec)
        after = events[events > tone_idx]
        if len(after) == 0:
            continue
        first = int(after[0])
        if first <= excl_idx:                      # first lick in (0, exclude_pre]
            continue
        start, end = first - pre, first + post + 1
        if start < 0 or end > len(vm):
            continue
        out.append(vm[start:end])
        tone_times.append(-(first - tone_idx) / fs)   # tone time rel. to lick (s)
        if return_events:
            # All licks at the 100 ms debounce, expressed relative to the first
            # lick and kept within the plotting window.
            dlicks = detect_lick_events(lk, fs=fs, threshold=lick_threshold,
                                        min_ili_sec=debounce)
            rel = (dlicks - first) / fs
            rel = rel[(rel >= window[0]) & (rel <= window[1])]
            lick_times.append(rel.tolist())
    return (out, tone_times, lick_times) if return_events else out


# =========================================================
# PSTH / TRACE STATISTICS
# =========================================================
def firing_rate_psth(vm_trials, cell_type, fs=20000, bin_ms=50,
                     baseline_sec=1.0):
    vm_trials = safe_array_list(vm_trials)
    if len(vm_trials) == 0:
        return None, None, 0
    n_samples = len(vm_trials[0])
    bin_samples = int((bin_ms / 1000) * fs)
    n_bins = n_samples // bin_samples
    if n_bins == 0:
        return None, None, 0
    counts = np.zeros((len(vm_trials), n_bins), dtype=float)
    for i, tr in enumerate(vm_trials):
        if len(tr) != n_samples:
            continue
        peaks = find_ap_peaks(v_data=tr, sampling_rate=fs,
                              cell_type=cell_type, custom_threshold=None)
        for p in peaks:
            b = p // bin_samples
            if b < n_bins:
                counts[i, b] += 1
    rate_hz = counts / (bin_samples / fs)
    mean_rate = np.mean(rate_hz, axis=0)
    bin_centers = (np.arange(n_bins) * bin_samples
                   + bin_samples / 2) / fs - baseline_sec
    return bin_centers, mean_rate, len(vm_trials)


def trace_mean_sem(list_of_trials):
    trials = safe_array_list(list_of_trials)
    if len(trials) == 0:
        return None, None, 0
    stacked = np.vstack(trials)
    # nanmean (not mean) so NaN bins — e.g. pupil blink frames set to NaN — do
    # not turn the whole time-bin into NaN and leave a gap in the plotted line.
    # SEM already ignores NaN via nan_policy='omit'. No-op for NaN-free Vm.
    return (np.nanmean(stacked, axis=0),
            sem(stacked, axis=0, nan_policy='omit'),
            stacked.shape[0])


CELL_TONE_ASSIGNMENT_COLUMNS = [
    'Mouse_ID', 'Cell_type', 'Brain_Region', 'Cell_counter',
    'Behavioral_Group', 'Go_Frequency', 'NoGo_Frequency',
    'Hit_Trials', 'Miss_Trials', 'False_Alarm_Trials',
    'Correct_Rejection_Trials',
]


def build_cell_tone_assignment_table(dataset_cells):
    """Return one sorted row per cell with its counterbalanced tone assignment."""
    if dataset_cells is None or dataset_cells.empty:
        return pd.DataFrame(columns=CELL_TONE_ASSIGNMENT_COLUMNS)
    source_columns = [
        'Mouse_ID', 'Cell_type', 'Brain_Region', 'Cell_counter',
        'Behavior_Category', 'Go_Frequency', 'NoGo_Frequency',
        'Hit_trial', 'Miss_trial', 'Timeout_trial',
        'CorrectRejection_trial',
    ]
    missing = [column for column in source_columns
               if column not in dataset_cells.columns]
    if missing:
        raise ValueError(
            "Cannot build per-cell tone assignments; missing columns: "
            + ', '.join(missing))
    table = dataset_cells[source_columns].rename(columns={
        'Behavior_Category': 'Behavioral_Group',
        'Hit_trial': 'Hit_Trials',
        'Miss_trial': 'Miss_Trials',
        'Timeout_trial': 'False_Alarm_Trials',
        'CorrectRejection_trial': 'Correct_Rejection_Trials',
    })
    return (table.drop_duplicates(['Mouse_ID', 'Cell_counter'])
            .sort_values(['Mouse_ID', 'Cell_counter'])
            .reset_index(drop=True))


def normalize_lfp_trials(trials, timerange, fs=20000,
                         baseline_window=(-0.2, 0.0)):
    """Baseline-normalize LFP epochs without applying any AP/Vm cleaning.

    ``timerange`` follows :func:`behavior_alignment.Datanormalizer`, e.g.
    ``[-1.0, 2.0]``. Trials with a missing/all-NaN baseline are dropped.
    """
    trials = safe_array_list(trials)
    if not trials:
        return []
    baseline_sec = -float(timerange[0]) if float(timerange[0]) < 0 else 0.0
    out = []
    for trial in trials:
        arr = np.asarray(trial, dtype=float).ravel()
        time = np.arange(len(arr)) / float(fs) - baseline_sec
        keep = np.where((time >= float(timerange[0])) &
                        (time <= float(timerange[1]) + 1 / float(fs)))[0]
        base = np.where((time >= float(baseline_window[0])) &
                        (time <= float(baseline_window[1]) + 1 / float(fs)))[0]
        if len(keep) == 0 or len(base) == 0 or not np.isfinite(arr[base]).any():
            continue
        out.append(arr[keep] - np.nanmean(arr[base]))
    return out


# =========================================================
# CELL-LEVEL METRICS
# =========================================================
def compute_cell_metrics(trials, cell_type, fs=20000, baseline_sec=1.0,
                         baseline_window=None, slope_window=None,
                         early_window=None, mid_window=None,
                         late_window=None, fr_window=None):
    """Compute Vm/AP metrics from a list of single-trial Vm traces."""
    baseline_window = baseline_window or ANALYSIS_WINDOWS['baseline']
    slope_window    = slope_window    or ANALYSIS_WINDOWS['slope']
    early_window    = early_window    or ANALYSIS_WINDOWS['early']
    mid_window      = mid_window      or ANALYSIS_WINDOWS['mid']
    late_window     = late_window     or ANALYSIS_WINDOWS['late']
    fr_window       = fr_window       or ANALYSIS_WINDOWS['fr']

    trials = safe_array_list(trials)
    if len(trials) == 0:
        return None
    stacked = np.vstack(trials)
    mean_trace = np.mean(stacked, axis=0)
    time_x = np.arange(len(mean_trace)) / fs - baseline_sec

    base_idx  = np.where((time_x >= baseline_window[0]) & (time_x < baseline_window[1]))[0]
    slope_idx = np.where((time_x >= slope_window[0])    & (time_x < slope_window[1]))[0]
    early_idx = np.where((time_x >= early_window[0])    & (time_x < early_window[1]))[0]
    mid_idx   = np.where((time_x >= mid_window[0])      & (time_x < mid_window[1]))[0]
    late_idx  = np.where((time_x >= late_window[0])     & (time_x < late_window[1]))[0]
    if not all(len(x) for x in (base_idx, slope_idx, early_idx, mid_idx, late_idx)):
        return None

    baseline_mean = np.mean(mean_trace[base_idx])

    slope_t = time_x[slope_idx]
    slope_y = mean_trace[slope_idx]
    early_slope = (np.polyfit(slope_t * 1000, slope_y, 1)[0]
                   if len(slope_t) >= 2 else np.nan)

    early_dvm = np.max(mean_trace[early_idx]) - baseline_mean
    early_auc = np.trapz(mean_trace[early_idx] - baseline_mean,
                          time_x[early_idx] * 1000)

    mid_dvm = np.mean(mean_trace[mid_idx]) - baseline_mean
    mid_auc = np.trapz(mean_trace[mid_idx] - baseline_mean,
                        time_x[mid_idx] * 1000)

    late_dvm = np.mean(mean_trace[late_idx]) - baseline_mean
    late_auc = np.trapz(mean_trace[late_idx] - baseline_mean,
                         time_x[late_idx] * 1000)

    fr_idx = np.where((time_x >= fr_window[0]) & (time_x < fr_window[1]))[0]
    if len(fr_idx) == 0:
        return None
    fr_t0, fr_t1 = fr_idx[0], fr_idx[-1]
    fr_vals = []
    for tr in trials:
        peaks = find_ap_peaks(v_data=tr, sampling_rate=fs,
                              cell_type=cell_type, custom_threshold=None)
        spike_n = np.sum((peaks >= fr_t0) & (peaks <= fr_t1))
        fr_vals.append(spike_n / (fr_window[1] - fr_window[0]))

    return {
        "mean_trace":  mean_trace,
        "early_dVm":   early_dvm,
        "early_slope": early_slope,
        "early_auc":   early_auc,
        "mid_dVm":     mid_dvm,
        "mid_auc":     mid_auc,
        "late_dVm":    late_dvm,
        "late_auc":    late_auc,
        "firing_rate": np.mean(fr_vals),
        "n_trials":    len(trials),
    }


def compute_lfp_metrics(trials, fs=20000, baseline_sec=1.0,
                        baseline_window=None, slope_window=None,
                        early_window=None, mid_window=None, late_window=None):
    """Compute signal-compatible animal-level LFP metrics in microvolts.

    Uses the established analysis windows, but the early response is the signed
    mean (rather than Vm's positive maximum) and firing rate is intentionally
    NaN because LFP must never enter the AP detector.
    """
    baseline_window = baseline_window or ANALYSIS_WINDOWS['baseline']
    slope_window = slope_window or ANALYSIS_WINDOWS['slope']
    early_window = early_window or ANALYSIS_WINDOWS['early']
    mid_window = mid_window or ANALYSIS_WINDOWS['mid']
    late_window = late_window or ANALYSIS_WINDOWS['late']
    trials = safe_array_list(trials)
    if not trials:
        return None
    stacked = np.vstack(trials)
    mean_trace = np.nanmean(stacked, axis=0)
    time_x = np.arange(len(mean_trace)) / float(fs) - float(baseline_sec)

    def _indices(window):
        return np.where((time_x >= window[0]) & (time_x < window[1]))[0]

    base_idx, slope_idx = _indices(baseline_window), _indices(slope_window)
    early_idx, mid_idx, late_idx = (_indices(early_window),
                                    _indices(mid_window),
                                    _indices(late_window))
    if not all(len(x) for x in (base_idx, slope_idx, early_idx,
                                mid_idx, late_idx)):
        return None
    baseline_mean = np.nanmean(mean_trace[base_idx])
    slope_t, slope_y = time_x[slope_idx], mean_trace[slope_idx]
    early_slope = (np.polyfit(slope_t * 1000, slope_y, 1)[0]
                   if len(slope_t) >= 2 else np.nan)

    def _signed_mean(indices):
        return float(np.nanmean(mean_trace[indices]) - baseline_mean)

    def _auc(indices):
        return float(np.trapz(mean_trace[indices] - baseline_mean,
                              time_x[indices] * 1000))

    return {
        'mean_trace': mean_trace,
        'early_dVm': _signed_mean(early_idx),
        'early_slope': early_slope,
        'early_auc': _auc(early_idx),
        'mid_dVm': _signed_mean(mid_idx),
        'mid_auc': _auc(mid_idx),
        'late_dVm': _signed_mean(late_idx),
        'late_auc': _auc(late_idx),
        'firing_rate': np.nan,
        'n_trials': len(trials),
    }


# =========================================================
# STATISTICS
# =========================================================
def per_bin_mannwhitney(traces_a, traces_b, fs, bin_ms=10, baseline_sec=1.0):
    """Per-time-bin Mann-Whitney U test comparing two groups of cell-level
    mean Vm traces, returning one p-value per bin."""
    a = safe_array_list(traces_a)
    b = safe_array_list(traces_b)
    if len(a) == 0 or len(b) == 0:
        return None, None
    arr_a = np.vstack(a)
    arr_b = np.vstack(b)
    n_samples = min(arr_a.shape[1], arr_b.shape[1])
    arr_a = arr_a[:, :n_samples]
    arr_b = arr_b[:, :n_samples]

    bin_size = max(1, int((bin_ms / 1000.0) * fs))
    n_bins = n_samples // bin_size
    if n_bins == 0:
        return None, None

    pvals = np.full(n_bins, np.nan)
    for i in range(n_bins):
        s = i * bin_size
        e = s + bin_size
        ya = np.mean(arr_a[:, s:e], axis=1)
        yb = np.mean(arr_b[:, s:e], axis=1)
        ya = ya[~np.isnan(ya)]
        yb = yb[~np.isnan(yb)]
        if len(ya) >= 2 and len(yb) >= 2:
            try:
                _, p = mannwhitneyu(ya, yb, alternative='two-sided')
                pvals[i] = p
            except ValueError:
                pvals[i] = np.nan

    bin_centers_samp = np.arange(n_bins) * bin_size + bin_size / 2.0
    bin_centers_s = bin_centers_samp / fs - baseline_sec
    return bin_centers_s, pvals


def stars_from_p(p):
    if np.isnan(p): return "n/a"
    if p < 0.001:   return "***"
    if p < 0.01:    return "**"
    if p < 0.05:    return "*"
    return "ns"


def pool_passive_entries(entries, spec, min_trials=5, *, force_mouse=False,
                         ignore_cell_type=False, animal_unit=False):
    """Filter and pool identity-bearing passive epochs for one selected group.

    ``entries`` contains dictionaries with ``mouse_id``, ``cell_counter``,
    ``cell_type``, ``behavior_group``, ``go_tone``, and ``trials``. A concrete
    cell type keeps cells as the statistical unit. Selecting ``All`` (or
    setting ``force_mouse``) combines every qualifying cell within a mouse
    before applying ``min_trials``. LFP callers set ``ignore_cell_type`` and
    ``animal_unit`` so the same operation yields one animal mean.
    """
    if int(min_trials) < 1:
        raise ValueError("min_trials must be at least 1")
    spec = dict(spec or {})
    selected_cell_type = str(spec.get('cell_type', 'All')).strip() or 'All'
    selected_behavior = str(spec.get('behavioral_group', '')).strip()
    selected_tone = str(spec.get('go_tone', 'All')).strip() or 'All'
    pool_by_mouse = (force_mouse or ignore_cell_type
                     or selected_cell_type.casefold() == 'all')

    grouped = {}
    metadata = {}
    order = []
    for entry in entries or []:
        behavior = str(entry.get('behavior_group', '')).strip()
        if selected_behavior and behavior != selected_behavior:
            continue
        tone = entry.get('go_tone')
        if selected_tone.casefold() != 'all' and str(tone) != selected_tone:
            continue
        cell_type = str(entry.get('cell_type', '')).strip()
        if (not ignore_cell_type
                and selected_cell_type.casefold() != 'all'
                and cell_type != selected_cell_type):
            continue
        mouse = str(entry.get('mouse_id', '')).strip()
        if not mouse:
            continue
        cell = entry.get('cell_counter')
        if pool_by_mouse:
            key = mouse
            sample_id = mouse
        else:
            try:
                cell = int(cell)
            except (TypeError, ValueError):
                continue
            key = (mouse, cell)
            sample_id = f"{mouse}:{cell}"
        if key not in grouped:
            grouped[key] = []
            metadata[key] = {
                'sample_id': sample_id, 'mouse_id': mouse,
                'cell_counter': (pd.NA if pool_by_mouse else cell),
            }
            order.append(key)
        for trial in safe_array_list(entry.get('trials')):
            try:
                arr = np.asarray(trial, dtype=float).ravel()
            except (TypeError, ValueError):
                continue
            if arr.size:
                grouped[key].append(arr)

    sample_ids, means, trial_counts, sample_rows = [], [], [], []
    for key in order:
        trials = grouped[key]
        if not trials:
            continue
        lengths = pd.Series([len(t) for t in trials]).value_counts()
        keep_length = int(lengths.index[0])
        trials = [t for t in trials if len(t) == keep_length]
        if len(trials) < int(min_trials):
            continue
        row = metadata[key]
        sample_ids.append(row['sample_id'])
        means.append(np.nanmean(np.vstack(trials), axis=0))
        trial_counts.append(len(trials))
        sample_rows.append({**row, 'trial_count': len(trials)})

    unit = ('animal' if animal_unit else ('mouse' if pool_by_mouse else 'cell'))
    return {
        'unit': unit,
        'sample_ids': sample_ids,
        'means': means,
        'trial_counts': trial_counts,
        'samples': sample_rows,
    }


# =========================================================
# DATAFRAME UTILITIES
# =========================================================
def filter_cells(df, outcome_col, min_trials=5, group_cat=None):
    out = df.copy()
    if group_cat is not None:
        out = out.loc[out['Behavior_Category'] == group_cat].copy()
    return out.loc[out[outcome_col] >= min_trials].copy()


def count_trials(df, col_name):
    return sum(len(x) for x in df[col_name] if isinstance(x, list))


def add_metrics_to_row(row_dict, outcome_label, suffix, metrics):
    """Populate row_dict in-place with metric columns built from a metrics
    dict (the output of compute_cell_metrics)."""
    for col_suffix, _, _, _ in METRICS:
        col_name = f"{col_suffix}_{suffix}"
        row_dict[col_name] = (None if metrics is None
                              else metrics[METRIC_KEY_MAP[col_suffix]])
        
        
# =========================================================
# BEHAVIORAL METRICS (panels D-F style)
# =========================================================
def dprime(hit_rate, fa_rate, n_go=None, n_nogo=None):
    """Signal-detection d' = Z(hit) - Z(FA), with Macmillan-Creelman
    edge correction when rates are exactly 0 or 1 and trial counts are
    provided (replaces 0 with 1/(2N) and 1 with 1 - 1/(2N))."""
    from scipy.stats import norm
    if np.isnan(hit_rate) or np.isnan(fa_rate):
        return np.nan
    h, f = float(hit_rate), float(fa_rate)
    if n_go is not None and n_go > 0:
        if h == 0: h = 1.0 / (2 * n_go)
        if h == 1: h = 1 - 1.0 / (2 * n_go)
    else:
        h = min(max(h, 1e-4), 1 - 1e-4)
    if n_nogo is not None and n_nogo > 0:
        if f == 0: f = 1.0 / (2 * n_nogo)
        if f == 1: f = 1 - 1.0 / (2 * n_nogo)
    else:
        f = min(max(f, 1e-4), 1 - 1e-4)
    return float(norm.ppf(h) - norm.ppf(f))


def mean_response_time(lick_trials, fs, threshold=0.1, min_ili_sec=0.1,
                       tone_baseline_sec=1.0, response_window_sec=1.0,
                       summary='mean'):
    """Mean (or median) first-lick latency from tone onset, in seconds,
    across Hit trials for one cell. Returns NaN if no valid first licks."""
    lick_trials = safe_array_list(lick_trials)
    if len(lick_trials) == 0:
        return np.nan
    latencies = []
    for tr in lick_trials:
        idx = get_first_lick_index(
            tr, fs=fs, threshold=threshold, min_ili_sec=min_ili_sec,
            tone_baseline_sec=tone_baseline_sec,
            response_window_sec=response_window_sec)
        if idx is not None:
            latencies.append(idx / fs - tone_baseline_sec)
    if len(latencies) == 0:
        return np.nan
    return float(np.median(latencies)) if summary == 'median' else float(np.mean(latencies))

# =========================================================
# INTRINSIC CHARACTERIZATION HELPERS
# =========================================================

def _scalar(x):
    """Return a Python float or np.nan from whatever the H5 loader gives."""
    if x is None:
        return np.nan
    if isinstance(x, (list, np.ndarray)):
        arr = np.asarray(x, dtype=float).ravel()
        return float(arr[0]) if len(arr) == 1 else np.nan
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _compute_baseline_ap_rate(cell_char_df, fs, baseline_sec=0.5,
                               cell_type='MSN'):
    """
    Mean spontaneous AP rate (Hz) during the pre-step baseline window
    across all characterization sweeps for one cell.

    Parameters
    ----------
    cell_char_df : DataFrame
        All characterization rows for a single cell.
    fs : int
        Sampling rate (Hz).
    baseline_sec : float
        Duration of the pre-step baseline window (seconds).
    cell_type : str
        Cell-type string forwarded to find_ap_peaks.
    """
    baseline_samples = int(baseline_sec * fs)
    rates = []
    for _, sweep_row in cell_char_df.iterrows():
        vm_raw = sweep_row.get('Sweep_ws_Vm')
        if vm_raw is None:
            continue
        vm = np.asarray(vm_raw, dtype=float).ravel()
        if len(vm) < baseline_samples:
            continue
        baseline_trace = vm[:baseline_samples]
        peaks = find_ap_peaks(
            v_data=baseline_trace,
            sampling_rate=fs,
            cell_type=str(cell_type) if cell_type else 'MSN',
            custom_threshold=None,
        )
        rates.append(len(peaks) / baseline_sec)
    return float(np.mean(rates)) if rates else np.nan


def _parse_fi(fi_raw):
    """
    Parse F-I_curve as saved by F_I_Curved() in run_intermediate_structure.py.

    F_I_Curved() returns {25: rate, 50: rate, ..., 200: rate}.
    The HDF5 saver discards dict keys and saves only the values as a flat
    float array of length 8.  The current axis is reconstructed from the
    hardcoded i_list = range(25, 225, 25) in F_I_Curved().

    Returns (currents_pA, rates_hz) as sorted 1-D numpy arrays,
    or (None, None) if parsing fails.
    """
    if fi_raw is None:
        return None, None

    # Case A: dict still intact (not yet HDF5 round-tripped)
    if isinstance(fi_raw, dict):
        try:
            currents = np.array([float(k) for k in fi_raw.keys()])
            rates    = np.array([float(v) for v in fi_raw.values()])
            order    = np.argsort(currents)
            return currents[order], rates[order]
        except (TypeError, ValueError):
            return None, None

    # Case B: flat list or 1-D array of N floats (rates only after HDF5 save)
    if isinstance(fi_raw, (list, np.ndarray)):
        rates = np.asarray(fi_raw, dtype=float).ravel()
        n = len(rates)
        if n == 0:
            return None, None
        # Reconstruct current steps from the hardcoded i_list
        expected_currents = np.array(
            list(range(25, 25 * (n + 1), 25)), dtype=float)
        if len(expected_currents) != n:
            return None, None
        return expected_currents, rates

    return None, None


def _recompute_fi_from_sweeps(char_row, fs, baseline_sec=0.5):
    """
    Recompute F-I relationship from the raw Vm and current-injection arrays
    stored per sweep in the characterization row (fallback when stored
    F-I_curve is unrecoverable).

    Returns (currents_pA, rates_hz) sorted by current, or (None, None).
    """
    vm_raw  = char_row.get('Sweep_ws_Vm')
    cur_raw = char_row.get('Sweep_ws_Currentinjection')
    if vm_raw is None or cur_raw is None:
        return None, None

    vm_list  = safe_array_list(vm_raw)  if not isinstance(vm_raw,  list) else vm_raw
    cur_list = safe_array_list(cur_raw) if not isinstance(cur_raw, list) else cur_raw
    if len(vm_list) == 0 or len(cur_list) == 0:
        return None, None

    n_sweeps = min(len(vm_list), len(cur_list))
    inject_start = int(baseline_sec * fs)
    currents, rates = [], []

    for k in range(n_sweeps):
        vm  = np.asarray(vm_list[k],  dtype=float).ravel()
        cur = np.asarray(cur_list[k], dtype=float).ravel()
        if len(cur) == 0:
            continue
        step_cur = np.mean(cur[inject_start:]) * 1e12   # A -> pA
        cell_type = str(char_row.get('Cell_type_raw', 'MSN'))
        peaks = find_ap_peaks(v_data=vm, sampling_rate=fs,
                              cell_type=cell_type, custom_threshold=None)
        record_sec = (len(vm) - inject_start) / fs
        rate_hz = len(peaks) / record_sec if record_sec > 0 else 0.0
        currents.append(step_cur)
        rates.append(rate_hz)

    if len(currents) == 0:
        return None, None
    order = np.argsort(currents)
    return np.array(currents)[order], np.array(rates)[order]


from scipy.stats import kruskal

def kruskal_dunn_stats(groups_dict, p_adjust='bonferroni'):
    """
    Kruskal-Wallis omnibus test + Dunn's post-hoc for >2 groups.

    Parameters
    ----------
    groups_dict : dict {label: 1D array of values}
        One entry per group (e.g. {'D1': arr, 'D2': arr, 'CIN': arr}).
    p_adjust : str
        Multiple-comparison correction for Dunn's test
        ('bonferroni', 'holm', 'fdr_bh', etc.).

    Returns
    -------
    kw_stat : float        Kruskal-Wallis H statistic (np.nan if not computable)
    kw_p : float           Kruskal-Wallis omnibus p-value
    dunn_results : list of (labelA, labelB, p_adj, stars) tuples
                           Pairwise Dunn p-values (only if KW has >=2 groups
                           with >=2 samples each); empty list otherwise.
    """
    # Keep only groups with at least 2 non-nan values
    clean = {k: np.asarray(v)[~np.isnan(np.asarray(v))]
             for k, v in groups_dict.items()}
    clean = {k: v for k, v in clean.items() if len(v) >= 2}
    labels = list(clean.keys())

    if len(labels) < 2:
        return np.nan, np.nan, []

    # --- Kruskal-Wallis omnibus (scipy; always available) ---
    try:
        kw_stat, kw_p = kruskal(*[clean[k] for k in labels])
    except ValueError:
        return np.nan, np.nan, []

    from itertools import combinations

    # --- Post-hoc pairwise tests ---
    # Prefer Dunn's test (scikit_posthocs) when it is installed. If it is not
    # (it is not part of the default env), fall back to pairwise Mann-Whitney U
    # with the SAME multiple-comparison correction applied via statsmodels, or an
    # uncorrected Mann-Whitney as a last resort. The figure/stat still render.
    try:
        import scikit_posthocs as sp
        import pandas as pd
        values, group_labels = [], []
        for k in labels:
            values.extend(clean[k].tolist())
            group_labels.extend([k] * len(clean[k]))
        long_df = pd.DataFrame({'value': values, 'group': group_labels})
        dunn = sp.posthoc_dunn(long_df, val_col='value', group_col='group',
                               p_adjust=p_adjust)
        dunn_results = [
            (la, lb, dunn.loc[la, lb], stars_from_p(dunn.loc[la, lb]))
            for la, lb in combinations(labels, 2)
        ]
        return kw_stat, kw_p, dunn_results
    except ImportError:
        pass

    # Fallback: pairwise Mann-Whitney U (scipy), corrected if statsmodels is
    # present, otherwise raw p-values.
    pairs, raw_p = [], []
    for la, lb in combinations(labels, 2):
        try:
            _, p = mannwhitneyu(clean[la], clean[lb], alternative='two-sided')
        except ValueError:
            p = np.nan
        pairs.append((la, lb)); raw_p.append(p)

    adj_p = list(raw_p)
    try:
        from statsmodels.stats.multitest import multipletests
        finite = [i for i, p in enumerate(raw_p) if np.isfinite(p)]
        if finite:
            corrected = multipletests([raw_p[i] for i in finite],
                                      method=p_adjust)[1]
            for i, c in zip(finite, corrected):
                adj_p[i] = c
    except Exception:
        pass  # statsmodels absent / method unknown -> use raw p-values

    dunn_results = [(la, lb, p, stars_from_p(p))
                    for (la, lb), p in zip(pairs, adj_p)]
    return kw_stat, kw_p, dunn_results
def pairwise_stats(groups_dict, celltype_order):
    """All pairwise Mann-Whitney U tests between groups present in
    celltype_order. Returns list of (labelA, labelB, p, stars).

    Kept for backward compatibility with analysis_plotting.scatter_with_mean
    / _draw_brackets, which import this name. For >2-group omnibus testing
    use kruskal_dunn_stats instead."""
    from itertools import combinations
    results = []
    labels = [l for l in celltype_order if l in groups_dict]
    for la, lb in combinations(labels, 2):
        a = groups_dict[la][~np.isnan(groups_dict[la])]
        b = groups_dict[lb][~np.isnan(groups_dict[lb])]
        if len(a) >= 2 and len(b) >= 2:
            try:
                _, p = mannwhitneyu(a, b, alternative='two-sided')
            except ValueError:
                p = np.nan
        else:
            p = np.nan
        results.append((la, lb, p, stars_from_p(p)))
    return results
