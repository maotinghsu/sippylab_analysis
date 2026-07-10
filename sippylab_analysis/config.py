# -*- coding: utf-8 -*-
# AUTO-ASSEMBLED from Mao-Ting's source scripts. Function bodies are VERBATIM.
"""Shared constants - single source of truth."""

WS_FS = 20000
CAM0_FS = 200
CAM1_FS = 60

VM_GAIN = 10                # Vm amplifier gain. mV = raw_V * 1000/VM_GAIN = raw_V * 100
                            #   (matches the hardcoded '* 100' in ephys_processing.py)
LFP_GAIN = 100              # LFP amplifier gain. uV = raw_V * 1e6/LFP_GAIN = raw_V * 10000
                            #   (matches the behavior-loop 'analogScans[1] * 100000 / lfp_gain', lfp_gain=10)
LFP_RAW_MULTIPLIER = 100000 # the literal multiplier used in the behavior loop (with lfp_gain=10)

SOUND_IDX = {
    'GoNoGo': list(range(29, 32)),
    'Whitenoise': list(range(15, 19)),
    'Chords': list(range(2, 10)),
}
DB_MAP = {15: '80dB', 16: '70dB', 17: '60dB', 18: '50dB'}
TONE_MAP = {29: '5.6 kHz', 30: '11 kHz', 31: 'No tone'}

# Passive Chords stimulus -> label. Sound IDs 2..9 map in order to Chord 1..7
# (7 half-octave-spaced frequency bands) then 'No Chord' (ID 9 = catch/silent).
# Labels + kHz ranges follow the reference figure; edit here if the acquisition's
# ID<->band assignment differs. CHORD_LABELS gives the figure panel order.
CHORD_MAP = {
    2: 'Chord 1 (5.1-7.3 kHz)',
    3: 'Chord 2 (6.5-9.4 kHz)',
    4: 'Chord 3 (8.3-12 kHz)',
    5: 'Chord 4 (10.6-15.3 kHz)',
    6: 'Chord 5 (13.6-19.6 kHz)',
    7: 'Chord 6 (17.4-25 kHz)',
    8: 'Chord 7 (22.2-31.9 kHz)',
    9: 'No Chord',
}

# Figure panel order (loudest/first -> last) for the passive per-level panels.
WHITENOISE_LABELS = ['80dB', '70dB', '60dB', '50dB']
CHORD_LABELS = [CHORD_MAP[k] for k in sorted(CHORD_MAP)]

DEFAULT_BASELINE_SEC = 1.0
DEFAULT_RECORD_SEC = 2.0

CHAR_BASE_PERIOD = 0.5
CHAR_INJECT_PERIOD = 0.5
CHAR_POST_PERIOD = 1.0
CHAR_CURRENT_START = -200
CHAR_CURRENT_STEP = 25

DLC_P_CUTOFF = 0.6
DLC_JUMP_THRESHOLD = 25

MOVEMENT_THRESHOLD_Z = 3.0
MOVEMENT_MIN_ITI_SEC = 1.0
MOVEMENT_BASELINE_SEC = 0.2
MOVEMENT_BASELINE_THRESHOLD = 0.2

# Tone-exclusion window for SPONTANEOUS MOVEMENT (pupil / whisker_1 / face_2):
# a movement onset in [tone - PRE, tone + POST] is rejected as tone-evoked.
# Matches the Section 2.2 spontaneous-lick window (-0.3 .. +2.0 s).
SOUND_PRE_EXCLUSION_SEC = 0.3
SOUND_POST_EXCLUSION_SEC = 2.0

# State-transition rows that mark a state where a SOUND WAS ACTUALLY PLAYED, and
# therefore anchor a tone-exclusion window. CATCH TRIALS ARE DELIBERATELY ABSENT:
# on a catch trial no sound is delivered, so there is nothing to be evoked by and
# nothing to exclude — licks/movements there are spontaneous and must be KEPT.
# (Catch rows are still needed for trial structure + QC overlays; use the raw
# state_id for those, not this set.)
SOUND_PLAYED_STATES = ('Go', 'NoGo', 'Tone')

VALID_TONE_STATES = {'Go', 'NoGo', 'CatchGo', 'CatchTrial', 'Hit', 'Timeout', 'Tone'}
# Non-trial state-transition rows that must be filtered out before downstream
# analysis. `Lick` was added 2026-06-23 — the newer Python acquisition
# (maotinghsu/gonogo_task) writes an explicit `Lick` row to
# GoTone_StateTransitions.csv at EVERY detected lick (ITI loop, Go window, NoGo
# window), so left in they badly pollute trial grouping / alignment.
# `ITIProlonged` is kept for older Bonsai data; the new acquisition no longer
# emits it (the causing lick is captured by a `Lick` row instead). FalseAlarm is
# here for callers that treated it as 'unwanted'; if you need FalseAlarm trials,
# build a custom allowlist instead — see TRIAL_STATES in behavior_alignment.py.
UNWANTED_STATES = ['ManualReward', 'FalseAlarm', 'ITIProlonged', 'Joystick',
                   'Annotation', 'Lick']
