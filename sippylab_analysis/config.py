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
DB_MAP = {15: '90dB', 16: '75dB', 17: '60dB', 18: '45dB'}
TONE_MAP = {29: '5.6 kHz', 30: '11 kHz', 31: 'No tone'}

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
