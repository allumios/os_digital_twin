"""
Configuration for the digital twin.
Edit this file to match your structure. Other scripts read from here.
"""

# structure (EN AW-6082-T6 aluminium, Cosmos cert 3.1)
MASSES = [5.36, 5.36, 5.36]               # kg, bare floor plates; columns, clamps and sensors not included
E_MATERIAL = 70e9                          # Pa, from material certificate
COLUMN_DEPTH = 3.45e-3                     # m, caliper measurement
COLUMN_WIDTH = 25.4e-3                     # m, 1" flat bar from mill cert
N_COLUMNS = 4
STOREY_HEIGHTS = [0.1845, 0.1525, 0.1520] # m, ruler measurement

# geometric tolerances for uncertainty propagation
# E and mass are treated as fixed, following Bonney et al. (2022)
TOL_L = 0.5e-3    # m, ruler
TOL_D = 0.01e-3   # m, digital caliper
TOL_B = 0.1e-3    # m, mill cert

# data: one npz per session, made from the raw workbooks by convert_data.py
# columns of every record: t, table, floor 1, floor 2, floor 3
DATA_DIR = 'data'
SAMPLING_RATE = 2048.0
SESSIONS = {
    '2025-12-18': {'file': 'session_2025_12_18.npz'},
    '2026-01-12': {'file': 'session_2026_01_12.npz'},
}

# states of the frame in time order: (session, repetitions)
# the two January repetitions differ by 0.08 Hz in f1, so they are kept apart
STATES = {
    'Dec':    ('2025-12-18', (1, 2)),
    'Jan r1': ('2026-01-12', (1,)),
    'Jan r2': ('2026-01-12', (2,)),
}
CALIBRATION_STATE = 'Jan r1'    # the data called "Session 1" in the dissertation

# sensors: table, floor 1, floor 2, floor 3
# below 3 Hz all floors move with the table, but Ch1 and Ch3 read the opposite sign
SENSOR_SIGN = [1, -1, 1, -1]
SENSOR_RANGE = [0.4810, 4.7861, 5.1706, 4.9272]   # largest reading in all records (flat tops)

# length of the table command, s (column B of the workbooks); impact is a single pulse
COMMAND_LENGTH = {'free_vib': 15.0, 'sine_7hz': 30.0, 'sine_19hz': 30.0,
                  'sine_30hz': 30.0, 'impact': 0.0, 'eq': 40.95}

# free decay window, s after the table stops, the same for every record
DECAY_START = 0.3
DECAY_LENGTH = 2.0
# other defensible windows; the spread they cause goes into the uncertainty of f
WINDOW_STARTS = [0.2, 0.3, 0.5]
WINDOW_LENGTHS = [1.5, 2.0, 3.0]
MAX_REL_UNCERTAINTY = 1e-3      # a mode is used if u(f)/f of the single record is below this

# TMCMC settings
K_LO = 20000.0
K_HI = 150000.0
MAC_MIN = 0.90                  # prior support: model shapes must match the measured ones
NSAMPLES = 2000
TMCMC_BETA = 0.2
TMCMC_STEPS = 20                # Metropolis steps per chain and stage
SEED = 42
