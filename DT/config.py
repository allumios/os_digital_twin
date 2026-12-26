"""
Configuration of the digital twin.
Edit this file to match your structure. All other scripts read from here.
"""
import numpy as np

# --- frame (EN AW-6082-T6 aluminium) ----------------------------------------
E_MATERIAL = 70e9                         # Pa, design value for the alloy; the inspection certificate does not list E
COLUMN_DEPTH = 3.45e-3                    # m, bending direction, digital calliper (3.45, 3.45 and 3.46 mm)
COLUMN_WIDTH = 25.4e-3                    # m, 1 in flat bar, drawing
N_COLUMNS = 4
# Free length of the columns, m. Storeys 2 and 3: clear height between the floors, ruler.
# Storey 1: the clear height above the table is 184.5 mm, but the foot of the column is held
# between two angle brackets. The drawings put the bolt groups 7 in apart in every storey and
# a joint is 1 in deep, which leaves 152.4 mm.
COLUMN_LENGTHS = [0.1524, 0.1525, 0.1520]
FOOT_LIMITS = (0.1337, 0.1578)            # m, storey 1: down to the top of the brackets / to the upper bolt row
CLEAR_HEIGHT_1 = 0.1845                   # m, table surface to the underside of floor 1
FLOOR_HEIGHTS = [0.1970, 0.3748, 0.5526]  # m, mid-planes above the table, drawings

# --- floor mass, kg -----------------------------------------------------------
# 5.36 kg is written on every plate and is the plate alone: the drawing gives
# 12 x 10 x 1 in, about 5.3 kg. The parts bolted to it move with it.
PLATE = 5.36
COLUMN_MASS = 0.1239                                              # written on the columns, one 22 in column
COLUMNS = 4 * COLUMN_MASS / 22.0 * np.array([7.0, 7.0, 4.0])      # by tributary length
CLAMPS = (0.18, 0.24)                                             # four clamp plates with bolts, estimate
SENSOR = (0.045, 0.305)                                           # accelerometer, not weighed, and plate rounding
MASSES = PLATE + COLUMNS + np.mean(CLAMPS) + np.mean(SENSOR)      # 5.90, 5.90, 5.84

# --- tolerances of the geometry (uniform, module 5) -----------------------------
TOL_L = 0.5e-3    # m, ruler
TOL_D = 0.01e-3   # m, digital calliper
TOL_B = 0.1e-3    # m

# --- data ------------------------------------------------------------------------
# one npz per session, made from the workbooks by convert_data.py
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
CALIBRATION_STATE = 'Jan r1'
STATE_LABELS = {'Dec': 'December', 'Jan r1': 'January, repetition 1', 'Jan r2': 'January, repetition 2'}

# --- sensors: table, floor 1, floor 2, floor 3 -------------------------------------
# below 3 Hz all floors move with the table, but channels 1 and 3 read the opposite sign
SENSOR_SIGN = [1, -1, 1, -1]
SENSOR_GAIN = [1.0, 0.955, 1.024, 1.028]                # relative to the table sensor, see sensor_checks.py
SENSOR_GAIN_TOL = 0.005                                 # covers the seven calibrations at 1 to 3 Hz
SENSOR_RANGE = [0.4810, 4.7861, 5.1706, 4.9272]         # largest reading in all records (flat tops)

# length of the table command, s (column B of the workbooks); impact is a single pulse
COMMAND_LENGTH = {'free_vib': 15.0, 'sine_7hz': 30.0, 'sine_19hz': 30.0,
                  'sine_30hz': 30.0, 'impact': 0.0, 'eq': 40.95}

# --- free decay window, s after the table stops, the same for every record ----------
DECAY_START = 0.3
DECAY_LENGTH = 2.0
# other defensible windows; the spread they cause goes into the uncertainty of f
WINDOW_STARTS = [0.2, 0.3, 0.5]
WINDOW_LENGTHS = [1.5, 2.0, 3.0]
MAX_REL_UNCERTAINTY = 1e-3      # a mode is used if u(f)/f of the single record is below this
# A frequency is still good when a mode is weak, an amplitude ratio is not: the first mode
# of the 19 Hz tests is mixed with what is left of the table motion. Weaker modes are left
# out of shapes and table ratios. Largest floor amplitude, modes 1 to 3, sensor units.
MIN_AMPLITUDE = (0.30, 0.15, 0.15)

# --- TMCMC -----------------------------------------------------------------------------
K_LO = 20000.0                  # N/m, uniform prior; the box holds both solutions of the inverse problem
K_HI = 250000.0
MAC_MIN = 0.90                  # model shapes must match the measured ones, this selects one solution
NSAMPLES = 2000
TMCMC_BETA = 0.2
TMCMC_STEPS = 20                # Metropolis steps per chain and stage
SEED = 42

# --- prediction of the earthquake response ----------------------------------------------
FRAME_DAMPING = 0.004           # damping of the frame alone, all modes, see run_response.py
