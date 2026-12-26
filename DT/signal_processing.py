"""
Signal processing: from the raw records to frequencies, damping and mode shapes.

All values come from the free decay after the table stops. Three decaying
sinusoids are fitted to the three floor channels at once, so the result is not
tied to the grid of an FFT.
"""
import csv
import os
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import butter, decimate, sosfiltfilt
from config import (COMMAND_LENGTH, DATA_DIR, DECAY_LENGTH, DECAY_START,
                    MAX_REL_UNCERTAINTY, MIN_AMPLITUDE, SAMPLING_RATE, SENSOR_GAIN,
                    SENSOR_RANGE, SENSOR_SIGN, SESSIONS, STATES, WINDOW_LENGTHS,
                    WINDOW_STARTS)

DECIMATION = 8                          # 2048 Hz -> 256 Hz, modes are below 31 Hz
FS_FIT = SAMPLING_RATE / DECIMATION
N_BOOT = 60                             # noise resamples for the uncertainty of one record
F_START = (7.1, 20.9, 30.4)             # starting point of the fit, Hz
Z_START = (0.02, 0.008, 0.005)
FIT_LOWER = [6.2, 19.5, 29.0, 1e-4, 1e-4, 1e-4]
FIT_UPPER = [8.0, 22.5, 32.0, 0.08, 0.05, 0.05]


# reading

def load_session(date):
    """All records of a session: {name: (N, 5) array}, see convert_data.py."""
    path = os.path.join(DATA_DIR, SESSIONS[date]['file'])
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing, make it with convert_data.py")
    with np.load(path) as z:
        return {name: z[name].astype(float) for name in z.files}


def load_states():
    """Records grouped by state of the frame: {state: {name: (N, 5) array}}."""
    sessions = {date: load_session(date) for date in SESSIONS}
    return {state: {name: a for name, a in sessions[date].items()
                    if int(name[-1]) in repetitions}
            for state, (date, repetitions) in STATES.items()}


def correct_channels(a):
    """Table and floors with the signs and gains of the sensors corrected, (N, 4)."""
    return a[:, 1:] * SENSOR_SIGN / SENSOR_GAIN


# where the free decay starts

def table_times(table, command_length):
    """
    Start and stop of the table motion, s.
    The start is where the table begins to move. The stop is the last strong
    high-frequency event (above 60 Hz) of the actuator within 0.5 s of the
    planned end. The level of the table signal alone does not show the stop,
    because the frame keeps shaking the table afterwards.
    """
    fs = SAMPLING_RATE
    x = table - np.mean(table)
    w = int(0.01 * fs)
    rms = x[:len(x) // w * w].reshape(-1, w).std(axis=1)
    start = np.argmax(rms > 0.1 * rms.max()) * w / fs
    high = np.abs(sosfiltfilt(butter(4, 60, 'high', fs=fs, output='sos'), x))
    i0 = max(0, int((start + command_length - 0.5) * fs))
    part = high[i0:int((start + command_length + 0.5) * fs)]
    return start, (i0 + np.where(part > 0.5 * part.max())[0][-1]) / fs


def last_saturated(floors):
    """Time of the last floor sample at the sensor limit, s, or None."""
    hit = np.any(np.abs(floors) >= 0.998 * np.array(SENSOR_RANGE[1:]), axis=1)
    return np.where(hit)[0][-1] / SAMPLING_RATE if hit.any() else None


# fit of the free decay

def _basis(p, t):
    w = 2 * np.pi * p[:3]
    decay = np.exp(-np.outer(t, p[3:] * w))
    phase = np.outer(t, w * np.sqrt(1 - p[3:]**2))
    return np.hstack([np.ones((len(t), 1)), decay * np.cos(phase), decay * np.sin(phase)])


def fit_decay(x, fs, start=(*F_START, *Z_START)):
    """
    Three decaying sinusoids with common f and zeta in all floor channels.
    x has the columns table, floor 1, floor 2, floor 3. The amplitudes follow
    from linear least squares, only f and zeta are iterated. The table channel
    does not take part in the search, its amplitudes are read off afterwards.
    Returns f (Hz), zeta, complex amplitudes (mode, channel), fitted signal.
    """
    t = np.arange(len(x)) / fs
    y = x[:, 1:] - x[:, 1:].mean(axis=0)
    y = y / y.std(axis=0)

    def misfit(p):
        a = _basis(p, t)
        return (y - a @ np.linalg.solve(a.T @ a, a.T @ y)).ravel()

    r = least_squares(misfit, np.clip(start, FIT_LOWER, FIT_UPPER),
                      x_scale=[0.05] * 3 + [0.002] * 3, bounds=(FIT_LOWER, FIT_UPPER))
    a = _basis(r.x, t)
    c = np.linalg.lstsq(a, x, rcond=None)[0]
    return r.x[:3], r.x[3:], c[1:4] - 1j * c[4:7], a @ c


def fit_uncertainty(x, fs, f, zeta, fitted, n=N_BOOT, seed=0):
    """
    Standard uncertainty of f and zeta of one record.
    The residual of the fit is taken as the noise. Copies with the same spectrum
    and random phases are added to the fitted signal and the fit is repeated.
    The fit also absorbs noise at the modal frequencies, which leaves gaps in the
    residual spectrum. They are filled up to the level found 1 to 3 Hz away.
    """
    rng = np.random.default_rng(seed)
    spectrum = np.fft.rfft(x - fitted, axis=0)
    bins = np.fft.rfftfreq(len(x), 1 / fs)
    for fm in f:
        away = np.abs(bins - fm)
        near, ring = away < 1.0, (away >= 1.0) & (away < 3.0)
        level = np.sqrt(np.mean(np.abs(spectrum[ring])**2, axis=0))
        size = np.maximum(np.abs(spectrum[near]), 1e-12)
        spectrum[near] *= np.maximum(level / size, 1.0)
    out = []
    for _ in range(n):
        turn = np.exp(2j * np.pi * rng.random(len(spectrum)))
        turn[0] = 1.0
        if len(x) % 2 == 0:
            turn[-1] = 1.0
        noise = np.fft.irfft(spectrum * turn[:, None], len(x), axis=0)
        fb, zb, _, _ = fit_decay(fitted + noise, fs, (*f, *zeta))
        out.append([*fb, *zb])
    s = np.std(out, axis=0, ddof=1)
    return s[:3], s[3:]


def identify(record, command_length):
    """Frequencies, damping and shapes of one record, with all the checks."""
    floors_raw = record[:, 2:]
    t_start, t_stop = table_times(record[:, 1], command_length)
    saturated = last_saturated(floors_raw)
    x = decimate(correct_channels(record), DECIMATION, axis=0, ftype='fir', zero_phase=True)

    def window(start, length):
        i = int(round((t_stop + start) * FS_FIT))
        n = int(length * FS_FIT)
        if i + n > len(x):
            raise ValueError("the record ends inside the decay window")
        return x[i:i + n]

    w = window(DECAY_START, DECAY_LENGTH)
    f, zeta, amp, fitted = fit_decay(w, FS_FIT)
    u_f, u_zeta = fit_uncertainty(w, FS_FIT, f, zeta, fitted)
    clipped = saturated is not None and saturated > t_stop + min(WINDOW_STARTS)
    f_windows = np.array([fit_decay(window(s, n), FS_FIT, (*f, *zeta))[0]
                          for s in WINDOW_STARTS for n in WINDOW_LENGTHS])
    return {
        't_start': t_start, 't_stop': t_stop, 'saturated_until': saturated,
        'clipped': clipped, 'f': f, 'zeta': zeta, 'u_f': u_f, 'u_zeta': u_zeta,
        'amp': amp, 'f_windows': f_windows,
        'used': (u_f <= MAX_REL_UNCERTAINTY * f) & (not clipped),
    }


def identify_all(states):
    """{state: {record name: result of identify}}"""
    return {state: {name: identify(a, COMMAND_LENGTH[name[:-3]]) for name, a in records.items()}
            for state, records in states.items()}


# from single records to a state of the frame

def summarise(results):
    """
    Mean frequency of one state and its uncertainty, per mode.
      s         scatter between tests (sample standard deviation, n - 1)
      u_window  change of the mean when the decay window is moved
      u         standard uncertainty of the mean, sqrt(s^2 / n + u_window^2)
      shape     mean of table and floors over the tests in which the mode is strong,
                largest floor = 1; u_shape is the standard uncertainty of the real part
    The earthquake records are left out: mode 1 starts there from an amplitude of
    0.02 instead of 0.2 to 2.0, and the frequencies depend on amplitude.
    """
    tests = {name: r for name, r in results.items() if not name.startswith('eq')}
    out = {key: np.full(3, np.nan) for key in ('f', 's', 'u_window', 'u', 'zeta', 's_zeta')}
    out['n'] = np.zeros(3, int)
    out['shape'] = np.full((3, 4), np.nan, complex)
    out['u_shape'] = np.full((3, 4), np.nan)
    for m in range(3):
        good = [r for r in tests.values() if r['used'][m]]
        n = out['n'][m] = len(good)
        if n < 2:
            raise ValueError(f"mode {m + 1}: only {n} usable test(s) in this state")
        f = np.array([r['f'][m] for r in good])
        z = np.array([r['zeta'][m] for r in good])
        out['f'][m], out['s'][m] = f.mean(), f.std(ddof=1)
        out['zeta'][m], out['s_zeta'][m] = z.mean(), z.std(ddof=1)
        out['u_window'][m] = np.mean([r['f_windows'][:, m] for r in good], axis=0).std(ddof=1)
        out['u'][m] = np.hypot(out['s'][m] / np.sqrt(n), out['u_window'][m])
        shapes = np.array([normalise(r['amp'][m]) for r in good
                           if np.abs(r['amp'][m][1:]).max() >= MIN_AMPLITUDE[m]])
        out['shape'][m] = shapes.mean(axis=0)
        out['u_shape'][m] = shapes.real.std(axis=0, ddof=1) / np.sqrt(len(shapes))
    return out


def normalise(amp):
    """Divides by the largest floor amplitude, so the shape is real apart from damping."""
    return amp / amp[1:][np.argmax(np.abs(amp[1:]))]


def mac(p1, p2):
    """Modal Assurance Criterion of real shapes; the last axis runs over the floors."""
    return np.sum(p1 * p2, -1)**2 / (np.sum(p1**2, -1) * np.sum(p2**2, -1))


# table of modal values, written by run_digital_twin.py and read by the other scripts

MODES_CSV = 'output/identified_modes.csv'
CHANNELS = ('table', 'fl1', 'fl2', 'fl3')


def read_modes(path=MODES_CSV):
    """One dictionary per record and mode. shape: table and floors 1 to 3, complex."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} is missing, run run_digital_twin.py first")
    out = []
    with open(path, newline='') as fh:
        for r in csv.DictReader(fh):
            out.append({'state': r['state'], 'test': r['test'], 'rep': int(r['rep']),
                        'mode': int(r['mode']), 'f': float(r['f_hz']), 'zeta': float(r['zeta']),
                        'used': r['used_in_mean'] == '1', 'clipped': r['saturated_in_window'] == '1',
                        'amplitude': float(r['amplitude']),
                        'shape': np.array([float(r[f'{c}_re']) + 1j * float(r[f'{c}_im'])
                                           for c in CHANNELS])})
    return out


# spectra, for plots only

def fft_amp(sig, fs, fmax=40.0):
    """Single-sided amplitude spectrum, Hann window, full record."""
    w = np.hanning(len(sig))
    a = 2.0 * np.abs(np.fft.rfft((sig - np.mean(sig)) * w)) / np.sum(w)
    f = np.fft.rfftfreq(len(sig), 1.0 / fs)
    return f[f <= fmax], a[f <= fmax]


def psd(sig, fs, fmax=40.0):
    """Power spectral density, Hann window, full record."""
    w = np.hanning(len(sig))
    p = 2.0 * np.abs(np.fft.rfft((sig - np.mean(sig)) * w))**2 / (fs * np.sum(w**2))
    f = np.fft.rfftfreq(len(sig), 1.0 / fs)
    return f[f <= fmax], p[f <= fmax]
