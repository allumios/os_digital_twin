"""
Check of the identification on synthetic records with known frequency and damping.
The decay fit is compared with the earlier method, which read the highest FFT bin
of the late tail.

    python synthetic_check.py
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
from config import SAMPLING_RATE, SENSOR_GAIN, SENSOR_SIGN
from signal_processing import fft_amp, identify

fs = SAMPLING_RATE
# floors 1 to 3 (columns) in modes 1 to 3 (rows), close to the measured shapes
SHAPES = np.array([[0.48, 0.82, 1.00], [1.00, 0.44, -0.80], [-0.80, 1.00, -0.44]])
COMMAND = 15.0


def synthetic_record(rng, f, zeta, amplitude=(0.9, 0.9, 0.6), noise=0.005, tail=12.7):
    """
    2 Hz table motion for 15 s, then the free decay of three modes. The position
    command is a sine cut at both ends, so the velocity jumps and the table jerks at
    the start and at the stop. Layout, signs and decay as in a free vibration test;
    the noise is the floor level measured in the last seconds of the records.
    """
    t0 = rng.uniform(2, 8)
    t1 = t0 + COMMAND
    t = np.arange(int((t1 + tail) * fs)) / fs
    on, after = (t >= t0) & (t < t1), t >= t1
    x = np.zeros((len(t), 4))
    x[on] = 0.17 * np.sin(4 * np.pi * (t[on] - t0))[:, None]
    for ti in (t0, t1):
        jerk = (t >= ti) & (t < ti + 0.03)
        x[jerk, 0] = 0.48 * np.sign(np.sin(2 * np.pi * 100 * (t[jerk] - ti)))
    ta = t[after] - t1
    for m in range(3):
        w = 2 * np.pi * f[m]
        q = amplitude[m] * np.exp(-zeta[m] * w * ta) * np.cos(
            w * np.sqrt(1 - zeta[m]**2) * ta + rng.uniform(0, 2 * np.pi))
        x[after, 1:] += q[:, None] * SHAPES[m]
        x[after, 0] += 0.04 * q
    band = butter(4, [2, 60], 'band', fs=fs, output='sos')
    n = sosfiltfilt(band, rng.standard_normal(x.shape), axis=0)
    x += noise * n / n.std()
    return np.column_stack([t, x * SENSOR_SIGN * np.array(SENSOR_GAIN)])


def fft_tail_peaks(floor3, expected):
    """
    The earlier method: tail after the last strong half second, cut to whole
    seconds, Hann window, highest FFT bin within 1 Hz of the expected frequency.
    """
    win, half = int(0.5 * fs), int(0.25 * fs)
    rms = np.array([np.std(floor3[i:i + win]) for i in range(0, len(floor3) - win, half)])
    start = np.where(rms > 0.25 * rms.max())[0][-1] * half / fs + 0.5
    n = int(len(floor3) / fs - start) * int(fs)
    f, a = fft_amp(floor3[-n:], fs)
    near = np.abs(f[:, None] - expected) < 1.0
    return f[np.argmax(np.where(near, a[:, None], 0.0), axis=0)]


def study(n=40, seed=0):
    """Errors of both methods over n records, Hz and relative damping error."""
    rng = np.random.default_rng(seed)
    new, old, damping, stated = [], [], [], []
    for _ in range(n):
        f = np.array([7.13, 20.94, 30.37]) + rng.uniform(-0.1, 0.1, 3)
        zeta = np.array([0.025, 0.0083, 0.004]) * rng.uniform(0.9, 1.1, 3)
        a = synthetic_record(rng, f, zeta)
        r = identify(a, COMMAND)
        new.append(r['f'] - f)
        stated.append(r['u_f'])
        damping.append(r['zeta'] / zeta - 1)
        old.append(fft_tail_peaks(a[:, 4], f) - f)
    return tuple(np.array(v) for v in (new, old, damping, stated))


if __name__ == '__main__':
    new, old, damping, stated = study()
    print(f"{len(new)} synthetic records, error of the identified frequency (Hz)")
    print(f"{'':<8}{'decay fit':^36}{'FFT bin of the tail':^26}")
    print(f"{'mode':<8}{'mean':>10}{'std':>10}{'stated u':>12}    {'mean':>10}{'std':>10}{'damping error':>18}")
    for m in range(3):
        print(f"{m + 1:<8}{new[:, m].mean():>10.4f}{new[:, m].std(ddof=1):>10.4f}{stated[:, m].mean():>12.4f}"
              f"    {old[:, m].mean():>10.4f}{old[:, m].std(ddof=1):>10.4f}"
              f"{100 * damping[:, m].mean():>9.2f} +/- {100 * damping[:, m].std(ddof=1):.2f} %")
