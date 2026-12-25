"""
Modal data for storey_balance.py from the raw workbooks.

    python decay_modes.py <January workbook> <December workbook>

Writes data/storey_balance_modes.csv   free decay after the table stops, 16 records
       data/storey_balance_gains.csv   gains of the floor sensors relative to the table sensor
       data/storey_balance_eq.csv      earthquake records, storey balance by frequency band
All table and floor channels are read (Ch0 to Ch3, both repetitions).
"""
import csv
import os
import sys
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import csd, welch
from storey_balance import GAIN, HERE, M_MID, REF

FS = 2048.0
SIGN = np.array([1, -1, 1, -1.0])               # Ch1 and Ch3 are mounted against Ch0 and Ch2
CLIP = (0.481, 4.79, 5.17, 4.93)                # full scale seen in the records
START, LENGTH = 0.3, 2.0                        # decay window after the table stops, s
FIRST_COLUMN = {1: 4, 2: 11}                    # Ch0 of repetition 1 and 2
K_OVER_M = (10400.0, 10850.0, 10800.0)          # storeys 1 to 3, 1/s^2
BANDS = [(3, 5), (5, 6.5), (6.5, 7.7), (7.7, 9), (9, 11), (19.5, 20.5), (20.5, 21.5),
         (21.5, 23), (27, 29), (29, 30), (30, 31), (31, 33)]


def read_workbook(path):
    """{(sheet, repetition): samples x 4 channels}"""
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    out = {}
    for name in wb.sheetnames:
        if name.startswith('Sheet'):
            continue
        rows = [[v if isinstance(v, (int, float)) else np.nan for v in r] for r in wb[name].iter_rows(values_only=True)]
        width = max(map(len, rows))
        a = np.array([r + [np.nan] * (width - len(r)) for r in rows])
        for rep, c in FIRST_COLUMN.items():
            if width < c + 4:
                continue
            x = a[:, c:c + 4]
            x = x[~np.isnan(x).any(1)]
            if len(x) > 1000:
                out[name.strip().replace('_', ' '), rep] = x * SIGN
    return out


def table_motion(ch0):
    """Start and stop of the table, s."""
    w = int(0.05 * FS)
    rms = ch0[:len(ch0) // w * w].reshape(-1, w).std(1)
    on = np.where(rms > 0.2 * rms.max())[0]
    return on[0] * w / FS, (on[-1] + 1) * w / FS


def fit_decay(x, f0=(7.15, 20.9, 30.4), z0=(0.02, 0.008, 0.005)):
    """
    Three decaying sinusoids with common frequencies and damping in all floor channels.
    Amplitudes are eliminated by linear least squares; the table channel is projected afterwards.
    """
    t = np.arange(len(x)) / FS
    y = (x[:, 1:] - x[:, 1:].mean(0)) / x[:, 1:].std(0)

    def basis(p):
        cols = [np.ones_like(t)]
        for f, z in zip(p[:3], p[3:]):
            w = 2 * np.pi * f
            e, wd = np.exp(-z * w * t), w * np.sqrt(1 - z * z)
            cols += [e * np.cos(wd * t), e * np.sin(wd * t)]
        return np.stack(cols, 1)

    def misfit(p):
        q, _ = np.linalg.qr(basis(p))
        return (y - q @ (q.T @ y)).ravel()

    r = least_squares(misfit, np.r_[f0, z0], x_scale=np.r_[[0.05] * 3, [0.002] * 3],
                      bounds=([6.2, 19.5, 29, 1e-4, 1e-4, 1e-4], [8, 22.5, 32, 0.08, 0.05, 0.05]))
    c = np.linalg.lstsq(basis(r.x), x, rcond=None)[0]
    amp = np.array([c[1 + 2 * n] - 1j * c[2 + 2 * n] for n in range(3)])
    return r.x[:3], r.x[3:], amp


def rigid_factor(f):
    """
    Floor / table motion well below resonance. It is not 1: at 2 Hz the frame already
    amplifies by 4 to 9 %. Only k/m enters; it is the mode 1 value of storey_balance.py.
    """
    a, b, c = K_OVER_M
    K = np.array([[a + b, -b, 0], [-b, b + c, -c], [0, -c, c]])
    return np.linalg.solve(K - (2 * np.pi * f) ** 2 * np.eye(3), K @ np.ones(3))


def write(name, header, rows):
    with open(os.path.join(HERE, 'data', name), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def main(january, december):
    records = {('Jan%d' % r, s, r): x for (s, r), x in read_workbook(january).items()}
    records.update({('Dec', s, r): x for (s, r), x in read_workbook(december).items()})
    modes, gains, eq = [], [], []
    for (state, sheet, rep), x in records.items():
        c = x - x.mean(0)
        t_on, t_off = table_motion(c[:, 0])
        if sheet == 'EQ':
            n = int(10 * FS)
            f, pxx = welch(c[:, 0], FS, nperseg=n)
            q = (f >= 1.0) & (f <= 3.0)
            T = np.array([rigid_factor(v) for v in f[q]])
            g = [(csd(c[:, 0], c[:, j], FS, nperseg=n)[1].real[q] * T[:, j - 1]).sum() / (pxx[q] * T[:, j - 1] ** 2).sum()
                 for j in (1, 2, 3)]
            gains.append([state, sheet, rep, '1-3 Hz'] + [round(v, 4) for v in g])
            a = c / GAIN
            n = int(8 * FS)
            for i in range(3):
                d = a[:, i + 1] - a[:, i]
                v = (M_MID[i:] * a[:, i + 1:]).sum(1)
                f, pdd = welch(d, FS, nperseg=n)
                pvv, pdv = welch(v, FS, nperseg=n)[1], csd(d, v, FS, nperseg=n)[1]
                w2 = (2 * np.pi * f) ** 2
                for lo, hi in BANDS:
                    q = (f >= lo) & (f < hi)
                    k = (w2 * pdv.real)[q].sum() / pdd[q].sum()
                    coh = abs(pdv[q].sum()) ** 2 / pdd[q].sum() / pvv[q].sum()
                    eq.append([state, i + 1, lo, hi, round(k, 1), round(coh, 4)])
            continue
        if sheet == 'Free Vibration':                         # steady 2 Hz sine before the stop
            s = c[int((t_on + 3) * FS):int((t_off - 2) * FS)]
            e = np.exp(-2j * np.pi * 2.0 * np.arange(len(s)) / FS) * np.hanning(len(s))
            r = (s * e[:, None]).sum(0)
            gains.append([state, sheet, rep, '2 Hz'] + [round(v, 4) for v in (r[1:] / r[0]).real / rigid_factor(2.0)])
        i0 = int((t_off + START) * FS)
        w = x[i0:i0 + int(LENGTH * FS)]
        clipped = int(any((np.abs(x[i0:, j]) >= 0.985 * CLIP[j]).any() for j in (1, 2, 3)))
        fr, ze, amp = fit_decay(w)
        for m in range(3):
            p = amp[m] / amp[m][REF[m]]
            modes.append([state, sheet, rep, m + 1, round(fr[m], 4), round(100 * ze[m], 3), round(abs(amp[m][1:]).max(), 4), clipped]
                         + [round(v, 5) for v in p.real] + [round(v, 5) for v in p.imag])
    write('storey_balance_modes.csv', ['state', 'test', 'rep', 'mode', 'f_hz', 'zeta_pct', 'amplitude', 'clipped']
          + [f'phi{j}' for j in range(4)] + [f'im{j}' for j in range(4)], modes)
    write('storey_balance_gains.csv', ['state', 'test', 'rep', 'range', 'g1', 'g2', 'g3'], gains)
    write('storey_balance_eq.csv', ['state', 'storey', 'f_lo', 'f_hi', 'k_apparent', 'coherence'], eq)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
