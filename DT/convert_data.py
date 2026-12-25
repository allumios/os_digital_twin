"""
Converts the shaking table workbooks (.xlsx) to one compressed .npz per session.

Every record is kept: both repetitions, all four channels, original units and
original signs. Sign and saturation are handled later, in signal_processing.py,
so the .npz files stay a plain copy of what the acquisition system wrote.

Usage:
    python convert_data.py <workbook of 18 Dec 2025> <workbook of 12 Jan 2026>

Output (folder DATA_DIR from config.py):
    session_2025_12_18.npz    7 records
    session_2026_01_12.npz   12 records
Array names are '<test>_r<repetition>', for example 'free_vib_r1'. Each array has
the columns t (s), table, floor 1, floor 2, floor 3.
"""
import os
import sys
import numpy as np
import openpyxl
from config import DATA_DIR, SESSIONS, SAMPLING_RATE

# sheet name (spaces and underscores ignored) -> test key used everywhere else
TEST_KEYS = {
    'freevibration': 'free_vib',
    'impacttest': 'impact',
    '1stfrequency': 'sine_7hz',
    '2ndfrequency': 'sine_19hz',
    '3rdfrequency': 'sine_30hz',
    'eq': 'eq',
}
# first column (0-based) of each repetition: time, Ch0, Ch1, Ch2, Ch3
REPETITION_COLUMNS = {1: 3, 2: 10}
CHANNELS = ('Ch0', 'Ch1', 'Ch2', 'Ch3')


def read_workbook(path):
    """Returns {record name: (N, 5) array} for every repetition in the workbook."""
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    records = {}
    for sheet in wb.sheetnames:
        key = TEST_KEYS.get(sheet.lower().replace(' ', '').replace('_', ''))
        if key is None:
            print(f"  sheet {sheet!r}: not a test record, left out")
            continue
        rows = list(wb[sheet].iter_rows(values_only=True))
        header = rows[0]
        for rep, c0 in REPETITION_COLUMNS.items():
            if len(header) <= c0 or header[c0] is None:
                continue
            if tuple(header[c0 + 1:c0 + 5]) != CHANNELS:
                raise ValueError(f"{sheet!r}, repetition {rep}: unexpected header {header}")
            block = [r[c0:c0 + 5] for r in rows[1:] if len(r) > c0 and r[c0] is not None]
            a = np.array(block, dtype=float)
            check_record(a, f"{sheet!r}, repetition {rep}")
            records[f'{key}_r{rep}'] = a
    wb.close()
    return records


def check_record(a, label):
    """A gap or a wrong sampling rate would shift every frequency, so stop on it."""
    if not np.isfinite(a).all():
        raise ValueError(f"{label}: empty cells inside the record")
    expected = np.arange(len(a)) / SAMPLING_RATE
    if np.max(np.abs(a[:, 0] - expected)) > 1e-6:
        raise ValueError(f"{label}: time column is not uniform at {SAMPLING_RATE:g} Hz")


def main(paths):
    os.makedirs(DATA_DIR, exist_ok=True)
    for (date, session), path in zip(SESSIONS.items(), paths):
        print(f"{date}: {path}")
        records = read_workbook(path)
        # single precision keeps 7 digits, about 1000 times finer than the sensor noise
        np.savez_compressed(os.path.join(DATA_DIR, session['file']),
                            **{k: a.astype(np.float32) for k, a in records.items()})
        for name, a in records.items():
            print(f"  {name:<14} {len(a):>7} samples  {len(a)/SAMPLING_RATE:>5.1f} s")
        print(f"  {len(records)} records -> {session['file']}")


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1:])
