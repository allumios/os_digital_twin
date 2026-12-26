"""Identification: synthetic records with known answers, no laboratory data needed."""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import SENSOR_RANGE
from signal_processing import identify, mac, summarise
from synthetic_check import COMMAND, SHAPES, fft_tail_peaks, synthetic_record

F = np.array([7.13, 20.94, 30.37])
Z = np.array([0.025, 0.0083, 0.004])


def record(seed=0, f=F, zeta=Z, **kw):
    return synthetic_record(np.random.default_rng(seed), f, zeta, **kw)


@pytest.fixture(scope='module')
def result():
    return identify(record(), COMMAND)


def test_table_stop_is_found():
    a = record(3)
    moving = np.abs(a[:, 1] - a[:, 1].mean()) > 0.4            # the last one is the jerk at the stop
    assert identify(a, COMMAND)['t_stop'] == pytest.approx(a[moving, 0].max(), abs=0.03)


def test_frequency_and_damping(result):
    assert np.all(np.abs(result['f'] - F) < 4 * result['u_f'] + 1e-3)
    assert np.allclose(result['zeta'], Z, rtol=0.05)


def test_frequency_is_not_tied_to_a_grid():
    """Steps of 0.01 Hz must come out as steps of 0.01 Hz. The FFT bins cannot do that."""
    shifts = np.arange(5) * 0.01
    a = [record(1, F + s) for s in shifts]
    new = np.array([identify(x, COMMAND)['f'][0] for x in a])
    old = np.array([fft_tail_peaks(x[:, 4], F)[0] for x in a])
    assert np.allclose(np.diff(new), 0.01, atol=0.003)
    assert np.abs(np.diff(old) - 0.01).max() > 0.008


def test_sensor_signs_give_the_true_shapes(result):
    phi = result['amp'][:, 1:].real
    assert np.all(mac(phi, SHAPES) > 0.999)
    flipped = phi * [1, -1, 1]                                 # floor 2 read with the wrong sign
    assert mac(flipped[0], SHAPES[0]) < 0.2


def test_saturated_record_is_not_used():
    a = record(2)
    t_stop = identify(a, COMMAND)['t_stop']
    q = (a[:, 0] > t_stop) & (a[:, 0] < t_stop + 0.6)
    a[q, 3] = SENSOR_RANGE[2]
    r = identify(a, COMMAND)
    assert r['clipped'] and not r['used'].any()


def test_record_without_decay_is_not_used():
    a = record(4, amplitude=(1e-3, 1e-3, 1e-3))
    assert not identify(a, COMMAND)['used'].any()


def test_state_mean_and_its_uncertainty():
    """u is the uncertainty of the mean, so it falls with the number of tests; s does not."""
    def fake(f):
        return {'used': np.ones(3, bool), 'f': np.full(3, f), 'zeta': np.full(3, 0.01),
                'f_windows': np.full((9, 3), f), 'amp': np.ones((3, 4), complex)}
    few = summarise({f'impact_r{i}': fake(v) for i, v in enumerate([7.0, 7.1] * 2)})
    many = summarise({f'impact_r{i}': fake(v) for i, v in enumerate([7.0, 7.1] * 8)})
    assert few['s'][0] == pytest.approx(np.std([7.0, 7.1] * 2, ddof=1))
    assert few['u'][0] == pytest.approx(few['s'][0] / 2)
    assert many['u'][0] < 0.5 * few['u'][0]


def test_earthquake_records_stay_out_of_the_mean():
    r = identify(record(), COMMAND)
    low = dict(r, f=r['f'] + 1.0)
    a = summarise({'impact_r1': r, 'free_vib_r1': r})
    b = summarise({'impact_r1': r, 'free_vib_r1': r, 'eq_r1': low})
    assert np.allclose(a['f'], b['f'])


