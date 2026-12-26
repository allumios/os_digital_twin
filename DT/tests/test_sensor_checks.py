"""Sensor gains and the storey balance by frequency band on a frame with a known answer."""
import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sensor_checks as sc
from config import MASSES
from run_response import FS, response

K = np.array([60e3, 64e3, 65e3])


def records(seconds=100.0):
    a = np.random.default_rng(0).standard_normal(int(seconds * FS))
    f = np.fft.rfftfreq(len(a), 1 / FS)
    a = np.fft.irfft(np.fft.rfft(a) * ((f > 0.5) & (f < 40)), len(a))
    return np.c_[a, response(K, 0.004, a)]


def test_band_balance_returns_the_stiffness(monkeypatch):
    monkeypatch.setattr(sc, 'FS', FS)
    for storey, lo, hi, k, coherence in sc.band_balance(records()):
        assert k == pytest.approx(K[storey - 1], rel=0.03)


def test_gains_from_earthquake(monkeypatch):
    monkeypatch.setattr(sc, 'FS', FS)
    monkeypatch.setattr(sc, 'K_OVER_M', K / MASSES)
    g = np.array([0.95, 1.02, 1.03])
    assert sc.gains_from_earthquake(records() * np.r_[1, g]) == pytest.approx(g, rel=0.004)
