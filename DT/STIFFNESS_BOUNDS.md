# Stiffness bounds with model error and floor mass

This note describes `storey_balance.py`, `decay_modes.py`, `coverage_study.py` and `run_stiffness_bounds.py`.
They are separate from the original pipeline and change none of its files.

## Result

Joint 95 % bounds, kN/m, with the full floor mass (about 5.7 to 6.1 kg, not the bare plate of 5.36 kg):

| State | k1 | k2 | k3 |
|---|---|---|---|
| January, both repeats ("Session 1") | 53.9 to 66.4 | 58.7 to 68.7 | 60.3 to 70.3 |
| January, repeat 1 | 55.9 to 66.4 | 58.7 to 68.7 | 60.3 to 70.3 |
| January, repeat 2 | 53.9 to 64.0 | 58.8 to 68.7 | 60.3 to 70.3 |
| December ("Session 2") | 57.9 to 68.4 | 59.4 to 69.4 | 60.5 to 70.4 |

The three storeys may have equal stiffness: the bounds overlap from 60.3 to 66.4 kN/m.
k1 fell by 4 to 8 % from December to January repeat 2. No change in k2 or k3 is detected.

## Method

Above each storey the inertia force of the floors must equal stiffness times drift:

```
w_n^2 * sum_{j>=i} m_j phi_jn = k_i (phi_in - phi_(i-1)n)
```

The table channel gives phi_0, so the base may move and no base model is needed. Three modes give three
values of every k_i. The balance itself is a known identification tool (see Fujita and Takewaki, 2016).

1. **Model error is measured, not assumed.** `eps0` is the smallest tolerance, as a share of the inertia forces,
   that lets one k_i satisfy all three modes. It is 1.2, 1.5 and 2.3 % for storeys 1 to 3. The set uses `2 eps0`:
   for equally strong modes this lets any single mode be the right one.
2. **Test scatter** enters as a Student t interval of each test mean, split over the nine equations.
3. **Floor mass** is an interval built from parts: plate 5.36 kg, column share 0.10 to 0.16 kg, clamps 0.18 to 0.24 kg,
   accelerometer 0.05 to 0.30 kg (not weighed).
4. **Sensor gains** are free within 0.5 % of the values calibrated on slow motion of the table.
5. A linear programme gives the smallest and largest k_i that satisfy everything. The answer is a set.
   No value inside it is called more probable than another.

Sets for different alpha are nested, so they form a consonant structure in the sense of Balch, Martin and Ferson (2019).
Only the scatter term carries a confidence level. Model error, mass and gain are bounds.

What makes the bounds wide, half-width in %, January repeat 1:

| Added in turn | k1 | k2 | k3 |
|---|---|---|---|
| model error | 2.4 | 2.9 | 2.3 |
| + test scatter | 5.1 | 3.9 | 3.5 |
| + sensor gain | 5.8 | 5.0 | 4.9 |
| + floor mass | 8.5 | 7.8 | 7.7 |

## Checks

**Session 2 against bounds from Session 1.** This is not a blind test: Session 2 had been studied before the method was written.

| Quantity | Published twin | Published centre, floor mass, new width | New bounds |
|---|---|---|---|
| Frequencies, Table 5.4 | 4 of 9 | | 9 of 9 |
| k from free decay, three modes | 3 of 9 | 4 of 9 | 8 of 9 |
| k from the earthquake record, 25 bands | 6 | 13 | 23 |

- The new frequency range is wide (+/- 3 % in modes 2 and 3). A plain t interval on the five Session 1 frequencies
  covers 7 of 9 and is much narrower. Use that one to predict frequencies; use the bounds for stiffness.
- Mass and gain are the same in both sessions. With both fixed, the bounds hold 6 of 9 and 18 of 25. The misses are high
  modes, and k1, which changed between the sessions.

**Simulated frames with a known answer** (`coverage_study.py`, 2400 frames with rotating joints, rocking foot, column mass,
gain drift; joint coverage of k1, k2, k3 at a nominal 95 %):

| Method | Joint coverage, % | Median half-width, % |
|---|---|---|
| fixed base, plate mass, frequencies only | 0.5 | 4 to 7 |
| mode shapes, test scatter only | 1.0 | 0.5 to 0.8 |
| set without mass and gain | 91.2 | 5 to 7 |
| set, tolerance 1 x eps0 | 88.8 | 7 to 8 |
| **set, tolerance 2 x eps0 (used)** | 99.9 | 9 to 12 |

The chosen set is conservative. The figures hold for the ranges in `coverage_study.RANGES`, which are assumptions.

**Second signal processing.** The modal values of the separate free-decay identification (pull request 3) give January bounds
of 54.0 to 66.3, 58.4 to 69.1 and 59.9 to 70.6 kN/m, within 0.4 kN/m of the table above.

## Limits

- An error that is the same in all three modes cannot be seen by comparing modes.
- Apparent stiffness rises by 3 to 7 % from 7 to 30 Hz in all storeys (12 % for k1 in December, where mode 3
  determines k1 poorly). The cause is not identified.
- The factor 2 on `eps0` is a choice. Factors 1 and 3 give about +/- 6 % and +/- 10 %.
- The gain calibration covers 1 to 3 Hz only. Nothing here checks the gains at 7 to 31 Hz, where the modes are. With 1 %
  instead of 0.5 % the January bounds become 53.7 to 66.9, 58.7 to 69.7 and 60.3 to 70.3 kN/m.
- Clamp and accelerometer masses are estimates. Weighing one complete floor would remove about a third of the width.
- Session dates come from the file names.

## Run

```
python run_stiffness_bounds.py [output folder]     # tables, three figures, simulated study, about 1 min
python decay_modes.py <January workbook> <December workbook>     # only to rebuild data/*.csv from raw records
python -m pytest tests/test_storey_balance.py
```

Needs numpy, scipy, matplotlib; openpyxl for `decay_modes.py`; pytest for the tests.

## References

Balch, M.S., Martin, R. and Ferson, S. (2019) 'Satellite conjunction analysis and the false confidence theorem',
*Proceedings of the Royal Society A*, 475, 20180565. https://doi.org/10.1098/rspa.2018.0565

de Angelis, M., Gray, A., Ferson, S. and Patelli, E. (2023) 'Robust online updating of a digital twin with imprecise
probability', *Mechanical Systems and Signal Processing*, 186, 109877. https://doi.org/10.1016/j.ymssp.2022.109877

Fujita, K. and Takewaki, I. (2016) 'Advanced system identification for high-rise building using shear-bending model',
*Frontiers in Built Environment*, 2, 29. https://doi.org/10.3389/fbuil.2016.00029
