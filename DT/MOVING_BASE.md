# Moving base

`forward_model.py` fixes the bottom columns to a point that does not move. The
table sensor shows that the table follows the frame during the free decay. This
extension lets the base move and tests what that does to k1, k2 and k3. The
original pipeline is not changed.

```bash
cd DT
python run_moving_base.py      # results below, under a minute
python -m pytest tests         # 20 checks, about 10 s
```

| File | Content |
| --- | --- |
| `base_model.py` | forward model: measured base motion, base rotation, table as a degree of freedom |
| `base_updating.py` | likelihood with frequencies and mode shapes, seven model classes, evidence |
| `run_moving_base.py` | comparison for the three states of the frame, earthquake check, sensitivity, figure |
| `data/identified_modes.csv` | modal values of 19 records, early free decay, output of the revised signal processing |
| `data/storey_balance_modes.csv` | the same records identified with another routine |
| `data/storey_balance_eq.csv` | storey force / drift by frequency band, earthquake records |

## Model

In one mode every quantity varies as exp(iωt). With total floor displacements
**u**, base translation x₀ and base rotation θ:

- drift of storey i: dᵢ = uᵢ − uᵢ₋₁ − (hᵢ − hᵢ₋₁) θ, with u₀ = x₀
- base rotation: θ = c_rock · Σ hᵢ mᵢ ω² uᵢ
- frame on its base: **u** = ω² **F M u** + **1** x₀, with **F** = **K**⁻¹ + c_rock **h hᵀ**

The ratio p = x₀ / u_ref is measured, so **(I − 1 p eᵀ) u = ω² F M u** is an
eigenvalue problem without new unknowns. To first order

f = f_fixed · √(1 − Γp), Γ = Σmu / Σmu²

The real part of p lowers the frequency. A negative imaginary part (the base
lags) adds the damping ζ ≈ −½ Γ Im p.

Data in each state: 3 frequencies and 6 amplitude ratios, 9 values. The original
likelihood uses 3 values for 3 unknowns and cannot reject a wrong model.

## Floor mass

The 5.36 kg used by the original pipeline is written on the plates, so it is the
bare plate. This extension adds the columns (123.9 g noted for a 22 in column),
the clamps (0.21 kg) and the sensor (0.175 kg). The last two are estimates.
Result: 5.90 / 5.90 / 5.84 kg. All stiffnesses are proportional to the mass, so
they are about 10 % higher than with bare plates. The ratios change little.

## Result

Stiffness k1 / k2 / k3 in kN/m.

| | Dec | Jan, repeat 1 | Jan, repeat 2 |
| --- | --- | --- | --- |
| 3 frequencies, fixed base | 56.9 / 64.3 / 73.2 | 56.2 / 61.3 / 74.7 | 54.3 / 60.8 / 74.9 |
| 3 frequencies, measured table motion | 60.1 / 66.9 / 69.1 | 58.8 / 64.6 / 70.0 | 56.7 / 64.4 / 70.1 |
| with shapes, `table+rock` | 65.6 / 68.1 / 65.5 | 64.4 / 66.7 / 65.7 | 61.8 / 66.7 / 65.8 |
| with shapes, `table+soft` | 65.9 / 68.0 / 65.3 | 64.5 / 66.7 / 65.5 | 62.0 / 66.6 / 65.6 |
| with shapes, `table+freq` | 66.1 / 66.5 / 64.8 | 64.8 / 65.2 / 65.0 | 62.3 / 65.2 / 65.0 |
| with shapes, `table+mass` | 63.9 / 69.9 / 69.7 | 62.6 / 68.5 / 69.9 | 60.1 / 68.5 / 70.0 |

Ratio k3 / k1:

| | Dec | Jan, repeat 1 | Jan, repeat 2 |
| --- | --- | --- | --- |
| 3 frequencies, fixed base | 1.29 | 1.33 | 1.38 |
| 3 frequencies, measured table motion | 1.15 | 1.19 | 1.24 |
| with shapes, equal masses (three classes) | 0.98 to 1.00 | 1.00 to 1.02 | 1.04 to 1.06 |
| with shapes, `table+mass` | 1.09 | 1.12 | 1.16 |

Joint fits, all states at once with shared extra parameters, χ² and p-value. The
result depends on how well the sensor gains are known, so both cases are shown.

| Class | Extra parameters | dof | gain 1 % | gain 0.5 % | gain 0.5 %, other routine |
| --- | --- | --- | --- | --- | --- |
| `fixed` | none | 18 | 1394, 0 | 1415, 0 | 1349, 0 |
| `table` | none | 18 | 191, 0 | 199, 0 | 269, 0 |
| `fixed+mass` | m2/m1 = 1.09, m3/m1 = 1.12 | 16 | 49, 4·10⁻⁵ | 96, 0 | 88, 0 |
| `table+rock` | c_rock = 7.6·10⁻⁶ rad/(N m) | 17 | 33, 0.01 | 41, 0.001 | 41, 0.001 |
| `table+freq` | b = 0.041 | 17 | 22, 0.17 | 30, 0.03 | 28, 0.04 |
| `table+soft` | mode 1 softer by 6 % | 17 | 18, 0.40 | 28, 0.05 | 24, 0.11 |
| `table+mass` | m2/m1 = 1.05, m3/m1 = 1.07 | 16 | 21, 0.19 | 42, 4·10⁻⁴ | 38, 0.001 |

- The measured table motion alone closes 35 to 45 % of the gap between k1 and k3.
- With the mode shapes and equal floor masses, k1 and k3 agree within 2 % in
  December and in the first January repeat. In the second repeat 4 to 6 % is
  left. It comes from k1, which falls by 5 to 6 % from December, while k3 stays
  within 0.5 % and k2 falls by about 2 %.
- This depends on the floor masses. With gains known to 1 % the modal data alone
  do not exclude `table+mass`, where k3 / k1 stays at 1.09 to 1.16. The class
  fails if the gains are known to 0.5 %. The gains were calibrated at 1 to 3 Hz
  only, so 0.5 % is not proven at the modal frequencies, 7 to 31 Hz. The argument
  against this class is therefore the known weights, which allow a ratio of at
  most about 1.04. Clamps and sensors have not been weighed.
- With equal masses, mode 1 needs 5 to 6 % less stiffness than modes 2 and 3.
  `table+soft` states this without explaining it. The cause is not identified.
- Independent check of the damping: it is not used in any fit. The measured table
  motion alone gives ζ1 = 2.6 % (± 0.2 to 0.4), the records give 2.6 to 2.7 %.
  The table therefore takes nearly all of the mode 1 damping.
- As a degree of freedom the table behaves like 64 kg on 0.46 MN/m with a damper
  of 12 kN s/m. With k from `table+rock` this gives f1 within 1.1 % and f2, f3
  within 0.1 %. It is a first approximation, one table for all states.

### Small amplitude

The January earthquake records end with a small free decay, about 0.02 in sensor
units against 0.55 to 2 in the other tests. No fit uses it. "Softer" is the loss
of stiffness needed in mode 1 after the measured table motion is included.

| Mode 1 | f1, Hz | Table ratio | Softer | ζ1 measured | ζ1 from the table |
| --- | --- | --- | --- | --- | --- |
| repeat 1, three tests | 7.12 to 7.14 | 0.033 − 0.028i to 0.034 − 0.043i | 5.1 to 5.4 % | 2.5 to 3.1 % | 1.8 to 2.7 % |
| repeat 1, end of earthquake | 7.19 | 0.028 − 0.022i | 4.2 % | 1.6 % | 1.4 % |
| repeat 2, three tests | 7.04 to 7.08 | 0.032 − 0.031i to 0.033 − 0.042i | 4.3 to 5.8 % | 2.6 to 3.2 % | 1.9 to 2.6 % |
| repeat 2, end of earthquake | 7.15 | 0.028 − 0.023i | 3.2 % | 1.7 % | 1.4 % |

At small amplitude the table follows the frame less and the damping falls with
it. This supports the damping check above. The softness of mode 1 falls by about
1 %, so a small part of it depends on amplitude and most of it does not.

### Earthquake records

Storey force divided by drift in frequency bands, 90 values with coherence of at
least 0.95. None of them is used above.

| Class | Scatter | Extra parameter | k3 / k1, three states |
| --- | --- | --- | --- |
| `table` | 3.2 % | none | 0.99, 1.03, 1.07 |
| `table+rock` | 2.4 % | c_rock = 5.5·10⁻⁶ rad/(N m) | 1.01, 1.04, 1.09 |
| `table+freq` | 2.1 % | b = 0.038 | 0.99, 1.02, 1.07 |

The ratios agree with the free decay of the same class to within 0.03. The exponent b is nearly the
same (0.038 and 0.041). This does not prove a power law: the values are almost
flat from 3 to 11 Hz and higher near 20 Hz.

## Limits

- `identified_modes.csv` is a copy. Replace it when the signal processing changes.
- The two data sets come from the same records, so they test the identification,
  not the experiment.
- The rotation of the base was not measured. The heights come from drawings.
- The tolerances (0.15 % for frequencies, 0.004 for ratios, 1 % for sensor gains)
  are assumptions. They decide the χ² values. The stiffnesses change by at most
  0.3 kN/m when the tolerances are halved or doubled.
- A floor 1 that is 2 % lighter lowers k1 by about 2 kN/m and raises k3 / k1 by
  about 0.03. The complete floors have not been weighed.

Laboratory checks that would settle the open points:

1. Weigh floors 1 and 3 complete, with clamps and sensors.
2. Mount all four sensors side by side on the table for one sweep from 5 to 35 Hz.
3. Measure the vertical motion at two edges of the base plate.

Reference: Chopra, A.K. (2012) *Dynamics of Structures*, 4th edn, Sections 9.4
and 9.7 (influence vectors for base translation and rotation).
