# Moving base

`forward_model.py` fixes the bottom columns to a point that does not move. The
table sensor shows that the table follows the frame during the free decay. This
extension lets the base move and tests what that does to k1, k2 and k3. The
original pipeline is not changed.

```bash
cd DT
python run_moving_base.py      # results below, under a minute
python -m pytest tests         # 19 checks, about 10 s
```

| File | Content |
| --- | --- |
| `base_model.py` | forward model: measured base motion, base rotation, table as a degree of freedom |
| `base_updating.py` | likelihood with frequencies and mode shapes, seven model classes, evidence |
| `run_moving_base.py` | comparison for the three states of the frame, earthquake check, sensitivity, figure |
| `data/early_decay_modes.csv` | modal values of 16 records, early free decay |
| `data/storey_balance_modes.csv` | the same records identified again with another routine |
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
| 3 frequencies, fixed base | 56.9 / 64.2 / 73.3 | 56.2 / 61.2 / 74.7 | 54.3 / 60.8 / 74.9 |
| 3 frequencies, measured table motion | 60.4 / 67.0 / 68.8 | 59.0 / 64.7 / 69.8 | 56.8 / 64.6 / 69.8 |
| with shapes, `table+rock` | 65.6 / 68.1 / 65.6 | 64.0 / 66.8 / 65.7 | 61.2 / 67.0 / 65.8 |
| with shapes, `table+soft` | 65.8 / 67.9 / 65.4 | 64.5 / 66.5 / 65.5 | 61.7 / 66.8 / 65.6 |
| with shapes, `table+freq` | 66.0 / 66.5 / 64.9 | 64.5 / 65.2 / 64.9 | 61.8 / 65.4 / 65.0 |

Ratio k3 / k1:

| | Dec | Jan, repeat 1 | Jan, repeat 2 |
| --- | --- | --- | --- |
| 3 frequencies, fixed base | 1.29 | 1.33 | 1.38 |
| 3 frequencies, measured table motion | 1.14 | 1.18 | 1.23 |
| with shapes, three classes above | 0.98 to 1.00 | 1.01 to 1.03 | 1.05 to 1.07 |

Joint fits, all states at once with shared extra parameters. The second data set
was identified separately from the same raw records (sensor gain 0.5 %).

| Class | Extra parameters | χ² / dof, p, first set | χ² / dof, p, second set |
| --- | --- | --- | --- |
| `fixed` | none | 1383 / 18, 0 | 1349 / 18, 0 |
| `table` | none | 299 / 18, 0 | 269 / 18, 0 |
| `fixed+mass` | m2/m1 = 1.09, m3/m1 = 1.11 | 47 / 16, 7·10⁻⁵ | 88 / 16, 0 |
| `table+rock` | c_rock = 7.7·10⁻⁶ rad/(N m) | 43 / 17, 5·10⁻⁴ | 41 / 17, 1·10⁻³ |
| `table+freq` | b = 0.041 | 30 / 17, 0.03 | 28 / 17, 0.04 |
| `table+soft` | mode 1 softer by 5 % | 22 / 17, 0.17 | 24 / 17, 0.11 |
| `table+mass` | m2/m1 = 1.05, m3/m1 = 1.07 | 15 / 16, 0.49 | 38 / 16, 1·10⁻³ |

- The measured table motion alone closes 37 to 49 % of the gap between k1 and
  k3.
- With the mode shapes added, k1 and k3 agree within 3 % in December and in the
  first January repeat. In the second repeat 4 to 7 % is left. It comes from k1,
  which falls by 5 to 7 % from December, while k3 stays within 0.5 %.
- Mode 1 needs about 5 % less stiffness than modes 2 and 3. `table+soft` states
  this without explaining it. The cause is not identified.
- `table+mass` fits the first set best, but not the second one, and its mass
  ratio is not supported by the weights (at most about 1.04). It is kept in the
  comparison and not used in the result.
- Independent check of the damping: it is not used in any fit. The measured table
  motion alone gives ζ1 = 2.7 to 2.8 % (± 0.2 to 0.4), the records give 2.6 to
  2.7 %. The table therefore takes nearly all of the mode 1 damping.
- As a degree of freedom the table behaves like 68 kg on 0.45 MN/m with a damper
  of 11 kN s/m. With k from `table+rock` this gives f1 within 0.8 % and f2, f3
  within 0.2 %. It is a first approximation, one table for all states.

### Earthquake records

Storey force divided by drift in frequency bands, 90 values with coherence of at
least 0.95. None of them is used above.

| Class | Scatter | Extra parameter | k3 / k1, three states |
| --- | --- | --- | --- |
| `table` | 3.2 % | none | 0.99, 1.03, 1.07 |
| `table+rock` | 2.4 % | c_rock = 5.5·10⁻⁶ rad/(N m) | 1.01, 1.04, 1.09 |
| `table+freq` | 2.1 % | b = 0.038 | 0.99, 1.02, 1.07 |

The ratios agree with the free decay to within 0.02. The exponent b is nearly the
same (0.038 and 0.041). This does not prove a power law: the values are almost
flat from 3 to 11 Hz and higher near 20 Hz.

## Limits

- The modal values are provisional. Replace the CSV files when the revised signal
  processing is merged.
- The two data sets come from the same records, so they test the identification,
  not the experiment.
- The rotation of the base was not measured. The heights come from drawings.
- The tolerances (0.15 % for frequencies, 0.004 for ratios, 1 % for sensor gains)
  are assumptions. They decide the χ² values. The stiffnesses change by at most
  0.2 kN/m when the tolerances are halved or doubled.
- A floor 1 that is 2 % lighter lowers k1 by about 2 kN/m and raises k3 / k1 by
  about 0.03. The complete floors have not been weighed.
- To find the cause of the soft first mode: weigh one complete floor, and measure
  the vertical motion at two edges of the base plate.

Reference: Chopra, A.K. (2012) *Dynamics of Structures*, 4th edn, Sections 9.4
and 9.7 (influence vectors for base translation and rotation).
