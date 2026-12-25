# Moving base

`forward_model.py` fixes the bottom columns to a point that does not move. The
table sensor shows that the table follows the frame during the free decay. This
extension lets the base move and tests what that does to k1, k2 and k3. The
original pipeline is not changed.

```bash
cd DT
python run_moving_base.py      # results below, under a minute
python -m pytest tests         # 17 checks, about 10 s
```

| File | Content |
| --- | --- |
| `base_model.py` | forward model: measured base motion, base rotation, table as a degree of freedom |
| `base_updating.py` | likelihood with frequencies and mode shapes, six model classes, evidence |
| `run_moving_base.py` | comparison for the three states of the frame, sensitivity, figure |
| `data/early_decay_modes.csv` | modal values of 16 records, early free decay |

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

## Result

Stiffness in kN/m, masses 5.36 kg.

| | Dec | Jan, repeat 1 | Jan, repeat 2 |
| --- | --- | --- | --- |
| 3 frequencies, fixed base | 52.2 / 58.4 / 66.6 | 51.4 / 55.7 / 67.9 | 49.7 / 55.4 / 68.0 |
| 3 frequencies, measured table motion | 55.4 / 60.8 / 62.6 | 54.1 / 58.8 / 63.5 | 52.1 / 58.7 / 63.5 |
| with shapes, `table+rock` | 59.5 / 61.8 / 59.9 | 58.0 / 60.7 / 60.0 | 55.4 / 60.9 / 60.0 |
| with shapes, `table+soft` | 59.7 / 61.7 / 59.7 | 58.4 / 60.5 / 59.8 | 55.9 / 60.7 / 59.9 |
| with shapes, `table+mass` | 58.1 / 63.3 / 63.2 | 56.9 / 62.1 / 63.3 | 54.4 / 62.3 / 63.3 |

The last three rows are fits to all states at once with shared extra parameters:

| Class | Extra parameters | χ² | dof | p-value |
| --- | --- | --- | --- | --- |
| `fixed` | none | 1247 | 18 | < 10⁻²⁰⁰ |
| `table` | none | 236 | 18 | 5·10⁻⁴⁰ |
| `table+rock` | c_rock = 6.9·10⁻⁶ rad/(N m) | 67 | 17 | 7·10⁻⁸ |
| `fixed+mass` | m2/m1 = 1.09, m3/m1 = 1.10 | 47 | 16 | 7·10⁻⁵ |
| `table+soft` | mode 1 softer by 4.5 % | 31 | 17 | 0.02 |
| `table+mass` | m2/m1 = 1.05, m3/m1 = 1.06 | 15 | 16 | 0.49 |

- The measured table motion alone removes 40 to 50 % of the gap between k1 and k3.
- The rest depends on how the remaining misfit is explained. With equal masses
  k3/k1 is 1.00 to 1.08, with unequal masses 1.09 to 1.16.
- Only `table+mass` is consistent with all three states. In December alone
  `fixed+mass` fits best (χ² = 1.3, 4 dof), but it fails in January and ignores
  the table motion that was measured.
- k1 falls by 6 to 7 % from December to the second January repeat in every
  table+ class. k2 falls by 1 to 2 %, k3 stays within 0.5 %.
- Independent check: damping is not used in any fit. The measured table motion
  alone gives ζ1 = 2.7 to 2.8 % (± 0.2 to 0.4), the records give 2.6 to 2.7 %.
  The table therefore takes nearly all of the mode 1 damping.
- As a degree of freedom the table behaves like 62 kg on 0.41 MN/m with a damper
  of 10 kN s/m. With k from `table+rock` this gives f1 within 1.0 % and f2, f3
  within 0.2 %. It is a first approximation, one table for all states.

## Limits

- The modal values are the export of the audit of 24 December 2026 and are
  provisional. Replace the CSV when the revised signal processing is merged.
- The rotation of the base was not measured. The heights come from drawings.
- The tolerances (0.15 % for frequencies, 0.004 for ratios, 1 % for sensor gains)
  are assumptions. They decide the χ² values. The stiffnesses change by at most
  0.7 kN/m when the tolerances are halved or doubled.
- All stiffnesses are proportional to the mass. Column mass would add about 5 %.
- To separate the explanations: weigh each floor with its bolts and plates, and
  measure the vertical motion at two edges of the base plate.

Reference: Chopra, A.K. (2012) *Dynamics of Structures*, 4th edn, Sections 9.4
and 9.7 (influence vectors for base translation and rotation).
