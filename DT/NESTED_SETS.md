# Nested sets on the real frame

De Angelis et al. (2023) update storey stiffness without a prior and without a
likelihood, on simulated tests. This is the same method on 13 measured free decays
of the laboratory frame in three states (18 Dec 2025, 12 Jan 2026 repeats 1 and 2).

```bash
cd DT
python run_nested_sets.py                    # about 20 s
python -m pytest tests/test_nested_sets.py
```

The paper suggests, without a test, that the method should notice when the
physics changes and return "no information" when the model does not fit.

## Results

Fixed base, plates of 5.36 kg, as in the dissertation.

| Question | Answer |
| --- | --- |
| What does the method promise in one state (4 or 5 tests)? | Nothing: the lower probability is 0. A box needs about 30 tests for 50 % and 86 for 80 % (6 support points) |
| Is a change seen? | Yes. f1 of December, January 1 and January 2 do not overlap. Chance of this without a change: 0.016 to 0.029 per pair |
| Is the drop of k1 seen? | Yes for January 2: k1 falls by 4.7 % and the sets do not overlap. For January 1 it is 1.4 % and the sets touch |
| Is the right storey named? | Not reliably. The sets also show k2 -5 % and k3 +2 %. With mode shapes (MOVING_BASE.md) k2 falls by about 2 % and k3 stays |
| Is the wrong model seen from frequencies? | No. Three frequencies always give three stiffnesses, even 156 / 31 / 41 kN/m |
| Is it seen when floor ratios are added? | Yes. The best stiffness misses a ratio by 0.14 to 0.16 of the largest floor, by 0.10 to 0.12 with the measured table motion |

The growth of the set, the signal proposed in the paper, also appears: the width
of k1 is 0.9 kN/m after 5 tests, 3.4 after 9 and 5.9 after 13. The paper gives no
threshold, so the chance above comes from an exact count of orderings.

## What differs from the paper

- Boxes of frequencies are inverted directly. Of 1 000 000 random stiffness
  samples between 20 and 150 kN/m, about 0.1 would fall into the December box.
- The separation count and the floor ratio check are additions.
- Eq. 7 is implemented as printed. The paper reports 0.9123 and 0.8879 for 200
  tests. Here 6 and 9 support points give 0.9108 and 0.8878. The paper does not
  state its counts, so the match is not confirmed.

## Limits

- The count assumes that tests could come in any order. The excitation types are
  the same in each state, but 4 or 5 tests are few, and several quantities are
  compared, so single values near 0.03 are weak on their own.
- Frequencies depend on amplitude (f1 by 0.3 to 1.2 % within a decay). The same
  window and the same excitations are used in all states.
- Session dates and bolt changes are not checked against the laboratory log, so
  the cause of the change is not established.
- Floor ratios use a sensor gain tolerance of 1 %, calibrated at 1 to 3 Hz only.

Reference: de Angelis, M., Gray, A., Ferson, S. and Patelli, E. (2023) 'Robust
online updating of a digital twin with imprecise probability', *Mechanical Systems
and Signal Processing*, 186, 109877.
