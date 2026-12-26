# Digital twin of a three-storey shaking table frame

Python code that finds the three storey stiffnesses of a small aluminium frame from
shaking table records, with their uncertainty, and checks the result on records that
were not used to find it.

Author: Osman Mukuk. University of Strathclyde, Civil and Environmental Engineering, 2025-26.
Supervisor: Dr Marco De Angelis.

## Run it

    cd DT
    pip install -r requirements.txt
    python run_all.py            # everything, one to two minutes
    python run_all.py --tests    # the tests as well

Tables and logs go to `DT/output/`, figures to `DT/figures/`. `DT/output/run_log.txt` holds all
printed results of the run used in the dissertation. Every script can also be run alone, in the order of the table.

| Script | Question it answers | Main output |
|---|---|---|
| `run_digital_twin.py` | Frequencies, damping, shapes; stiffness by Bayesian updating (TMCMC), on a fixed base and with the measured table motion; validation of the frequencies; tolerances of the geometry | `identified_modes.csv`, `state_frequencies.csv`, `posterior.csv` |
| `sensor_checks.py` | Are the floor sensors in line with the table sensor? Does force / drift depend on frequency? | `sensor_gains.csv`, `earthquake_balance.csv` |
| `run_stiffness_bounds.py` | Stiffness of every storey from the force balance of every mode, bounds with model error, mass and gain, simulated coverage | `stiffness_bounds.csv` |
| `run_moving_base.py` | Which model of the base explains frequencies and shapes together? | log, `fig_moving_base.png` |
| `run_response.py` | Does the twin predict the earthquake response from the table motion? | `earthquake_response.csv`, `fig_earthquake_*.png` |
| `run_nested_sets.py` | The same data with the prior-free method of de Angelis et al. (2023) | log, `fig_nested_sets.png` |
| `synthetic_check.py` | Error of the identification on records with a known answer | log |

`config.py` holds every number that describes the frame, the sensors and the settings.
To use the twin for another frame, change that file.

## Data

`DT/data/` holds the two test sessions as `.npz`, made from the workbooks of the acquisition
system by `convert_data.py` and compared with them value by value.

    session_2025_12_18.npz    7 records, 18 December 2025
    session_2026_01_12.npz   12 records, 12 January 2026, two repetitions

Each record has the columns time (s), table, floor 1, floor 2, floor 3, sampled at 2048 Hz.
**The records are not public.** They are not part of this repository, and without them only the
tests and `synthetic_check.py` run. The identified frequencies, damping ratios and mode shapes are in
`DT/output/identified_modes.csv` and `DT/output/state_frequencies.csv`.

## What to keep in mind

- Stiffness scales with mass. All values here use the complete floors, 5.90 / 5.90 / 5.84 kg.
  The plate alone is 5.36 kg. The complete floors were estimated from the parts, not weighed.
- The interval of the Bayesian posterior holds for the model it belongs to. The change from a
  fixed base to the measured table motion moves k3 by 5 kN/m, about nine posterior standard
  deviations. Use the bounds of `run_stiffness_bounds.py` as the uncertainty of the stiffness.
- Mode 1 asks for 3 to 6 % less stiffness than modes 2 and 3. The cause is not known.
- The damping of the free decay is mostly energy lost to the table. It is not the damping of the frame.
- In `run_response.py` the damping of the frame (0.4 %) was chosen after looking at the decay
  results of the same frame, so only the stiffness part of that check is independent. The
  output shows the result for 0.2 to 0.6 %.
