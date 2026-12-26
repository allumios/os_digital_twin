"""
Main pipeline of the open-source digital twin.
Modules:
  M1: system identification (free decay fit: frequencies, damping, mode shapes)
  M2: forward model (stiffness from geometry, frequencies and shapes)
  M3: Bayesian model updating (TMCMC) for every state of the frame, on a fixed base
      and on a base that moves as measured
  M4: validation of the frequencies (tests left out, other states)
  M5: uncertainty (tolerances of the geometry)
The response to the earthquake record, the storey force balance and the bounds on the
stiffness are in run_response.py and run_stiffness_bounds.py. run_all.py runs everything.
"""
import csv
import os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from base_model import frequencies_batch, participation
from bayesian_updating import (log_lik, plot_3d, plot_convergence, plot_freq_comp,
                               plot_marginals, plot_pairwise, plot_prior_posterior,
                               shapes_agree, tmcmc)
from config import (CALIBRATION_STATE, CLEAR_HEIGHT_1, COLUMN_DEPTH, COLUMN_LENGTHS,
                    COLUMN_WIDTH, DECAY_LENGTH, DECAY_START, E_MATERIAL, FOOT_LIMITS,
                    K_HI, K_LO, MAC_MIN, MASSES, N_COLUMNS, NSAMPLES, SEED, STATES,
                    TMCMC_BETA, TMCMC_STEPS, TOL_B, TOL_D, TOL_L)
from forward_model import base_k, solve_eigen
from identification_plots import STATE_COLOURS, plot_damping, plot_frequencies, plot_modes, plot_windows
from signal_processing import (CHANNELS, MODES_CSV, identify_all, load_states, mac,
                               normalise, summarise)
from uncertainty_analysis import plot_spread, propagate_geometric, sensitivity

os.makedirs('figures', exist_ok=True)
os.makedirs('output', exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10, 'axes.labelsize': 11,
    'axes.titlesize': 11, 'savefig.dpi': 300, 'lines.linewidth': 0.6,
    'axes.grid': True, 'grid.alpha': 0.25, 'legend.fontsize': 8,
})

K_REF = np.array([base_k(E_MATERIAL, COLUMN_WIDTH, COLUMN_DEPTH, L, N_COLUMNS) for L in COLUMN_LENGTHS])
BASES = ('fixed base', 'measured table motion')
POSTERIOR_CSV = 'output/posterior.csv'


def headline(text):
    print("\n" + "=" * 60 + f"\n  {text}\n" + "=" * 60)


def m1():
    """System identification: every record, then the mean of every state."""
    headline("M1: system identification")
    states = load_states()
    print(f"  records read: {sum(len(r) for r in states.values())}")
    results = identify_all(states)
    summary = {state: summarise(r) for state, r in results.items()}

    print(f"  free decay window: {DECAY_START:g} to {DECAY_START + DECAY_LENGTH:g} s after the table stops")
    print(f"  {'':<8}{'record':<14}{'stop, s':>8}  {'f1, f2, f3 (Hz)':<26}{'zeta (%)':<20} note")
    for state, tests in results.items():
        for name, r in tests.items():
            if r['clipped']:
                note = 'not used, floor sensor saturated'
            elif not r['used'].any():
                note = 'not used, no clear free decay'
            elif name.startswith('eq'):
                note = 'small amplitude, not in the mean'
            else:
                note = ''
            print(f"  {state:<8}{name:<14}{r['t_stop']:>8.2f}  "
                  f"{r['f'][0]:.3f}  {r['f'][1]:.3f}  {r['f'][2]:.3f}    "
                  + '  '.join(f'{100*z:.2f}' for z in r['zeta']) + f"    {note}")
    for state, q in summary.items():
        print(f"\n  {state}, tests per mode: {q['n'].tolist()}")
        for m in range(3):
            print(f"    f{m+1} = {q['f'][m]:.3f} Hz   scatter of single tests {q['s'][m]:.4f}   "
                  f"window {q['u_window'][m]:.4f}   uncertainty of the mean {q['u'][m]:.4f}   "
                  f"zeta{m+1} = {100*q['zeta'][m]:.2f} +/- {100*q['s_zeta'][m]:.2f} %")
        for m in range(3):
            p, u = q['shape'][m], q['u_shape'][m]
            print(f"    mode {m+1}: floors " + ', '.join(f'{v:.3f}' for v in p[1:].real)
                  + f"   table / largest floor {p[0].real:+.4f} {p[0].imag:+.4f}i, u {u[0]:.4f}")

    write_csv(results, summary)
    plot_windows(states[CALIBRATION_STATE], results[CALIBRATION_STATE], 'fig_decay_windows.png')
    plot_frequencies(results, summary, 'fig_frequencies.png')
    plot_damping(states[CALIBRATION_STATE], results[CALIBRATION_STATE], 'fig_damping.png')
    return results, summary


def write_csv(results, summary):
    """
    output/identified_modes.csv   one row per record and mode, read by all other scripts
    output/state_frequencies.csv  one row per state and mode
    Signs and gains of the sensors are corrected in the shapes.
    """
    with open(MODES_CSV, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['state', 'session', 'test', 'rep', 'mode', 'f_hz', 'u_f_hz', 'zeta', 'u_zeta',
                    't_table_start_s', 't_table_stop_s', 'saturated_until_s', 'saturated_in_window',
                    'used_in_mean', 'amplitude']
                   + [f'{c}_{part}' for c in CHANNELS for part in ('re', 'im')])
        for state, tests in results.items():
            for name, r in tests.items():
                for m in range(3):
                    p = normalise(r['amp'][m])
                    w.writerow([state, STATES[state][0], name[:-3], name[-1], m + 1,
                                f"{r['f'][m]:.5f}", f"{r['u_f'][m]:.5f}",
                                f"{r['zeta'][m]:.6f}", f"{r['u_zeta'][m]:.6f}",
                                f"{r['t_start']:.3f}", f"{r['t_stop']:.3f}",
                                '' if r['saturated_until'] is None else f"{r['saturated_until']:.3f}",
                                int(r['clipped']), int(r['used'][m] and not name.startswith('eq')),
                                f"{np.abs(r['amp'][m][1:]).max():.5f}"]
                               + [f'{v:.5f}' for c in p for v in (c.real, c.imag)])
    with open('output/state_frequencies.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['state', 'mode', 'n', 'f_mean_hz', 's_single_test_hz', 'u_window_hz',
                    'u_mean_hz', 'zeta_mean', 's_zeta'])
        for state, q in summary.items():
            for m in range(3):
                w.writerow([state, m + 1, q['n'][m]] + [f'{q[c][m]:.6f}' for c in
                           ('f', 's', 'u_window', 'u', 'zeta', 's_zeta')])
    print(f"  saved {MODES_CSV}, output/state_frequencies.csv")


def m2(q):
    """Forward model with the stiffness from the geometry (fixed-fixed columns)."""
    headline("M2: forward model")
    print(f"  floor masses {MASSES[0]:.2f}, {MASSES[1]:.2f}, {MASSES[2]:.2f} kg")

    def compare(label, k):
        f, _ = solve_eigen(k, MASSES)
        print(f"  {label}: k_ref = {k[0]:,.0f}, {k[1]:,.0f}, {k[2]:,.0f} N/m")
        print(f"    predicted {f[0]:.2f}, {f[1]:.2f}, {f[2]:.2f} Hz, against the measured values "
              + ', '.join(f'{100 * (a / b - 1):+.1f} %' for a, b in zip(f, q['f'])))
    print(f"  measured: {q['f'][0]:.3f}, {q['f'][1]:.3f}, {q['f'][2]:.3f} Hz ({CALIBRATION_STATE})")
    compare(f"free length of storey 1 {1e3 * COLUMN_LENGTHS[0]:.1f} mm", K_REF)
    for L, text in ((FOOT_LIMITS[0], 'to the top of the brackets'), (FOOT_LIMITS[1], 'to the upper bolt row'),
                    (CLEAR_HEIGHT_1, 'clear height above the table, not a free length')):
        k1 = base_k(E_MATERIAL, COLUMN_WIDTH, COLUMN_DEPTH, L, N_COLUMNS)
        compare(f"{1e3 * L:.1f} mm, {text}", np.array([k1, K_REF[1], K_REF[2]]))


def update(q, base):
    """Posterior of k1, k2, k3 for one state. The masses are known."""
    phi = q['shape'][:, 1:].real
    ratio, u = None, q['u']
    if base != 'fixed base':
        # the table ratio p is measured too: df = f G dp / 2, see base_model.py
        ratio = q['shape'][:, 0]
        G = np.array([participation(phi[m], MASSES) for m in range(3)])
        u = np.hypot(u, q['f'] * np.abs(G) / 2 * q['u_shape'][:, 0])
    return tmcmc(lambda th: log_lik(th, MASSES, q['f'], u, q['n'] - 1, ratio),
                 [K_LO]*3, [K_HI]*3, ns=NSAMPLES, beta=TMCMC_BETA, seed=SEED,
                 support=lambda th: shapes_agree(th, MASSES, phi, MAC_MIN), steps=TMCMC_STEPS)


def m3(summary):
    """Three stiffnesses for every state and both kinds of base, figures for the calibration state."""
    headline("M3: Bayesian model updating")
    samples = {}
    with open(POSTERIOR_CSV, 'w', newline='') as fh:
        table = csv.writer(fh)
        table.writerow(['state', 'base', 'storey', 'mean', 'sd', 'q025', 'q975'])
        for state, q in summary.items():
            for base in BASES:
                print(f"\n  {state}, {base}: target {np.round(q['f'], 3)} Hz, uncertainty {np.round(q['u'], 4)} Hz")
                samp, stages = update(q, base)
                samples[state, base] = samp
                km, ks = samp.mean(axis=0), samp.std(axis=0)
                lo, hi = np.percentile(samp, [2.5, 97.5], axis=0)
                for i, l in enumerate(['bottom', 'middle', 'top']):
                    print(f"    k{i+1} = {km[i]:,.0f} +/- {ks[i]:,.0f} N/m, 95 %: {lo[i]:,.0f} to {hi[i]:,.0f} ({l})")
                    table.writerow([state, base, i + 1] + [f'{v:.1f}' for v in (km[i], ks[i], lo[i], hi[i])])
                corr = np.corrcoef(samp.T)
                print(f"    correlations: {corr[0,1]:.3f}, {corr[0,2]:.3f}, {corr[1,2]:.3f}")
                if base != 'fixed base':
                    continue
                fp, mp = solve_eigen(km, MASSES)
                shape = q['shape'][:, 1:].real
                macs = mac(mp.T, shape)
                error = np.abs(shape - (mp / mp[np.abs(shape).argmax(axis=1), range(3)]).T).max(axis=1)
                print(f"    frequencies at the mean: {fp[0]:.3f}, {fp[1]:.3f}, {fp[2]:.3f} Hz")
                print(f"    MAC: {macs[0]:.3f}, {macs[1]:.3f}, {macs[2]:.3f}   "
                      f"largest shape error: {error[0]:.2f}, {error[1]:.2f}, {error[2]:.2f}")
                if state == CALIBRATION_STATE:
                    plot_modes(shape, mp, fp, macs, 'fig_mode_shapes.png')
                    plot_prior_posterior(samp, K_LO, K_HI, K_REF, 'fig_prior_posterior.png')
                    plot_marginals(samp, 'fig_marginals.png')
                    plot_pairwise(samp, 'fig_pairwise.png')
                    plot_3d(samp, 'fig_3d.png')
                    plot_freq_comp(q['f'], fp, 'fig_freq_comp.png')
                    plot_convergence(stages, 'fig_convergence.png')
    print(f"\n  saved {POSTERIOR_CSV}")
    print("  note: the intervals hold for the model they belong to. A wrong model or mass")
    print("  shifts k by more than their width, see run_stiffness_bounds.py.")
    return samples


def m4(samples, results, summary):
    """
    95 % interval for the frequency of one more test: posterior of k plus the scatter
    of single tests. Two checks: every test against the other tests of its own state,
    and the tests of the other states against the calibration state. Tests of another
    state may fall outside, the frame has changed.
    """
    headline("M4: validation of the frequencies")
    rows = {state: np.array([r['f'] for n, r in tests.items()
                             if not n.startswith('eq') and r['used'].all()])
            for state, tests in results.items()}

    # three stiffnesses reproduce three mean frequencies exactly, so the prediction
    # without the test itself is the t interval of the remaining tests
    print("  one test left out, predicted from the others of the same state")
    total = np.zeros(3, int)
    for state, f in rows.items():
        hit = np.zeros(3, int)
        for i in range(len(f)):
            rest = np.delete(f, i, axis=0)
            n = len(rest)
            half = student_t.ppf(0.975, n - 1) * rest.std(axis=0, ddof=1) * np.sqrt(1 + 1 / n)
            hit += np.abs(f[i] - rest.mean(axis=0)) <= half
        total += hit
        print(f"    {state:<8} inside: " + ', '.join(f'f{m+1} {hit[m]}/{len(f)}' for m in range(3)))
    n_all = sum(map(len, rows.values()))
    print(f"    all      inside: {total.sum()} of {3 * n_all}")

    q = summary[CALIBRATION_STATE]
    rng = np.random.default_rng(SEED)
    base = BASES[1]
    f_model = frequencies_batch(samples[CALIBRATION_STATE, base], MASSES, q['shape'][:, 0])
    dof = q['n'] - 1
    # s is known from few tests only, so its own uncertainty is sampled as well
    s = q['s'] * np.sqrt(dof / rng.chisquare(dof, f_model.shape))
    lo, hi = np.percentile(f_model + s * rng.standard_normal(f_model.shape), [2.5, 97.5], axis=0)
    print(f"  one more test in the state {CALIBRATION_STATE}, 95 %: "
          + ', '.join(f'[{a:.2f}, {b:.2f}]' for a, b in zip(lo, hi)) + " Hz")
    for state, f in rows.items():
        ok = ((lo <= f) & (f <= hi)).sum(axis=0)
        role = 'calibration data' if state == CALIBRATION_STATE else 'other state'
        print(f"    {state:<8} inside: " + ', '.join(f'f{m+1} {ok[m]}/{len(f)}' for m in range(3)) + f"   ({role})")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for m, ax in enumerate(axes):
        ax.axhspan(lo[m], hi[m], alpha=0.15, color='C3', label='95 % prediction')
        x = 0
        for state, f in rows.items():
            ax.plot(range(x, x + len(f)), f[:, m], 'o', ms=5, color=STATE_COLOURS[state], label=state)
            x += len(f) + 1
        ax.set_title(f'Mode {m+1}', fontsize=10)
        ax.set_ylabel('Frequency (Hz)')
        ax.set_xticks([])
    axes[0].legend(fontsize=7)
    fig.suptitle(f'Prediction for one more test, calibrated on {CALIBRATION_STATE}', fontsize=11)
    fig.tight_layout()
    fig.savefig('figures/fig_validation.png', dpi=300)
    plt.close(fig)
    print("  saved fig_validation.png")


def m5(k_sd):
    """
    Spread of the geometry-based stiffness caused by measurement tolerances.
    It belongs to k_ref only. The posterior does not use the geometry, so the two
    spreads are shown side by side and are not added.
    """
    headline("M5: tolerances of the geometry")
    nom = {'L1': COLUMN_LENGTHS[0], 'L2': COLUMN_LENGTHS[1], 'L3': COLUMN_LENGTHS[2],
           'd': COLUMN_DEPTH, 'b': COLUMN_WIDTH}
    tols = {'L1': TOL_L, 'L2': TOL_L, 'L3': TOL_L, 'd': TOL_D, 'b': TOL_B}
    sens = sensitivity(nom, tols)
    for p, s in sens.items():
        print(f"    {p:<5} dk_max = {s['dk_pct']:.1f}%   df = " + ', '.join(f'{v:.3f}' for v in s['df']) + ' Hz')
    k_mc = propagate_geometric(nom, tols)[1]
    k_mc_sd = np.std(k_mc, axis=0)
    print(f"  posterior std ({CALIBRATION_STATE}): " + ', '.join(f'{v:,.0f}' for v in k_sd) + ' N/m')
    print("  k_ref std (geometry): " + ', '.join(f'{v:,.0f}' for v in k_mc_sd) + ' N/m')
    plot_spread(k_sd, k_mc_sd, 'fig_stiffness_spread.png')


if __name__ == '__main__':
    print("=" * 60)
    print("  digital twin for structural dynamics")
    print("  Osman Mukuk, Strathclyde 2025-26")
    print("=" * 60)
    results, summary = m1()
    m2(summary[CALIBRATION_STATE])
    samples = m3(summary)
    m4(samples, results, summary)
    m5(samples[CALIBRATION_STATE, BASES[0]].std(axis=0))
    print("\n" + "=" * 60)
    for (state, base), samp in samples.items():
        km, ks = samp.mean(axis=0) / 1000, samp.std(axis=0) / 1000
        print(f"  {state:<8}{base:<23} k = " + ', '.join(f'{a:.2f} +/- {b:.2f}' for a, b in zip(km, ks)) + " kN/m")
    print("=" * 60)
