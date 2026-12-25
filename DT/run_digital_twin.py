"""
Main pipeline for the open-source digital twin.
Modules:
  M1: system identification (free decay fit: frequencies, damping, mode shapes)
  M2: forward model (geometry-based stiffness, mode shapes)
  M3: Bayesian model updating (TMCMC), one posterior per state of the frame
  M4: validation (prediction for single tests of all states)
  M5: uncertainty (geometric tolerance propagation)
"""
import csv
import numpy as np, os, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import *
from forward_model import base_k, solve_eigen, solve_eigen_batch
from signal_processing import identify_all, load_states, mac, normalise, summarise
from identification_plots import (
    STATE_COLOURS, plot_damping, plot_frequencies, plot_modes, plot_windows,
)
from bayesian_updating import (
    log_lik, shapes_agree, tmcmc, plot_prior_posterior, plot_marginals,
    plot_pairwise, plot_3d, plot_freq_comp, plot_convergence,
)
from uncertainty_analysis import propagate_geometric, sensitivity, plot_spread

os.makedirs('figures', exist_ok=True)
os.makedirs('output', exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10, 'axes.labelsize': 11,
    'axes.titlesize': 11, 'savefig.dpi': 300, 'lines.linewidth': 0.6,
    'axes.grid': True, 'grid.alpha': 0.25, 'legend.fontsize': 8,
})

M = np.array(MASSES)
KB = [base_k(E_MATERIAL, COLUMN_WIDTH, COLUMN_DEPTH, L, N_COLUMNS) for L in STOREY_HEIGHTS]


def m1():
    """System identification: every record, then the mean of every state."""
    print("\n" + "="*60)
    print("  M1: system identification")
    print("="*60)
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

    write_csv(results, summary)
    plot_windows(states[CALIBRATION_STATE], results[CALIBRATION_STATE], 'fig_decay_windows.png')
    plot_frequencies(results, summary, 'fig_frequencies.png')
    plot_damping(states[CALIBRATION_STATE], results[CALIBRATION_STATE], 'fig_damping.png')
    return results, summary


def write_csv(results, summary):
    """
    output/identified_modes.csv   one row per record and mode
    output/state_frequencies.csv  one row per state and mode
    Shapes have the sensor signs corrected, sensor gains are not corrected.
    """
    channels = ['table', 'fl1', 'fl2', 'fl3']
    with open('output/identified_modes.csv', 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['state', 'session', 'test', 'rep', 'mode', 'f_hz', 'u_f_hz', 'zeta', 'u_zeta',
                    't_table_start_s', 't_table_stop_s', 'saturated_until_s', 'saturated_in_window',
                    'used_in_mean', 'amplitude']
                   + [f'{c}_{part}' for c in channels for part in ('re', 'im')])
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
    print("  saved output/identified_modes.csv, output/state_frequencies.csv")


def m2(q):
    """Forward model at geometry-based stiffness."""
    print("\n" + "="*60)
    print("  M2: forward model")
    print("="*60)
    for i, (L, k) in enumerate(zip(STOREY_HEIGHTS, KB)):
        print(f"  storey {i+1}: L = {L*1000:.1f} mm, k_ref = {k:,.0f} N/m")
    fg, _ = solve_eigen(KB, M)
    print(f"  prediction:  [{fg[0]:.2f}, {fg[1]:.2f}, {fg[2]:.2f}] Hz")
    print(f"  measured:    [{q['f'][0]:.3f}, {q['f'][1]:.3f}, {q['f'][2]:.3f}] Hz ({CALIBRATION_STATE})")
    for i in range(3):
        print(f"  mode {i+1}: {abs(fg[i]-q['f'][i])/q['f'][i]*100:.1f}% discrepancy")


def update(q):
    """Posterior of k1, k2, k3 for one state. The base is fixed and the masses are known."""
    phi = q['shape'][:, 1:].real
    return tmcmc(lambda th: log_lik(th, M, q['f'], q['u'], q['n'] - 1),
                 [K_LO]*3, [K_HI]*3, ns=NSAMPLES, beta=TMCMC_BETA, seed=SEED,
                 support=lambda th: shapes_agree(th, M, phi, MAC_MIN), steps=TMCMC_STEPS)


def m3(summary):
    """3-parameter BMU for every state, figures for the calibration state."""
    print("\n" + "="*60)
    print("  M3: Bayesian model updating")
    print("="*60)
    samples = {}
    for state, q in summary.items():
        print(f"\n  {state}: target {np.round(q['f'], 3)} Hz, uncertainty {np.round(q['u'], 4)} Hz")
        samp, stages = update(q)
        samples[state] = samp
        km, ks = samp.mean(axis=0), samp.std(axis=0)
        lo, hi = np.percentile(samp, [2.5, 97.5], axis=0)
        fp, mp = solve_eigen(list(km), M)
        macs = mac(mp.T, q['shape'][:, 1:].real)
        for i, l in enumerate(['bottom', 'middle', 'top']):
            print(f"    k{i+1} = {km[i]:,.0f} +/- {ks[i]:,.0f} N/m, 95 %: {lo[i]:,.0f} to {hi[i]:,.0f} ({l})")
        corr = np.corrcoef(samp.T)
        print(f"    MAC: {macs[0]:.3f}, {macs[1]:.3f}, {macs[2]:.3f}   "
              f"correlations: {corr[0,1]:.3f}, {corr[0,2]:.3f}, {corr[1,2]:.3f}")
        if state == CALIBRATION_STATE:
            plot_modes(q['shape'][:, 1:].real, mp, fp, macs, 'fig_mode_shapes.png')
            plot_prior_posterior(samp, K_LO, K_HI, KB, 'fig_prior_posterior.png')
            plot_marginals(samp, 'fig_marginals.png')
            plot_pairwise(samp, 'fig_pairwise.png')
            plot_3d(samp, 'fig_3d.png')
            plot_freq_comp(q['f'], fp, 'fig_freq_comp.png')
            plot_convergence(stages, 'fig_convergence.png')
    print("\n  note: the intervals hold for this model only (fixed base, bare plate masses).")
    print("  A wrong model shifts k by more than their width.")
    return samples


def m4(samples, results, summary):
    """
    95 % interval for the frequency of one more test in the calibration state:
    posterior of k plus the scatter of single tests. It is compared with the tests
    of all states. Tests of another state may fall outside: the frame has changed.
    """
    print("\n" + "="*60)
    print(f"  M4: prediction for single tests, calibrated on {CALIBRATION_STATE}")
    print("="*60)
    q = summary[CALIBRATION_STATE]
    rng = np.random.default_rng(SEED)
    f_model, _ = solve_eigen_batch(samples[CALIBRATION_STATE], M)
    dof = q['n'] - 1
    # s is known from few tests only, so its own uncertainty is sampled as well
    s = q['s'] * np.sqrt(dof / rng.chisquare(dof, f_model.shape))
    lo, hi = np.percentile(f_model + s * rng.standard_normal(f_model.shape), [2.5, 97.5], axis=0)
    print("  95 % prediction: " + ', '.join(f'[{a:.2f}, {b:.2f}]' for a, b in zip(lo, hi)) + " Hz")
    inside = {}
    for state, tests in results.items():
        f = {n: r for n, r in tests.items() if not n.startswith('eq') and r['used'].any()}
        ok = np.array([[lo[m] <= r['f'][m] <= hi[m] for m in range(3)] for r in f.values()])
        inside[state] = ok.sum(axis=0)
        role = 'calibration data' if state == CALIBRATION_STATE else 'other state'
        print(f"    {state:<8} inside: " + ', '.join(f'f{m+1} {ok[:, m].sum()}/{len(ok)}' for m in range(3))
              + f"   ({role})")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for m, ax in enumerate(axes):
        ax.axhspan(lo[m], hi[m], alpha=0.15, color='C3', label='95 % prediction')
        x = 0
        for state, tests in results.items():
            v = [r['f'][m] for n, r in tests.items() if r['used'][m] and not n.startswith('eq')]
            ax.plot(range(x, x + len(v)), v, 'o', ms=5, color=STATE_COLOURS[state], label=state)
            x += len(v) + 1
        ax.set_title(f'Mode {m+1}', fontsize=10)
        ax.set_ylabel('Frequency (Hz)')
        ax.set_xticks([])
    axes[0].legend(fontsize=7)
    fig.suptitle(f'Prediction for one more test, calibrated on {CALIBRATION_STATE}', fontsize=11)
    fig.tight_layout()
    fig.savefig('figures/fig_validation.png', dpi=300)
    plt.close(fig)
    print("  saved fig_validation.png")


def m5(ks, s_test):
    """
    Spread of the geometry-based stiffness caused by measurement tolerances.
    It belongs to k_ref only. The posterior does not use the geometry, so the two
    spreads are shown side by side and are not added.
    """
    print("\n" + "="*60)
    print("  M5: uncertainty analysis")
    print("="*60)
    nom = {'L1': STOREY_HEIGHTS[0], 'L2': STOREY_HEIGHTS[1],
           'L3': STOREY_HEIGHTS[2], 'd': COLUMN_DEPTH,
           'b': COLUMN_WIDTH, 'E': E_MATERIAL, 'm': MASSES[0]}
    tols = {'L1': TOL_L, 'L2': TOL_L, 'L3': TOL_L,
            'd': TOL_D, 'b': TOL_B, 'E': 0, 'm': 0}
    sens, f_nom, _ = sensitivity(nom, tols)
    for p in ['d','L1','L2','L3','b']:
        print(f"    {p:<5} dk_max = {sens[p]['dk_pct']:.1f}%")
    f_mc, k_mc = propagate_geometric(nom, tols)
    k_mc_std = np.std(k_mc, axis=0)
    print(f"  posterior std ({CALIBRATION_STATE}): [{ks[0]:>7,.0f}, {ks[1]:>7,.0f}, {ks[2]:>7,.0f}]")
    print(f"  k_ref std (geometry):   [{k_mc_std[0]:>7,.0f}, {k_mc_std[1]:>7,.0f}, {k_mc_std[2]:>7,.0f}]")

    # tornado with only geometric params
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    order = ['L1','L2','L3','d','b']
    descs = {'d': 'Column depth', 'L1': 'Storey 1', 'L2': 'Storey 2',
             'L3': 'Storey 3', 'b': 'Column width'}
    for mode, ax in enumerate(axes):
        vals = [sens[p]['df'][mode] for p in order]
        y = np.arange(len(order))
        ax.barh(y, vals, color='C0', edgecolor='0.3', height=0.55)
        ax.axvline(s_test[mode], color='green', ls=':', lw=1.2,
                   label=f'scatter of single tests = {s_test[mode]:.3f}')
        ax.set_yticks(y)
        if mode == 0: ax.set_yticklabels([descs[p] for p in order])
        ax.set_xlabel('Delta f (Hz)')
        ax.set_title(f'Mode {mode+1}', fontsize=10)
        ax.legend(fontsize=7, loc='lower right')
    plt.suptitle('Sensitivity to geometric tolerances (E and mass fixed)', fontsize=11)
    plt.tight_layout()
    plt.savefig('figures/fig_sensitivity.png', dpi=300, bbox_inches='tight'); plt.close()
    plot_spread(ks, k_mc_std, 'fig_stiffness_spread.png')


if __name__ == '__main__':
    print("="*60)
    print("  digital twin for structural dynamics")
    print("  Osman Mukuk, Strathclyde 2025-26")
    print("="*60)
    results, summary = m1()
    m2(summary[CALIBRATION_STATE])
    samples = m3(summary)
    m4(samples, results, summary)
    m5(samples[CALIBRATION_STATE].std(axis=0), summary[CALIBRATION_STATE]['s'])
    print("\n" + "="*60)
    for state, samp in samples.items():
        km, ks = samp.mean(axis=0) / 1000, samp.std(axis=0) / 1000
        print(f"  {state:<8} k = " + ', '.join(f'{a:.2f} +/- {b:.2f}' for a, b in zip(km, ks)) + " kN/m")
    print("="*60)
