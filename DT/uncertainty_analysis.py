"""
Tolerances of the measured geometry, propagated through the forward model.
This is separate from the Bayesian updating: the posterior does not use the geometry.
"""
import os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import E_MATERIAL, MASSES, N_COLUMNS
from forward_model import base_k, solve_eigen, solve_eigen_batch

FD = "figures"
os.makedirs(FD, exist_ok=True)


def k_from(p):
    """Three storey stiffnesses from L1, L2, L3, d, b (numbers or arrays)."""
    return np.array([base_k(E_MATERIAL, p['b'], p['d'], p[L], N_COLUMNS) for L in ('L1', 'L2', 'L3')])


def propagate_geometric(nom, tols, n_mc=10000, seed=42):
    """Monte Carlo: every dimension uniform within its tolerance. Returns f and k, (n_mc, 3)."""
    rng = np.random.default_rng(seed)
    k = k_from({p: rng.uniform(nom[p] - tols[p], nom[p] + tols[p], n_mc) for p in nom}).T
    return solve_eigen_batch(k, MASSES)[0], k


def sensitivity(nom, tols):
    """One dimension at a time: half the change between its two limits."""
    out = {}
    for p in nom:
        hi, lo = (k_from({**nom, p: nom[p] + s * tols[p]}) for s in (1, -1))
        out[p] = {'df': np.abs(solve_eigen(hi, MASSES)[0] - solve_eigen(lo, MASSES)[0]) / 2,
                  'dk_pct': (np.abs(hi - lo) / 2 / k_from(nom) * 100).max()}
    return out


def plot_spread(k_post_std, k_mc_std, fname):
    """Posterior spread and spread of the geometric k_ref, two separate quantities."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(3); w = 0.3
    for dx, v, c, label in [(-w/2, k_post_std, 'C0', 'Posterior (frequency uncertainty)'),
                            (w/2, k_mc_std, 'C1', 'k_ref from geometry (measurement tolerances)')]:
        for b in ax.bar(x + dx, v, w, color=c, edgecolor='0.2', label=label):
            ax.annotate(f'{b.get_height():,.0f}', (b.get_x() + b.get_width()/2, b.get_height()),
                        xytext=(0, 3), textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(['k1 (bottom)', 'k2 (middle)', 'k3 (top)'])
    ax.set_ylabel('Standard deviation (N/m)')
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FD, fname), dpi=300)
    plt.close()
    print(f"  saved {fname}")
