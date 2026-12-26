"""
Bayesian model updating using TMCMC.
The likelihood uses the three frequencies, on a fixed base or on a base that moves
as measured. The measured mode shapes only decide which of the two stiffness
solutions is meant (see shapes_agree).
Based on the algorithm by Ching and Chen (2007), following Lye et al. (2021).
"""
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
from base_model import frequencies_batch
from forward_model import solve_eigen_batch
from signal_processing import mac

FD = "figures"
os.makedirs(FD, exist_ok=True)
plt.rcParams.update({
    'font.family': 'serif', 'font.size': 10, 'axes.grid': True,
    'grid.alpha': 0.25, 'savefig.dpi': 300, 'axes.labelsize': 11,
    'axes.titlesize': 12, 'legend.fontsize': 9,
})


def log_lik(theta, masses, f_meas, u, dof, base_ratio=None):
    """
    Log-likelihood of the mean frequencies of one state, theta of shape (N, 3).
      base_ratio  measured table motion / largest floor motion per mode; None: fixed base
      u    standard uncertainty of the mean (not the scatter of single tests)
      dof  number of tests minus 1
    u comes from only four or five tests, so the residual follows a Student t
    distribution. For many tests this is the usual Gaussian.
    """
    if base_ratio is None:
        f_pred, _ = solve_eigen_batch(theta, masses)
    else:
        f_pred = frequencies_batch(theta, masses, base_ratio)
    t2 = ((f_meas - f_pred) / u)**2
    return -0.5 * np.sum((dof + 1) * np.log1p(t2 / dof), axis=1)


def shapes_agree(theta, masses, phi_meas, mac_min):
    """
    Two different sets (k1, k2, k3) give the same three frequencies. They differ in
    the mode shapes, so samples with MAC below mac_min in any mode are left out.
    This uses measured data, so it acts as a second, very coarse likelihood that is
    either 1 or 0. phi_meas has one measured shape per row, floors 1 to 3.
    """
    _, phi = solve_eigen_batch(theta, masses)
    return np.all(mac(np.swapaxes(phi, 1, 2), phi_meas) >= mac_min, axis=1)


def tmcmc(logl_fn, lo, hi, ns=1000, beta=0.2, seed=42, support=None, steps=3):
    """
    Transitional Markov Chain Monte Carlo.
    Samples from p_j(theta) ~ L(theta)^pj * prior(theta),
    with pj increasing from 0 to 1 across stages.
    The prior is uniform in the box lo..hi, cut to support(theta) if given.
    logl_fn and support take all samples at once, shape (ns, nd).
    """
    rng = np.random.default_rng(seed)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    nd = len(lo)

    def inside(x):
        ok = np.all((x >= lo) & (x <= hi), axis=1)
        if support is not None and ok.any():
            ok[ok] = support(x[ok])
        return ok

    # prior samples by rejection
    theta = np.empty((0, nd))
    for _ in range(1000):
        x = rng.uniform(lo, hi, size=(10 * ns, nd))
        theta = np.vstack([theta, x[inside(x)]])[:ns]
        if len(theta) == ns:
            break
    else:
        raise RuntimeError("the prior support is almost empty, check MAC_MIN and the bounds")

    logL = logl_fn(theta)
    pj = 0.0
    stages = []
    while pj < 1.0:
        # find next tempering parameter by bisection
        def covw(dp):
            w = np.exp(dp * (logL - logL.max()))
            return np.std(w) / np.mean(w) - 1.0
        lp, hp = 0.0, 1.0 - pj
        if covw(hp) <= 0:
            pj1 = 1.0
        else:
            for _ in range(50):
                mid = (lp + hp) / 2
                if covw(mid) > 0: hp = mid
                else: lp = mid
            pj1 = pj + lp
        # importance weights
        w = np.exp((pj1 - pj) * (logL - logL.max()))
        wn = w / np.sum(w)
        # weighted covariance for the proposal
        diff = theta - wn @ theta
        cov = beta**2 * (wn[:, None] * diff).T @ diff + 1e-10 * np.eye(nd)
        chol = np.linalg.cholesky(cov)
        # resample and run one Metropolis chain per sample
        idx = rng.choice(ns, size=ns, replace=True, p=wn)
        theta, logL = theta[idx], logL[idx]
        acc = 0
        for _ in range(steps):
            cand = theta + rng.standard_normal((ns, nd)) @ chol.T
            ok = inside(cand)
            lc = np.full(ns, -np.inf)
            if ok.any():
                lc[ok] = logl_fn(cand[ok])
            take = np.log(rng.random(ns)) < pj1 * (lc - logL)
            theta = np.where(take[:, None], cand, theta)
            logL = np.where(take, lc, logL)
            acc += take.sum()
        ar = acc / (ns * steps)
        km, ks = theta.mean(axis=0), theta.std(axis=0)
        stages.append({'p': pj1, 'mean': km, 'std': ks, 'acc': ar})
        print(f"  stage {len(stages):>2d}: p = {pj1:.4f}, "
              f"k = [{km[0]:.0f}, {km[1]:.0f}, {km[2]:.0f}], "
              f"std = [{ks[0]:.0f}, {ks[1]:.0f}, {ks[2]:.0f}], "
              f"acc = {ar:.1%}")
        pj = pj1
    return theta, stages


# plotting

def plot_prior_posterior(samples, k_lo, k_hi, k_base, fname):
    """
    Posterior histogram with the uniform prior and the geometric k_ref.
    The posterior is hundreds of times narrower than the prior, so the axes show
    the range around the posterior and k_ref; the prior range is in the legend.
    """
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    labels = ['k1 (bottom storey)', 'k2 (middle storey)', 'k3 (top storey)']
    for i, ax in enumerate(axes):
        x = samples[:, i]
        m = np.mean(x)
        ax.hist(x, bins=40, density=True, alpha=0.6, color='C3', edgecolor='0.4', lw=0.4,
                label='Posterior', zorder=3)
        ax.axhline(1.0 / (k_hi - k_lo), color='C0', lw=1.5, zorder=2,
                   label=f'Prior, uniform {k_lo:,.0f} to {k_hi:,.0f}')
        ax.axvline(k_base[i], color='0.4', ls=':', lw=1, zorder=1,
                   label=f'Geometry, k_ref = {k_base[i]:,.0f}')
        ax.axvline(m, color='C3', lw=1.2, label=f'Posterior mean = {m:,.0f}', zorder=4)
        lo, hi = min(x.min(), k_base[i]), max(x.max(), k_base[i])
        ax.set_xlim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.set_xlabel(f'{labels[i]} (N/m)')
        ax.set_ylabel('Probability density')
        ax.legend(fontsize=7)
        ax.set_title(labels[i], fontsize=11)
    plt.suptitle('Prior and posterior distributions', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FD, fname), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  saved {fname}")


def plot_marginals(samples, fname):
    """Marginal histograms with mean and 1-sigma, 2-sigma bands."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    labels = ['k1 (bottom)', 'k2 (middle)', 'k3 (top)']
    for i, ax in enumerate(axes):
        m, s = np.mean(samples[:, i]), np.std(samples[:, i])
        ax.hist(samples[:, i], bins=40, density=True, alpha=0.65,
                color='C0', edgecolor='0.4', lw=0.4)
        ax.axvline(m, color='C3', lw=1.2, label=f'mean = {m:,.0f}')
        ax.axvspan(m-s, m+s, alpha=0.12, color='C3', label=f'1 std = {s:,.0f}')
        ax.axvspan(m-2*s, m+2*s, alpha=0.06, color='C3', label=f'2 std = {2*s:,.0f}')
        ax.set_xlabel(f'{labels[i]} (N/m)')
        ax.set_ylabel('Density')
        ax.legend(fontsize=7)
    plt.suptitle('Posterior marginal distributions', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FD, fname), dpi=300)
    plt.close()
    print(f"  saved {fname}")


def plot_pairwise(samples, fname):
    """Pairwise scatter with correlation values."""
    pairs = [(0,1,'k1','k2'), (0,2,'k1','k3'), (1,2,'k2','k3')]
    corr = np.corrcoef(samples.T)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (i, j, xl, yl) in zip(axes, pairs):
        ax.scatter(samples[:, i], samples[:, j], s=1.5, alpha=0.3, color='C3')
        ax.set_xlabel(f'{xl} (N/m)')
        ax.set_ylabel(f'{yl} (N/m)')
        ax.set_title(f'r = {corr[i,j]:.3f}', fontsize=10)
    plt.suptitle('Posterior pairwise scatter', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(FD, fname), dpi=300)
    plt.close()
    print(f"  saved {fname}")


def plot_3d(samples, fname):
    """3D scatter of posterior samples."""
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(samples[:,0], samples[:,1], samples[:,2],
               s=1, alpha=0.25, c='C3', edgecolors='none')
    ax.set_xlabel('\nk1 (N/m)', fontsize=9, labelpad=12)
    ax.set_ylabel('\nk2 (N/m)', fontsize=9, labelpad=12)
    ax.set_zlabel('\nk3 (N/m)', fontsize=9, labelpad=12)
    ax.tick_params(axis='x', labelsize=7, pad=4)
    ax.tick_params(axis='y', labelsize=7, pad=4)
    ax.tick_params(axis='z', labelsize=7, pad=4)
    ax.view_init(elev=25, azim=135)
    ax.set_title('3D posterior distribution', fontsize=11, pad=20)
    fig.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.92)
    plt.savefig(os.path.join(FD, fname), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  saved {fname}")


def plot_freq_comp(fm, fp, fname):
    """Measured vs posterior frequencies."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.arange(3); w = 0.3
    ax.bar(x - w/2, fm, w, label='Measured', color='0.35', edgecolor='0.1')
    ax.bar(x + w/2, fp, w, label='Posterior model', color='C3', alpha=0.75, edgecolor='0.1')
    for i in range(3):
        ax.annotate(f'{fm[i]:.2f}', (x[i]-w/2, fm[i]), xytext=(0, 3),
                    textcoords='offset points', ha='center', fontsize=8)
        ax.annotate(f'{fp[i]:.2f}', (x[i]+w/2, fp[i]), xytext=(0, 3),
                    textcoords='offset points', ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(['f1', 'f2', 'f3'])
    ax.set_ylabel('Frequency (Hz)')
    ax.set_title('Measured vs posterior predicted frequencies')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FD, fname), dpi=300)
    plt.close()
    print(f"  saved {fname}")


def plot_convergence(stages, fname):
    """TMCMC convergence: tempering parameter and stiffness evolution."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    it = range(1, len(stages) + 1)
    a1.plot(it, [s['p'] for s in stages], 'o-', color='C0', ms=4)
    a1.set(xlabel='Stage', ylabel='Tempering parameter p',
           title='TMCMC tempering', ylim=[-0.05, 1.1])
    for j, (c, l) in enumerate(zip(['C0','C3','C2'], ['k1','k2','k3'])):
        a2.errorbar(list(it), [s['mean'][j] for s in stages],
                    yerr=[s['std'][j] for s in stages],
                    fmt='o-', color=c, ms=3, capsize=3, lw=0.8, label=l)
    a2.set(xlabel='Stage', ylabel='Stiffness (N/m)',
           title='Parameter convergence')
    a2.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FD, fname), dpi=300)
    plt.close()
    print(f"  saved {fname}")
