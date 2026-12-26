"""
Coverage of three stiffness intervals on simulated frames with a known answer.

The simulated frame is richer than the shear-frame model on purpose:
  - joints rotate, so the stiffness matrix is not tridiagonal
  - the foot of the frame can rock
  - the columns have distributed mass
  - the table moves, the sensors have gain errors that change with frequency
  - floor masses lie anywhere in their intervals
  - tests scatter as much as the January tests

The target is the static storey stiffness of the frame: storey shear over drift
under floor loads proportional to the floor masses, foot held.
"""
from multiprocessing import Pool
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import t as student_t
import storey_balance as sb
from config import CLAMPS, COLUMN_MASS, COLUMNS, MASSES, PLATE, SENSOR

L = 0.1525                                      # free column length, m
HEIGHTS = np.array([0.1845, 0.3625, 0.5400])    # floors above the foot, m
RANGES = {
    'k': (66e3, 82e3),                          # storey stiffness with rigid joints, N/m
    'joint': (40.0, 400.0),                     # clamp rotational stiffness / (EI/L)
    'rocking': (0.0, 7e-6),                     # rad per N m
    'table': (0.7, 1.3),                        # factor on the measured table compliance
    'slope': (-0.02, 0.02),                     # change of sensor gain at 30 Hz
    'drop': (0.0, 0.08),                        # loss of k1 between the two states
}


def frame_flexibility(k, joint):
    """Lateral flexibility of the frame on a held foot. Joint rotations are condensed out."""
    EI = k * L ** 3 / 12
    K = np.zeros((8, 8))                        # u0..u3, r0..r3
    for i in range(3):
        a = EI[i] / L ** 3 * np.array([[12, 6 * L, -12, 6 * L], [6 * L, 4 * L * L, -6 * L, 2 * L * L],
                                       [-12, -6 * L, 12, -6 * L], [6 * L, 2 * L * L, -6 * L, 4 * L * L]])
        q = [i, 4 + i, i + 1, 5 + i]
        K[np.ix_(q, q)] += a
    K[range(4, 8), range(4, 8)] += joint * EI.mean() / L
    u, r = slice(1, 4), slice(4, 8)
    return np.linalg.inv(K[u, u] - K[u, r] @ np.linalg.solve(K[r, r], K[r, u]))


class Frame:
    """One simulated frame in two states: k1 drops, everything else stays."""

    def __init__(self, rng, table):
        draw = lambda name, size=None: rng.uniform(*RANGES[name], size)
        self.k, self.joint = draw('k', 3), draw('joint')
        self.rocking, self.drop = draw('rocking'), draw('drop')
        self.table = table * draw('table', 3)
        self.gain = np.r_[1.0, 1 + rng.uniform(-sb.GAIN_TOL, sb.GAIN_TOL, 3)]   # left after the correction
        self.slope = np.r_[0.0, draw('slope', 3)]
        self.mass = PLATE + COLUMNS + rng.uniform(*CLAMPS) + rng.uniform(*SENSOR, 3)
        free = 4 * COLUMN_MASS / 22.0 / 0.0254 * L                      # moving column mass of one storey, kg
        lump = self.mass - free * np.array([1.0, 1.0, 0.5])
        self.M = np.diag(lump + free * 156 / 420 * np.array([2, 2, 1.0]))
        self.M += free * 54 / 420 * (np.eye(3, k=1) + np.eye(3, k=-1))

    def _k(self, state):
        return self.k * np.array([1 - self.drop * state, 1, 1])

    def target(self, state):
        x = frame_flexibility(self._k(state), self.joint) @ self.mass
        return sb._above(self.mass) / np.diff(np.r_[0.0, x])

    def modes(self, state):
        """Frequency and measured shape (four channels) of the three modes, no scatter."""
        F = frame_flexibility(self._k(state), self.joint) + self.rocking * np.outer(HEIGHTS, HEIGHTS)
        out = []
        for n in range(3):
            K = np.linalg.inv(F + self.table[n])
            C = np.linalg.cholesky(self.M)
            lam, y = np.linalg.eigh(np.linalg.solve(C, np.linalg.solve(C, K).T))
            phi = np.linalg.solve(C.T, y[:, n])
            f = np.sqrt(lam[n]) / (2 * np.pi)
            phi = np.r_[self.table[n] * lam[n] * (self.M @ phi).sum(), phi]
            out.append((f, phi * self.gain * (1 + self.slope * f / 30.0)))
        return out


def scatter_model(data):
    """Between-test sd of the frequencies and shapes in the January records, and the number of tests."""
    sd, count = [], []
    for n in range(3):
        ss, dof = 0.0, 0
        for s in sb.CALIBRATION:
            x = np.array([np.r_[f, p] for _, f, p in data[s][n]])
            ss, dof = ss + ((x - x.mean(0)) ** 2).sum(0), dof + len(x) - 1
        sd.append(np.sqrt(ss / dof))
        count.append(len(x))
    return sd, count


def simulate(frame, state, scatter, rng):
    sd, count = scatter
    out = []
    for n, (f, phi) in enumerate(frame.modes(state)):
        phi = phi / phi[sb.REF[n]]
        x = np.r_[f, phi] + rng.normal(size=(count[n], 5)) * sd[n]
        out.append([('', row[0], row[1:]) for row in x])
    return out


def fixed_base_interval(modes, m=MASSES):
    """Three frequencies, fixed base, scatter of single tests only. Normal 95 % interval."""
    f = np.array([np.mean([x[1] for x in t]) for t in modes])
    k = least_squares(lambda q: sb.frequencies(q * 1e4, m) / f - 1, [5.3, 5.8, 6.6], bounds=(1.0, 15.0)).x * 1e4
    J = np.array([sb.frequencies(k + 10 * e, m) - sb.frequencies(k, m) for e in np.eye(3)]).T / 10
    sd = np.array([np.std([x[1] for x in t], ddof=1) for t in modes])
    s = np.sqrt(((np.linalg.inv(J) * sd) ** 2).sum(1))
    return k - 1.96 * s, k + 1.96 * s


def mean_interval(modes):
    """Shapes and measured table motion, mid mass, mean of the three modes. Test scatter only, 95 % t interval."""
    a = sb.apparent_stiffness(modes)
    k = np.mean([x.mean(0) for x in a], axis=0)
    v = np.array([x.var(0, ddof=1) / len(x) for x in a])
    dof = v.sum(0) ** 2 / (v ** 2 / np.array([[len(x) - 1] for x in a])).sum(0)
    h = student_t.ppf(0.975, dof) * np.sqrt(v.sum(0)) / 3
    return k - h, k + h


METHODS = ('fixed base', 'shapes, scatter only', 'set, no mass or gain', 'set, factor 1', 'set, factor 2')


def _batch(args):
    seed, frames = args
    rng = np.random.default_rng(seed)
    data = sb.load_modes()
    table, scatter = sb.base_compliance(data['Jan r1']), scatter_model(data)
    hit, width = np.zeros((frames, len(METHODS), 3), bool), np.zeros((frames, len(METHODS), 3))
    info = {'eps': np.zeros((frames, 3)), 'k': np.zeros((frames, 3)), 'rocking': np.zeros(frames),
            'ratio_hit': np.zeros((frames, 3), bool), 'ratio_width': np.zeros((frames, 3))}
    for q in range(frames):
        fr = Frame(rng, table)
        a, b = simulate(fr, 0, scatter, rng), simulate(fr, 1, scatter, rng)
        k = fr.target(0)
        cal = sb.calibrate([a, b], 1.0)
        times = lambda c: dict(cal, eps=c * cal['eps'])
        res = [fixed_base_interval(a), mean_interval(a), sb.stiffness_set(a, times(2), free_mass=False, gain_tol=0)]
        res += [sb.stiffness_set(a, times(c)) for c in (1, 2)]
        for m, (lo, hi) in enumerate(res):
            hit[q, m], width[q, m] = (lo <= k) & (k <= hi), (hi - lo) / 2 / k
        lo, hi = sb.stiffness_ratio(b, a)
        r = fr.target(1) / k
        info['eps'][q], info['k'][q], info['rocking'][q] = cal['eps'], k, fr.rocking
        info['ratio_hit'][q], info['ratio_width'][q] = (lo <= r) & (r <= hi), (hi - lo) / 2
    return hit, width, info


def study(frames=2400, seed=1, batches=12):
    """hit and relative half-width, arrays (frames, methods, storeys), and details of every frame."""
    jobs = [(s, frames // batches) for s in np.random.SeedSequence(seed).spawn(batches)]
    with Pool() as pool:
        parts = pool.map(_batch, jobs)
    info = {key: np.concatenate([p[2][key] for p in parts]) for key in parts[0][2]}
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]), info


def like_measured(info, limit=1.5):
    """Frames whose three modes agree about as well as in the January records (eps0 up to 1.5 x measured)."""
    data = sb.load_modes()
    return (info['eps'] <= limit * sb.calibrate([data[s] for s in sb.CALIBRATION], 1.0)['eps']).all(1)


def report(hit, width, info):
    """Lines of text for the report and the console."""
    near = like_measured(info)
    pct = lambda x: ' / '.join(f'{v:.1f}' for v in x)
    out = [f'{len(hit)} frames, {near.sum()} of them with mode disagreement up to 1.5 x the measured one',
           'eps0 median, %: ' + pct(100 * np.median(info['eps'], 0)),
           'method | coverage k1 / k2 / k3, % | joint, % | joint in the subset, % | median half-width, %']
    for m, name in enumerate(METHODS):
        h = hit[:, m]
        out.append(f'{name} | {pct(100 * h.mean(0))} | {100 * h.all(1).mean():.1f} | {100 * h[near].all(1).mean():.1f} | '
                   + pct(100 * np.median(width[:, m], 0)))
    out.append('change of k between states | ' + pct(100 * info['ratio_hit'].mean(0)) + ' | | | '
               + pct(100 * np.median(info['ratio_width'], 0)))
    return out


if __name__ == '__main__':
    print('\n'.join(report(*study())))
