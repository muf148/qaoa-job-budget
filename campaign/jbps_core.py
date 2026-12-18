"""
jbps_core.py -- shared code for the checkpoint campaign and the simulation study.

Used by BOTH the simulation study (sim_*.py) and the hardware campaign
(NB19_checkpoint_campaign, NB20_depth_after_optimization), so that the optimizers run
on hardware are byte-for-byte the optimizers characterised in simulation.

Contents
  * the nested portfolio instances, exact QAOA simulator, CVaR, quality metrics
    (copied unchanged from the released notebooks NB16x/NB17)
  * a device surrogate: global depolarising channel (Eq. 9 of v2) + readout
    bit flips + optional per-job drift
  * every optimizer in ask/tell form, one ask() == one hardware job:
        JBPS (with ablation switches), serial pattern search, COBYLA (full-shot
        and low-shot), batched SPSA, CMA-ES (population M), batched
        finite-difference gradient with Adam, random-batch search
"""
import threading, queue
from math import comb
import numpy as np
from scipy.optimize import minimize

asset_names = ['Google', 'Intel', 'Nvidia', 'Goldman Sachs', 'ExxonMobil', 'IBM',
               'JPMorgan', 'Bank of America', 'Johnson & Johnson', 'Pfizer',
               'Walmart', 'Amazon']
tickers = ['GOOG', 'INTC', 'NVDA', 'GS', 'XOM', 'IBM', 'JPM', 'BAC', 'JNJ', 'PFE', 'WMT', 'AMZN']

expected_returns_12 = np.array(
    [59.14, 168.17, 28.48, 41.97, 48.07, 12.59, 24.56, 31.27, 46.84, 20.29, 14.46, 23.06])

covariance_12 = np.array(
    [[10.41, 4.95, 2.92, 3.04, -2.16, 1.20, 1.36, 1.29, -0.16, 0.51, 0.21, 5.63],
     [4.95, 62.12, 10.62, 8.27, -3.19, -2.50, 1.97, 1.80, -2.81, -0.11, -1.29, 4.88],
     [2.92, 10.62, 13.48, 5.41, -1.81, 0.12, 1.52, 1.06, -1.55, -0.51, -1.67, 3.69],
     [3.04, 8.27, 5.41, 9.88, -1.54, 0.52, 4.54, 3.72, -0.88, 0.41, -0.84, 2.51],
     [-2.16, -3.19, -1.81, -1.54, 6.51, -0.71, -0.36, -0.43, 0.52, -0.18, 0.41, -1.97],
     [1.20, -2.50, 0.12, 0.52, -0.71, 23.34, 1.66, 2.14, 0.15, 1.70, -1.17, 2.05],
     [1.36, 1.97, 1.52, 4.54, -0.36, 1.66, 4.97, 3.57, 0.09, 0.56, -0.28, 1.27],
     [1.29, 1.80, 1.06, 3.72, -0.43, 2.14, 3.57, 4.50, -0.13, 0.50, 0.08, 1.32],
     [-0.16, -2.81, -1.55, -0.88, 0.52, 0.15, 0.09, -0.13, 3.44, 1.29, 1.37, -0.94],
     [0.51, -0.11, -0.51, 0.41, -0.18, 1.70, 0.56, 0.50, 1.29, 5.58, 0.23, 0.54],
     [0.21, -1.29, -1.67, -0.84, 0.41, -1.17, -0.28, 0.08, 1.37, 0.23, 5.98, -0.89],
     [5.63, 4.88, 3.69, 2.51, -1.97, 2.05, 1.27, 1.32, -0.94, 0.54, -0.89, 11.84]])

LAMBDAS = {6: 1.771087, 8: 1.652797, 10: 1.553166, 12: 1.360032}   # as in the four main runs
MUS     = {6: 8.0,      8: 9.0,      10: 12.0,     12: 13.0}


def build_instance(n):
    """Everything classical about the n-asset instance, exactly as in the main runs."""
    B, lam, mu = n // 2, LAMBDAS[n], MUS[n]
    r = expected_returns_12[:n]
    C = covariance_12[:n, :n]
    N = 2 ** n
    bits = (np.arange(N)[:, None] >> np.arange(n)[None, :]) & 1
    cost = (lam * np.einsum("ki,ij,kj->k", bits, C, bits) - bits @ r
            + mu * (bits.sum(1) - B) ** 2)
    feas = bits.sum(1) == B

    Q = lam * C + mu * np.ones((n, n))
    L = r + 2 * mu * B * np.ones(n)
    offset = mu * B ** 2
    h = np.zeros(n)
    J = np.zeros((n, n))
    for i in range(n):
        offset += Q[i, i] / 2 - L[i] / 2
        h[i] += -Q[i, i] / 2 + L[i] / 2
    for i in range(n):
        for j in range(i + 1, n):
            cij = 2 * Q[i, j]
            offset += cij / 4
            h[i] -= cij / 4
            h[j] -= cij / 4
            J[i, j] += cij / 4
    scale = max(np.abs(h).max(), np.abs(J).max())
    h, J = h / scale, J / scale
    z = 1 - 2 * bits
    diag = z @ h
    for i in range(n):
        for j in range(i + 1, n):
            diag += J[i, j] * z[:, i] * z[:, j]
    assert np.abs(cost - (scale * diag + offset)).max() < 1e-8, "Ising mapping is wrong"

    return dict(n=n, B=B, lam=lam, mu=mu, names=[tickers[i] for i in range(n)],
                r=r, C=C, N=N, bits=bits, cost=cost, feas=feas, h=h, J=J,
                diag=diag, scale=float(scale), offset=float(offset),
                order=np.argsort(diag), C_opt=float(cost.min()),
                opt_index=int(cost.argmin()), C_worst=float(cost[feas].max()),
                C_mean_feas=float(cost[feas].mean()))


def qaoa_probs(inst, params, reps):
    """Noiseless QAOA distribution; params = [beta_0..., gamma_0...]."""
    n, N, diag = inst["n"], inst["N"], inst["diag"]
    betas, gammas = params[:reps], params[reps:]
    psi = np.ones(N, dtype=complex) / np.sqrt(N)
    for k in range(reps):
        psi = psi * np.exp(-1j * gammas[k] * diag)
        psi = psi.reshape([2] * n)
        cb, sb = np.cos(betas[k]), -1j * np.sin(betas[k])
        for q in range(n):
            ax = n - 1 - q
            psi = np.moveaxis(psi, ax, 0)
            a, b = psi[0].copy(), psi[1].copy()
            psi[0], psi[1] = cb * a + sb * b, sb * a + cb * b
            psi = np.moveaxis(psi, 0, ax)
        psi = psi.reshape(-1)
    return np.abs(psi) ** 2


def cvar(inst, probs, alpha):
    o = inst["order"]
    e, p = inst["diag"][o], probs[o]
    cum = np.cumsum(p)
    k = min(int(np.searchsorted(cum, alpha)) + 1, p.size)
    w = p[:k].copy()
    w[-1] -= max(cum[k - 1] - alpha, 0.0)
    return float(e[:k] @ w / w.sum()) if w.sum() > 0 else float(e[0])


def quality(inst, probs):
    feas, cost = inst["feas"], inst["cost"]
    fm = float(probs[feas].sum())
    cond = probs * feas / max(fm, 1e-15)
    mcf = float(cost @ cond)
    return dict(feas_mass=fm, mean_cost=float(cost @ probs), mean_cost_feas=mcf,
                ratio=float((inst["C_worst"] - mcf) / (inst["C_worst"] - inst["C_opt"])),
                p_opt=float(probs[inst["opt_index"]]),
                p_opt_feas=float(cond[inst["opt_index"]]))




# ======================================================================
#  Cost model (Eq. 7 of v2) and the device surrogate
# ======================================================================
JOB_FIXED_S = 3.00                                   # metered per-job overhead, s
T_SHOT = lambda d2q: 1e-6 * (352.6 + 0.2673 * d2q)   # metered time per shot, s


def n2q(n, p):
    return 3 * p * comb(n, 2)


def d2q(n, p):
    return 3 * p * n


def eta_law(n, p):
    """Fitted effective depolarising strength on ibm_fez (Eq. 9 of v2)."""
    return 1.0 - np.exp(-(0.19 + 1.35e-3 * n2q(n, p)))


def readout_channel(probs, n, e_ro):
    """Independent symmetric bit flips of probability e_ro on every qubit."""
    if e_ro <= 0:
        return probs
    t = probs.reshape([2] * n)
    for ax in range(n):
        t = (1 - e_ro) * t + e_ro * np.flip(t, axis=ax)
    return t.reshape(-1)


class Device:
    """Surrogate of ibm_fez: P_dev = R[(1-eta) P_ideal + eta U], sampled with shots.

    drift: relative standard deviation of eta from one job to the next
    (all rows of one job share the same eta, as they share one calibration).
    """

    def __init__(self, inst, p, rng, eta=None, e_ro=0.015, drift=0.03):
        self.inst, self.p, self.rng = inst, p, rng
        self.eta = eta_law(inst["n"], p) if eta is None else eta
        self.e_ro, self.drift = e_ro, drift
        self.jobs, self.shots, self.qpu = 0, 0, 0.0

    def expected(self, x, eta=None):
        eta = self.eta if eta is None else eta
        P = qaoa_probs(self.inst, np.asarray(x, float), self.p)
        P = (1 - eta) * P + eta / P.size
        return readout_channel(P, self.inst["n"], self.e_ro)

    def run(self, rows, shots):
        """ONE job: len(rows) parameter vectors, `shots` shots each -> list of empirical dists."""
        rows = np.atleast_2d(rows)
        eta = float(np.clip(self.eta * (1 + self.drift * self.rng.standard_normal()), 0, 1))
        out = []
        for x in rows:
            P = self.expected(x, eta)
            c = self.rng.multinomial(shots, P / P.sum())
            out.append(c / shots)
        self.jobs += 1
        self.shots += shots * len(rows)
        self.qpu += JOB_FIXED_S + T_SHOT(d2q(self.inst["n"], self.p)) * shots * len(rows)
        return out


def shot_tolerance(inst, dist0, shots_each, factor=0.5):
    """Algorithm 1: eps = factor * sigma / sqrt(shots), sigma measured on row 0."""
    d = inst["diag"]
    sd = np.sqrt(max(0.0, dist0 @ d ** 2 - (d @ dist0) ** 2))
    return factor * sd / np.sqrt(shots_each)


def linear_ramp(p, dt):
    k = np.arange(1, p + 1)
    return np.concatenate([dt * (1 - (k - 0.5) / p), -dt * k / p])


# ======================================================================
#  Optimizers in ask/tell form.  ask() -> rows of ONE job;  tell(dists).
#  Every optimizer exposes .x_ret: the point it would return if stopped now.
# ======================================================================
class JBPS:
    """Job-batched pattern search (Algorithm 1), with ablation switches.

    stencil   'axial'  : x +- rho e_i                      (the method)
              'random' : 4p random directions of norm rho, redrawn every job
    momentum  include the pattern-move probe 2x - x_prev
    tol       factor multiplying sigma/sqrt(shots) in the acceptance test (0 = greedy)
    """
    name = "JBPS"

    def __init__(self, inst, x0, rho0=0.25, stencil="axial", momentum=True, tol=0.5,
                 rho_max=np.pi / 2, rho_min=0.02, grow=1.3, shrink=0.6, rng=None):
        self.inst = inst
        self.x = np.array(x0, float)
        self.x_prev = self.x.copy()
        self.rho = rho0
        self.stencil, self.momentum, self.tol = stencil, momentum, tol
        self.rho_max, self.rho_min, self.grow, self.shrink = rho_max, rho_min, grow, shrink
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.M = 4 * (self.x.size // 2) + 2

    @property
    def x_ret(self):
        return self.x.copy()

    def ask(self):
        d = self.x.size
        rows = [self.x.copy()]
        if self.stencil == "axial":
            for i in range(d):
                for s in (+1, -1):
                    y = self.x.copy()
                    y[i] += s * self.rho
                    rows.append(y)
        else:
            for _ in range(2 * d):
                u = self.rng.standard_normal(d)
                rows.append(self.x + self.rho * u / np.linalg.norm(u))
        step = self.x - self.x_prev
        if self.momentum and np.linalg.norm(step) > 1e-9:
            rows.append(self.x + step)
        self.rows = np.array(rows)
        return self.rows

    def tell(self, dists, shots_each, alpha=0.5):
        v = np.array([cvar(self.inst, q, alpha) for q in dists])
        eps = shot_tolerance(self.inst, dists[0], shots_each, self.tol)
        j = int(np.argmin(v))
        moved = j != 0 and v[j] < v[0] - eps
        if moved:
            self.x_prev, self.x = self.x.copy(), self.rows[j].copy()
            self.rho = min(self.rho * self.grow, self.rho_max)
        else:
            self.rho = max(self.rho * self.shrink, self.rho_min)
        return v


class SerialPatternSearch:
    """The same stencil and acceptance rule, but ONE trial point per job.

    The incumbent value is the one measured when it was accepted (no re-measurement);
    the tolerance uses the sigma measured at that time.  Separates batching from the stencil.
    """
    name = "serial PS"

    def __init__(self, inst, x0, rho0=0.25, tol=0.5, rho_max=np.pi / 2, rho_min=0.02,
                 grow=1.3, shrink=0.6):
        self.inst = inst
        self.x = np.array(x0, float)
        self.rho, self.tol = rho0, tol
        self.rho_max, self.rho_min, self.grow, self.shrink = rho_max, rho_min, grow, shrink
        self.fx = None            # incumbent value, measured in an earlier job
        self.eps = 0.0
        self.queue = []
        self.M = 1

    @property
    def x_ret(self):
        return self.x.copy()

    def _fill(self):
        d = self.x.size
        self.queue = [self.x + s * self.rho * np.eye(d)[i] for i in range(d) for s in (+1, -1)]
        self.any_success = False

    def ask(self):
        if self.fx is None:
            self.cur = self.x.copy()
        else:
            if not self.queue:
                self._fill()
            self.cur = self.queue.pop(0)
        return np.atleast_2d(self.cur)

    def tell(self, dists, shots_each, alpha=0.5):
        v = cvar(self.inst, dists[0], alpha)
        if self.fx is None:
            self.fx = v
            self.eps = shot_tolerance(self.inst, dists[0], shots_each, self.tol)
            self._fill()
            return np.array([v])
        if v < self.fx - self.eps:                         # opportunistic poll: move at once
            self.x, self.fx = self.cur.copy(), v
            self.eps = shot_tolerance(self.inst, dists[0], shots_each, self.tol)
            self.rho = min(self.rho * self.grow, self.rho_max)
            self._fill()
        elif not self.queue:                               # full poll failed
            self.rho = max(self.rho * self.shrink, self.rho_min)
            self._fill()
        return np.array([v])


class _ThreadedSerial:
    """Turns a callback-style scipy minimizer into ask/tell (one evaluation per job)."""

    def __init__(self, fun_runner):
        self._qx, self._qv = queue.Queue(), queue.Queue()
        self.done = False

        def f(x):
            self._qx.put(np.array(x, float))
            v = self._qv.get()
            if v is None:
                raise _Halt
            return v

        def target():
            try:
                fun_runner(f)
            except _Halt:
                pass
            except Exception as e:      # pragma: no cover
                self.err = e
            self.done = True
            self._qx.put(None)

        self.th = threading.Thread(target=target, daemon=True)
        self.th.start()

    def next_x(self):
        return self._qx.get()

    def send(self, v):
        self._qv.put(v)

    def close(self):
        if not self.done:
            self._qv.put(None)
            self.th.join(timeout=5)


class _Halt(Exception):
    pass


class COBYLA:
    """Serial COBYLA, one function evaluation per job.  x_ret = best measured point so far
    (what a user stopping at this job would return)."""
    name = "COBYLA"

    def __init__(self, inst, x0, rho0=0.25):
        self.inst = inst
        self.best_v, self.best_x = np.inf, np.array(x0, float)
        self.M = 1
        self._t = _ThreadedSerial(lambda f: minimize(
            f, np.array(x0, float), method="COBYLA",
            options={"maxiter": 100000, "rhobeg": rho0, "tol": 1e-6}))

    @property
    def x_ret(self):
        return self.best_x.copy()

    def ask(self):
        x = None if self._t.done else self._t.next_x()
        if x is None:                         # COBYLA terminated: re-measure its best point
            x = self.best_x.copy()
        self.cur = x
        return np.atleast_2d(x)

    def tell(self, dists, shots_each, alpha=0.5):
        v = cvar(self.inst, dists[0], alpha)
        if v < self.best_v:
            self.best_v, self.best_x = v, self.cur.copy()
        if not self._t.done:
            self._t.send(v)
        return np.array([v])

    def close(self):
        self._t.close()


class BatchedSPSA:
    """SPSA with K = M/2 simultaneous-perturbation pairs per job (2K = M rows).

    Gains follow Spall (1998): a_k = a/(k+1+A)^0.602, c_k = c/(k+1)^0.101, A = 0.1*J.
    a is self-calibrated from the first job (no extra evaluations) so that the first
    step has length `step0`, as in Qiskit's SPSA.calibrate.  x_ret = current iterate.
    """
    name = "batched SPSA"

    def __init__(self, inst, x0, c=0.1, step0=0.25, n_jobs=10, rng=None, K=None):
        self.inst = inst
        self.x = np.array(x0, float)
        d = self.x.size
        self.K = K if K is not None else (4 * (d // 2) + 2) // 2
        self.M = 2 * self.K
        self.c0, self.step0, self.A = c, step0, 0.1 * n_jobs
        self.a = None
        self.k = 0
        self.rng = rng if rng is not None else np.random.default_rng(0)

    @property
    def x_ret(self):
        return self.x.copy()

    def ask(self):
        d = self.x.size
        self.ck = self.c0 / (self.k + 1) ** 0.101
        self.D = self.rng.choice([-1.0, 1.0], size=(self.K, d))
        rows = []
        for Di in self.D:
            rows += [self.x + self.ck * Di, self.x - self.ck * Di]
        return np.array(rows)

    def tell(self, dists, shots_each, alpha=0.5):
        v = np.array([cvar(self.inst, q, alpha) for q in dists])
        fp, fm = v[0::2], v[1::2]
        g = ((fp - fm) / (2 * self.ck))[:, None] * self.D        # 1/Delta == Delta for +-1
        g = g.mean(0)
        if self.a is None:
            gn = max(np.linalg.norm(g), 1e-9)
            self.a = self.step0 * (1 + self.A) ** 0.602 / gn
        ak = self.a / (self.k + 1 + self.A) ** 0.602
        self.x = self.x - ak * g
        self.k += 1
        return v


class CMAES:
    """CMA-ES with population M (pycma).  x_ret = distribution mean."""
    name = "CMA-ES"

    def __init__(self, inst, x0, sigma0=0.25, popsize=None, seed=1):
        import cma
        d = len(x0)
        self.inst = inst
        self.M = popsize if popsize is not None else 4 * (d // 2) + 2
        self.es = cma.CMAEvolutionStrategy(list(map(float, x0)), sigma0,
                                           {"popsize": self.M, "seed": seed, "verbose": -9})

    @property
    def x_ret(self):
        return np.array(self.es.mean, float)

    def ask(self):
        self.rows = np.array(self.es.ask())
        return self.rows

    def tell(self, dists, shots_each, alpha=0.5):
        v = np.array([cvar(self.inst, q, alpha) for q in dists])
        self.es.tell(list(self.rows), list(v))
        return v


class FDAdam:
    """Batched central finite-difference gradient (incumbent + 2*2p shifted rows = 4p+1 rows)
    followed by an Adam step.  The parameter-shift rule is exact only for the mixer angles
    here (the cost layer has non-integer spectrum), so central differences are used for all."""
    name = "FD-gradient Adam"

    def __init__(self, inst, x0, h=0.15, lr=0.1, b1=0.9, b2=0.999):
        self.inst = inst
        self.x = np.array(x0, float)
        self.h, self.lr, self.b1, self.b2 = h, lr, b1, b2
        self.m = np.zeros_like(self.x)
        self.v2 = np.zeros_like(self.x)
        self.t = 0
        self.M = 2 * self.x.size + 1

    @property
    def x_ret(self):
        return self.x.copy()

    def ask(self):
        d = self.x.size
        rows = [self.x.copy()]
        for i in range(d):
            for s in (+1, -1):
                y = self.x.copy()
                y[i] += s * self.h
                rows.append(y)
        return np.array(rows)

    def tell(self, dists, shots_each, alpha=0.5):
        v = np.array([cvar(self.inst, q, alpha) for q in dists])
        g = (v[1::2] - v[2::2]) / (2 * self.h)
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * g
        self.v2 = self.b2 * self.v2 + (1 - self.b2) * g * g
        mh = self.m / (1 - self.b1 ** self.t)
        vh = self.v2 / (1 - self.b2 ** self.t)
        self.x = self.x - self.lr * mh / (np.sqrt(vh) + 1e-8)
        return v


# ======================================================================
#  Driving an optimizer for J jobs
# ======================================================================
def run_arm(opt, dev, n_jobs, job_shots, alpha=0.5, shots_each=None, record_expected=True):
    """Run `opt` for n_jobs jobs on `dev`.  Each job carries job_shots shots in total, split
    equally over the rows (or `shots_each` per row if given).  Returns a per-job trace of the
    point the optimizer would return, its noiseless ratio and its expected device ratio."""
    inst, p = dev.inst, dev.p
    tr = dict(x=[], ideal=[], dev=[], shots=[], qpu=[])
    for j in range(n_jobs):
        rows = opt.ask()
        se = shots_each if shots_each is not None else max(1, job_shots // len(rows))
        dists = dev.run(rows, se)
        opt.tell(dists, se, alpha)
        xr = opt.x_ret
        tr["x"].append(xr.tolist())
        tr["shots"].append(se * len(rows))
        tr["qpu"].append(dev.qpu)
        tr["ideal"].append(quality(inst, qaoa_probs(inst, xr, p))["ratio"])
        if record_expected:
            tr["dev"].append(quality(inst, dev.expected(xr))["ratio"])
    if hasattr(opt, "close"):
        opt.close()
    return tr
