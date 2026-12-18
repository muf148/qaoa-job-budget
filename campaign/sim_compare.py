"""Matched-budget comparison of all arms on the device surrogate (n, p, J from argv)."""
import sys, json, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
import jbps_core as c

n, p, J, NSEED, SPS = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
SEED0 = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
M = 4 * p + 2
JOB_SHOTS = M * SPS
inst = c.build_instance(n)

def arms(x0, seed):
    r = lambda k: np.random.default_rng(seed * 100 + k)
    return {
        "JBPS":            (lambda: c.JBPS(inst, x0, rng=r(1)), J, None),
        "COBYLA":          (lambda: c.COBYLA(inst, x0), J, None),
        "COBYLA low-shot": (lambda: c.COBYLA(inst, x0), None, SPS),   # J set below
        "batched SPSA":    (lambda: c.BatchedSPSA(inst, x0, n_jobs=J, rng=r(2)), J, None),
        "CMA-ES":          (lambda: c.CMAES(inst, x0, seed=seed + 1), J, None),
        "FD-gradient Adam":(lambda: c.FDAdam(inst, x0), J, None),
        "serial PS":       (lambda: c.SerialPatternSearch(inst, x0), J, None),
        "JBPS no momentum":(lambda: c.JBPS(inst, x0, momentum=False, rng=r(1)), J, None),
        "JBPS tol 0":      (lambda: c.JBPS(inst, x0, tol=0.0, rng=r(1)), J, None),
        "JBPS tol 1":      (lambda: c.JBPS(inst, x0, tol=1.0, rng=r(1)), J, None),
        "JBPS tol 2":      (lambda: c.JBPS(inst, x0, tol=2.0, rng=r(1)), J, None),
        "random batch":    (lambda: c.JBPS(inst, x0, stencil="random", rng=r(1)), J, None),
    }

def one(seed):
    rs = np.random.default_rng(seed)
    dt = rs.uniform(0.3, 0.9)
    x0 = c.linear_ramp(p, dt)
    out = dict(seed=seed, dt=dt)
    # low-shot COBYLA: same metered QPU time as J full jobs (Eq. 7, 3 s overhead)
    tq = lambda shots: c.JOB_FIXED_S + c.T_SHOT(c.d2q(n, p)) * shots
    J_ls = int(J * tq(JOB_SHOTS) / tq(SPS))
    for name, (mk, Jn, se) in arms(x0, seed).items():
        dev = c.Device(inst, p, np.random.default_rng(seed * 7 + hash(name) % 1000))
        if name == "COBYLA low-shot":
            tr = c.run_arm(mk(), dev, J_ls, SPS)
        else:
            tr = c.run_arm(mk(), dev, Jn, JOB_SHOTS)
        tr.pop("x")
        out[name] = tr
    return out

if __name__ == "__main__":
    t = time.time()
    with Pool() as pool:
        res = pool.map(one, range(SEED0, SEED0 + NSEED))
    json.dump(dict(n=n, p=p, J=J, sps=SPS, M=M, job_shots=JOB_SHOTS, res=res),
              open(f"sim_compare_n{n}_p{p}_J{J}_s{SPS}.json", "w"))
    print(f"done {time.time()-t:.0f}s")
    names = [k for k in res[0] if k not in ("seed", "dt")]
    print(f"{'arm':18s} {'jobs':>4s} ideal@1  ideal@3  ideal@J   dev@1   dev@3   dev@J")
    for nm in names:
        I = np.array([r[nm]["ideal"] for r in res]); D = np.array([r[nm]["dev"] for r in res])
        jj = I.shape[1]
        f = lambda A, k: f"{A[:, k].mean():.3f}"
        print(f"{nm:18s} {jj:4d}  {f(I,0)}   {f(I,2)}   {f(I,-1)}   {f(D,0)}  {f(D,2)}  {f(D,-1)}")
