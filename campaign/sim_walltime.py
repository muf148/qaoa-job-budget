"""Synthetic wall-time study: quality reached vs. synthetic time
T = sum_jobs (t_job + t_shot * shots_in_job), for a sweep of the per-job overhead t_job.
Long traces are simulated once per arm and seed; time is mapped afterwards."""
import sys, json, time
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, '.')
import jbps_core as c

n, p, SPS, NSEED = 8, 3, 1024, 60
M = 4 * p + 2
JOB_SHOTS = M * SPS
inst = c.build_instance(n)
JMAX = 40

ARMS = {
    "JBPS":            dict(mk=lambda x0, s: c.JBPS(inst, x0, rng=np.random.default_rng(s)), jobs=JMAX, shots=JOB_SHOTS),
    "batched SPSA":    dict(mk=lambda x0, s: c.BatchedSPSA(inst, x0, n_jobs=JMAX, rng=np.random.default_rng(s)), jobs=JMAX, shots=JOB_SHOTS),
    "FD-gradient Adam":dict(mk=lambda x0, s: c.FDAdam(inst, x0), jobs=JMAX, shots=JOB_SHOTS),
    "CMA-ES":          dict(mk=lambda x0, s: c.CMAES(inst, x0, seed=s), jobs=JMAX, shots=JOB_SHOTS),
    "COBYLA":          dict(mk=lambda x0, s: c.COBYLA(inst, x0), jobs=JMAX, shots=JOB_SHOTS),
    "COBYLA low-shot": dict(mk=lambda x0, s: c.COBYLA(inst, x0), jobs=JMAX * M, shots=SPS),
}

def one(seed):
    rs = np.random.default_rng(seed)
    x0 = c.linear_ramp(p, rs.uniform(0.3, 0.9))
    out = {}
    for k, (nm, a) in enumerate(ARMS.items()):
        dev = c.Device(inst, p, np.random.default_rng(seed * 31 + k))
        tr = c.run_arm(a["mk"](x0, seed), dev, a["jobs"], a["shots"])
        out[nm] = dict(dev=tr["dev"], ideal=tr["ideal"], shots=tr["shots"])
    return out

if __name__ == "__main__":
    t = time.time()
    with Pool() as pool:
        res = pool.map(one, range(2000, 2000 + NSEED))
    json.dump(dict(n=n, p=p, sps=SPS, M=M, res=res), open("sim_walltime_n8_p3.json", "w"))
    print(f"done {time.time()-t:.0f}s")
    ts = c.T_SHOT(c.d2q(n, p))
    def q_at(nm, T, tjob, key="dev"):
        vals = []
        for r in res:
            tt = np.cumsum([tjob + ts * s for s in r[nm]["shots"]])
            k = np.searchsorted(tt, T, side="right")
            x0q = r["COBYLA"][key][0]  # placeholder never used when k>0
            vals.append(r[nm][key][k - 1] if k > 0 else np.nan)
        return np.nanmean(vals)
    for tjob in [0.0, 0.3, 1, 3, 10, 20]:
        print(f"\nt_job = {tjob} s  (one JBPS job = {tjob + ts*JOB_SHOTS:.1f} s, one low-shot eval = {tjob + ts*SPS:.2f} s)")
        for T in [30, 60, 120, 300]:
            row = "  T=%4ds " % T + " ".join(f"{nm[:10]:>10s}={q_at(nm, T, tjob):.3f}" for nm in ARMS)
            print(row)
