"""Prespecified analysis of NB19 (PROTOCOL.md section 5).  Usage: python analyze_campaign.py <json>"""
import sys, json, itertools
import numpy as np

R_UNIF, R_REF = 0.456, 0.784                      # n = 8 uniform baseline; depth-scan p = 3 read-out
R_TARGET = R_UNIF + 0.9 * (R_REF - R_UNIF)        # = 0.751, fixed in PROTOCOL.md
ARMS = ["JBPS", "batched SPSA", "COBYLA", "COBYLA low-shot"]

d = json.load(open(sys.argv[1]))
pv = d["provenance"]
CP, CPL = pv["checkpoints"], pv["checkpoints_low"]
cps = lambda a: CPL if a == "COBYLA low-shot" else CP
S = d["starts"]
ns = len(S)
ro = np.full((ns, len(ARMS), len(CP)), np.nan)
for i, s in enumerate(S):
    m = {(q["arm"], q["checkpoint"]): q["ratio"] for q in s["readout"]}
    for k, a in enumerate(ARMS):
        for j, cp in enumerate(cps(a)):
            ro[i, k, j] = m[(a, cp)]

def boot_ci(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (B, len(x)))
    m = x[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])

def signflip_p(x, alternative="greater"):
    """Exact paired sign-flip permutation test over starts."""
    obs = x.mean()
    sims = np.array([np.mean(x * np.array(sg)) for sg in itertools.product([1, -1], repeat=len(x))])
    if alternative == "greater":
        return np.mean(sims >= obs - 1e-12)
    return np.mean(np.abs(sims) >= abs(obs) - 1e-12)

print(f"{ns} starts; target r >= {R_TARGET:.3f}\n")
print("Read-out approximation ratio (mean over starts) at checkpoints", CP, "(low-shot:", CPL, ")")
for k, a in enumerate(ARMS):
    print(f"  {a:16s} " + "  ".join(f"{ro[:, k, j].mean():.3f}±{ro[:, k, j].std(ddof=1)/np.sqrt(ns):.3f}"
                                      for j in range(len(CP))))

print("\nPrimary (H1): paired difference vs COBYLA at checkpoints 1, 2, 3 (one-sided)")
for k, a in [(0, "JBPS"), (1, "batched SPSA")]:
    for j in range(3):
        x = ro[:, k, j] - ro[:, 2, j]
        lo, hi = boot_ci(x)
        print(f"  {a:12s} job {CP[j]}: {x.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  p = {signflip_p(x):.3f}")

print("\nSecondary (H3): JBPS - batched SPSA (two-sided)")
for j in range(len(CP)):
    x = ro[:, 0, j] - ro[:, 1, j]
    lo, hi = boot_ci(x)
    print(f"  job {CP[j]:2d}: {x.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  p = {signflip_p(x, 'two'):.3f}")

print("\nSecondary (H4): JBPS - COBYLA low-shot at matched metered QPU (two-sided)")
for j in range(len(CP)):
    x = ro[:, 0, j] - ro[:, 3, j]
    lo, hi = boot_ci(x)
    print(f"  JBPS job {CP[j]:2d} vs low-shot job {CPL[j]:2d}: {x.mean():+.3f}  [{lo:+.3f}, {hi:+.3f}]  "
          f"p = {signflip_p(x, 'two'):.3f}")

print("\nTarget reached: jobs, measured wall time and metered QPU to the first checkpoint >= target")
for k, a in enumerate(ARMS):
    jobs, walls, qpus = [], [], []
    for i, s in enumerate(S):
        hit = np.nonzero(ro[i, k] >= R_TARGET)[0]
        tr = s["traces"][a]
        if hit.size:
            cp = cps(a)[hit[0]]
            jobs.append(cp); walls.append(sum(tr["wall"][:cp])); qpus.append(sum(tr["qpu"][:cp]))
        else:
            jobs.append(np.inf); walls.append(np.inf); qpus.append(np.inf)
    jobs, walls, qpus = map(np.array, (jobs, walls, qpus))
    reached = np.isfinite(jobs).sum()
    med = lambda v: np.median(v) if np.isfinite(np.median(v)) else float("inf")
    print(f"  {a:16s} reached {reached}/{ns}; median jobs {med(jobs)}, wall {med(walls):.0f} s, "
          f"QPU {med(qpus):.0f} s;  per start jobs {jobs.tolist()}")

g0 = [q["ratio"] for s in S for q in s["readout"] if q["arm"] == "gamma0"]
st = [q["ratio"] for s in S for q in s["readout"] if q["arm"] == "start"]
print(f"\ngamma = 0 control: {np.mean(g0):.3f} (uniform {R_UNIF});  start points: {np.mean(st):.3f}")
