"""Jobs, wall time and metered QPU to the target, with the charge read from the stored metrics.

Usage: python analyze_metered_time.py qaoa_jobs_checkpoint_campaign_8assets_ibm_fez.json
See PROTOCOL.md, Section 8, for why the charge is not taken from the ledger's qpu_usage.
"""
import sys, json
import numpy as np

R_TARGET = 0.456 + 0.9 * (0.784 - 0.456)
ARMS = ["JBPS", "batched SPSA", "COBYLA", "COBYLA low-shot"]

d = json.load(open(sys.argv[1]))
log = d["ledger"]["log"]
charge = {e["id"]: e["metrics"]["usage"]["qpu_charge_time_seconds"] for e in log}
CP, CPL = d["provenance"]["checkpoints"], d["provenance"]["checkpoints_low"]
print(f"{len(log)} jobs, metered QPU {sum(charge.values())} s, "
      f"{sum(not e['usage_ok'] for e in log)} jobs with usage_ok = false")
for a in ARMS:
    cps = CPL if a == "COBYLA low-shot" else CP
    jobs, walls, qpus = [], [], []
    for s in d["starts"]:
        ro = {(q["arm"], q["checkpoint"]): q["ratio"] for q in s["readout"]}
        tr = s["traces"][a]
        q = [charge[j] for j in tr["job_ids"]]
        hit = [c for c in cps if ro[(a, c)] >= R_TARGET]
        if hit:
            c = hit[0]
            jobs.append(c); walls.append(sum(tr["wall"][:c])); qpus.append(sum(q[:c]))
        else:
            jobs.append(np.inf); walls.append(np.inf); qpus.append(np.inf)
    print(f"  {a:16s} reached {int(np.isfinite(jobs).sum())}/{len(jobs)}; median jobs {np.median(jobs)}, "
          f"wall {np.median(walls):.0f} s, QPU {np.median(qpus):.0f} s; per start jobs {jobs}")
