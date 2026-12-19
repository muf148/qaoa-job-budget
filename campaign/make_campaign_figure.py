"""Figure and numbers for the checkpoint campaign (NB19) and the depth test (NB20).

Run in this folder:  python make_campaign_figure.py
Metered processor time is read from the runtime's stored metrics
(metrics.usage.qpu_charge_time_seconds), which is present for every job.
"""
import json, os, sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jbps_core as core

mpl.rcParams.update({"font.family": "serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "grid.linewidth": 0.4, "grid.color": "#c8c8c8", "grid.alpha": 0.6,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})
BLUE, RED, GREEN, BLACK = "#3F6E9A", "#B4504A", "#5B8C5A", "#2E2E2E"
R_UNIF, R_REF = 0.456, 0.784
R_T = R_UNIF + 0.9 * (R_REF - R_UNIF)
ARMS = ["JBPS", "batched SPSA", "COBYLA", "COBYLA low-shot"]
STY = {"JBPS": (BLUE, "-", "o", "JBPS"), "batched SPSA": (GREEN, "-", "s", "batched SPSA"),
       "COBYLA": (RED, "-", "x", "COBYLA"), "COBYLA low-shot": (RED, "--", "+", "COBYLA, 1/14 shots")}


def find(name):
    return os.path.join(HERE, name)


def boot_ci(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(x[rng.integers(0, len(x), (B, len(x)))].mean(1), [2.5, 97.5])


def campaign():
    d = json.load(open(find("qaoa_jobs_checkpoint_campaign_8assets_ibm_fez.json")))
    CP, CPL = d["provenance"]["checkpoints"], d["provenance"]["checkpoints_low"]
    S = d["starts"]
    ro = np.array([[[{(q["arm"], q["checkpoint"]): q["ratio"] for q in s["readout"]}[(a, c)]
                     for c in (CPL if "low" in a else CP)] for a in ARMS] for s in S])
    start = np.array([[q["ratio"] for q in s["readout"] if q["arm"] == "start"][0] for s in S])
    g0 = np.array([[q["ratio"] for q in s["readout"] if q["arm"] == "gamma0"][0] for s in S])
    return d, CP, CPL, ro, start, g0


def depth():
    d = json.load(open(find("qaoa_jobs_depth_hwopt_12assets_ibm_fez.json")))
    inst = core.build_instance(12)
    rng = np.random.default_rng(1)
    out = {}
    for pb in d["ledger"]["log"][-1]["pubs"]:
        p = int(pb["key"])
        for name, cnt in zip(("jbps", "noiseless_opt"), pb["counts"]):
            v = np.zeros(2 ** 12)
            for k, c in cnt.items():
                v[int(k)] = c
            r = core.quality(inst, v / v.sum())["ratio"]
            bs = [core.quality(inst, rng.multinomial(int(v.sum()), v / v.sum()) / v.sum())["ratio"]
                  for _ in range(400)]
            out[(p, name)] = (r, float(np.std(bs)))
        out[(p, "ideal")] = d["traces"][str(p)]["ideal_ratio"][-1]
    return d, out


def fig_campaign():
    d, CP, CPL, ro, start, g0 = campaign()
    dd, dep = depth()
    ns = len(ro)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(7.1, 3.1), gridspec_kw=dict(width_ratios=[1.35, 1, 0.9]))
    x = np.array(CP, float)
    for k, a in enumerate(ARMS):
        col, ls, mk, lab = STY[a]
        m, se = ro[:, k].mean(0), ro[:, k].std(0, ddof=1) / np.sqrt(ns)
        off = {0: -0.06, 1: 0.06, 2: 0.0, 3: 0.12}[k]
        a1.errorbar(x * (1 + off * 0.5), m, yerr=se, color=col, ls=ls, marker=mk, ms=4, mec=col, mew=1.0,
                    lw=1.6 if ls == "-" else 1.3, elinewidth=0.9, capsize=1.5, label=lab)
    a1.axhline(R_T, color=BLACK, ls=":", lw=1.0)
    a1.text(1.015, R_T, r"$r^\star$", fontsize=8, ha="left", va="center", transform=a1.get_yaxis_transform())
    a1.axhline(start.mean(), color=BLACK, ls="-.", lw=0.8)
    a1.text(11.5, start.mean() - 0.004, "start points", fontsize=6.8, ha="right", va="top")
    a1.set_xscale("log"); a1.set_xticks(CP); a1.set_xticklabels([str(c) for c in CP]); a1.minorticks_off()
    a1.set_xlabel("jobs (dashed: equal metered time)")
    a1.set_xlim(0.9, 12)
    a1.set_ylabel("read-out ratio $r$"); a1.grid()
    a1.legend(frameon=False, fontsize=6.6, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.2))
    a1.set_title("(a) independent read-outs, $n=8$, $p=3$", fontsize=8, loc="left")

    for k, a, dx in [(0, "JBPS", -0.12), (1, "batched SPSA", 0.0), (3, "COBYLA low-shot", 0.12)]:
        col, ls, mk, lab = STY[a]
        diff = ro[:, k] - ro[:, 2]
        ci = np.array([boot_ci(diff[:, j]) for j in range(len(CP))])
        mm = diff.mean(0)
        a2.errorbar(np.arange(len(CP)) + dx, mm, yerr=[mm - ci[:, 0], ci[:, 1] - mm], color=col,
                    marker=mk, ms=4, mec=col, mew=1.0, ls="none", elinewidth=1.0, capsize=1.5, label=lab)
    a2.axhline(0, color=BLACK, lw=0.8)
    a2.set_xticks(range(len(CP))); a2.set_xticklabels([str(c) for c in CP])
    a2.set_xlabel("jobs"); a2.set_ylabel("read-out gain over COBYLA"); a2.grid(axis="y")
    a2.legend(frameon=False, fontsize=6.6, loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.2))
    a2.set_title("(b) paired difference, 95% CI", fontsize=8, loc="left")

    ps = [2, 3, 5]
    xx = np.arange(3)
    a3.plot(xx, [dep[(p, "ideal")] for p in ps], "^-.", color=BLACK, lw=1.0, ms=4, label="noiseless, JBPS point")
    for name, col, mk, ls, lab, dx in [("jbps", BLUE, "o", "-", "device, JBPS point", -0.05),
                                      ("noiseless_opt", RED, "s", "--", "device, classical optimum", 0.05)]:
        a3.errorbar(xx + dx, [dep[(p, name)][0] for p in ps], yerr=[2 * dep[(p, name)][1] for p in ps],
                    color=col, marker=mk, ls=ls, ms=4, lw=1.4, elinewidth=0.9, capsize=1.5, label=lab)
    a3.axhline(0.505, color=BLACK, ls=":", lw=1.0)
    a3.text(2.1, 0.515, "uniform", fontsize=6.8, ha="right")
    a3.set_xticks(xx); a3.set_xticklabels([str(p) for p in ps]); a3.set_xlabel("depth $p$")
    a3.set_ylabel("ratio $r$"); a3.grid(axis="y"); a3.set_ylim(0.48, 0.96)
    a3.legend(frameon=False, fontsize=6.2, loc="upper center", ncol=1, bbox_to_anchor=(0.45, -0.2))
    a3.set_title("(c) depth, $n=12$", fontsize=8, loc="left")
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(HERE, "fig_campaign.pdf"))
    plt.close(fig)
    print("wrote fig_campaign.pdf")


def numbers():
    d, CP, CPL, ro, start, g0 = campaign()
    L = d["ledger"]["log"]; byid = {e["id"]: e for e in L}
    ch = lambda e: e["metrics"]["usage"]["qpu_charge_time_seconds"]
    ns = len(ro)
    print("campaign: jobs", len(L), "metered QPU", sum(ch(e) for e in L), "s; shots", d["ledger"]["shots"])
    for k, a in enumerate(ARMS):
        print(f"  {a:16s}", "  ".join(f"{m:.3f}({s:.3f})" for m, s in
              zip(ro[:, k].mean(0), ro[:, k].std(0, ddof=1) / np.sqrt(ns))))
    print("  start", start.mean().round(3), "gamma0", g0.mean().round(3), g0.min().round(3), g0.max().round(3))
    pred = np.array([e["qpu_predicted"] for e in L]); c = np.array([ch(e) for e in L])
    print("  Eq.(1) predicted total", pred.sum().round(0), "charged", c.sum(), "ratio", (pred.sum() / c.sum()).round(3))
    for t in ["_JBPS_", "_batchedSPSA_", "_COBYLA_", "_COBYLAlow-shot_", "readout"]:
        m = [(e["qpu_predicted"], ch(e), e["metrics"]["circuits_execution_time_ns"]/1e9) for e in L if t in e["tag"]]
        print("   ", t, "pred %.2f charged %.2f exec %.2f" % tuple(np.mean(m, 0)))
    dd, dep = depth()
    for key, v in dep.items():
        print("  depth", key, np.round(v, 4))
    LL = dd["ledger"]["log"]
    print("  depth test: jobs", len(LL), "QPU", sum(ch(e) for e in LL), "wall", round(sum(e["wall"] for e in LL)))


if __name__ == "__main__":
    numbers()
    fig_campaign()
