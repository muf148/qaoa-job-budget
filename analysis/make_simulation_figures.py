"""Figures of the simulation study and the concept sketch.  Run from analysis/; writes to analysis/figures/."""
import json, os, sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figures as mf                      # shared style, colours, save()

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "campaign", "sim_results")
BLUE, RED, BLACK = mf.BLUE, mf.RED, mf.BLACK
GREEN = mf.GREEN
GREY = "#9A9A9A"
T_SHOT = lambda d2q: 1e-6 * (352.6 + 0.2673 * d2q)

STYLE = {   # colour, linestyle, marker, label
    "JBPS":             (BLUE, "-", "o", "JBPS"),
    "batched SPSA":     (GREEN, "-", "s", "batched SPSA"),
    "CMA-ES":           (GREY, "-", "^", "CMA-ES (pop. 14)"),
    "FD-gradient Adam": (GREY, "--", "v", "FD gradient + Adam"),
    "random batch":     (GREY, ":", "D", "random-direction batch"),
    "COBYLA":           (RED, "-", "x", "COBYLA"),
    "COBYLA low-shot":  (RED, "--", "+", "COBYLA, 1/14 shots"),
    "serial PS":        (BLACK, ":", "o", "serial pattern search"),
}


def load(name):
    return json.load(open(os.path.join(DATA, name)))


# ------------------------------------------------------------------ concept
def fig_concept():
    """What one job holds, n = 8, p = 3 settings of the campaign."""
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 1.9))
    spec = [("JBPS", 14, BLUE, "14 rows × 1024"),
            ("batched SPSA", 14, GREEN, "7 pairs × 1024"),
            ("COBYLA", 1, RED, "1 row × 14 336"),
            ("COBYLA, low-shot", 1, RED, "1 row × 1024")]
    for ax, (title, rows, col, sub) in zip(axes, spec):
        h = 1.0 if title != "COBYLA, low-shot" else 1 / 14
        ax.add_patch(plt.Rectangle((0, 0), 1, 1, fc="none", ec=BLACK, lw=0.9))
        for i in range(rows):
            w = 1.0 / rows
            ax.add_patch(plt.Rectangle((i * w + 0.008, 0.03), w - 0.016, 0.94 * h,
                                       fc=col, ec="white", lw=0.6,
                                       hatch="////" if (title == "batched SPSA" and i % 2) else None))
        ax.set_xlim(-0.03, 1.03); ax.set_ylim(-0.05, 1.05); ax.axis("off")
        ax.set_title(f"{title}\n{sub} shots", fontsize=8, color=BLACK)
    fig.text(0.5, -0.04, "each box is one job; box area = 14 336 shots", ha="center",
             fontsize=8)
    fig.tight_layout(w_pad=1.2)
    mf.save(fig, "fig_concept")


# ------------------------------------------------------------------ batching vs stencil
def fig_sim_batching():
    d = load("sim_compare_n8_p3_J20_s1024.json")
    res = d["res"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.1, 3.3), gridspec_kw=dict(width_ratios=[1.25, 1]))
    J = 12
    x = np.arange(1, J + 1)
    order = ["CMA-ES", "FD-gradient Adam", "random batch", "serial PS", "COBYLA low-shot",
             "COBYLA", "batched SPSA", "JBPS"]
    for nm in order:
        col, ls, mk, lab = STYLE[nm]
        D = np.array([r[nm]["dev"] for r in res])
        if nm == "COBYLA low-shot":           # put on the metered-QPU axis of the 14-row jobs
            ts = T_SHOT(72)
            t_full = 3 + ts * d["job_shots"]; t_low = 3 + ts * d["sps"]
            xx = np.arange(1, D.shape[1] + 1) * t_low / t_full
            keep = xx <= J
            a1.plot(xx[keep], D.mean(0)[keep], ls=ls, color=col, lw=1.3, label=lab + " (equal metered time)")
            continue
        m = D[:, :J].mean(0)
        se = D[:, :J].std(0, ddof=1) / np.sqrt(len(D))
        lw = 2.0 if nm in ("JBPS", "batched SPSA", "COBYLA") else 1.2
        a1.plot(x, m, ls=ls, color=col, marker=mk, ms=3.5 if lw > 1.5 else 2.5, lw=lw, label=lab,
                mec=col, mew=0.8)
        if nm in ("JBPS", "batched SPSA", "COBYLA"):
            a1.fill_between(x, m - 2 * se, m + 2 * se, color=col, alpha=0.15, lw=0)
    a1.set_xlabel("jobs (low-shot arm: jobs of equal metered time)")
    a1.set_ylabel("expected device ratio $r$")
    a1.set_xticks([1, 2, 4, 6, 8, 10, 12]); a1.grid()
    a1.legend(frameon=False, fontsize=6.6, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.22))
    a1.set_title("(a) $n=8$, $p=3$, 200 starts, noise model of ibm_fez", fontsize=8, loc="left")

    # (b) gain over COBYLA after 3 jobs, every arm and size
    files = [("sim_compare_n6_p2_J8_s512.json", 6), ("sim_compare_n8_p3_J20_s1024.json", 8),
             ("sim_compare_n10_p4_J12_s2048.json", 10), ("sim_compare_n12_p5_J12_s2048.json", 12)]
    arms = ["JBPS", "batched SPSA", "CMA-ES", "FD-gradient Adam", "random batch",
            "JBPS no momentum", "JBPS tol 0", "JBPS tol 2", "serial PS", "COBYLA low-shot"]
    labels = ["JBPS", "batched SPSA", "CMA-ES", "FD grad. + Adam", "random batch",
              "JBPS, no momentum probe", "JBPS, tolerance factor 0", "JBPS, tolerance factor 2",
              "serial pattern search", "COBYLA, 1/14 shots"]
    markers = {6: "o", 8: "s", 10: "^", 12: "D"}
    for (f, n) in files:
        r = load(f)["res"]
        base = np.array([q["COBYLA"]["dev"][2] for q in r])
        for k, a in enumerate(arms):
            v = np.array([q[a]["dev"][2] for q in r]) - base
            col = BLUE if a.startswith("JBPS") else (GREEN if a == "batched SPSA" else
                  (RED if a.startswith("COBYLA") else (BLACK if a == "serial PS" else GREY)))
            a2.errorbar(v.mean(), k + (n - 9) * 0.07, xerr=2 * v.std(ddof=1) / np.sqrt(len(v)),
                        fmt=markers[n], color=col, ms=3.2, elinewidth=0.8, capsize=0)
    a2.axvline(0, color=BLACK, lw=0.8)
    a2.set_yticks(range(len(arms))); a2.set_yticklabels(labels, fontsize=7)
    a2.invert_yaxis(); a2.grid(axis="x")
    a2.set_xlabel("gain over COBYLA after 3 jobs")
    for n, mk in markers.items():
        a2.plot([], [], mk, color=GREY, ms=3.2, label=f"$n={n}$")
    a2.legend(frameon=False, fontsize=6.6, loc="upper center", ncol=4, bbox_to_anchor=(0.4, -0.22))
    a2.set_title("(b) every arm and size (mean ± 2 s.e.)", fontsize=8, loc="left")
    fig.tight_layout()
    mf.save(fig, "fig_sim_batching")


# ------------------------------------------------------------------ synthetic wall time
def fig_walltime():
    d = load("sim_walltime_n8_p3.json")
    res, sps, M = d["res"], d["sps"], d["M"]
    ts = T_SHOT(72)
    arms = ["JBPS", "batched SPSA", "COBYLA", "COBYLA low-shot"]

    def curve(nm, tjob, T):
        out = []
        for r in res:
            tt = np.cumsum([tjob + ts * s for s in r[nm]["shots"]])
            start = r["COBYLA"]["dev"][0] if False else None
            k = np.searchsorted(tt, T, side="right")
            out.append(np.where(k > 0, np.array(r[nm]["dev"])[np.maximum(k - 1, 0)], np.nan))
        return np.nanmean(np.array(out, float), 0)

    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.5))
    T = np.linspace(1, 300, 300)
    for ax, tjob, ttl in [(axes[0], 3.0, "(a) $t_{\\rm job}=3$ s (metered)"),
                          (axes[1], 15.0, "(b) $t_{\\rm job}=15$ s (measured)")]:
        for nm in arms:
            col, ls, mk, lab = STYLE[nm]
            ax.plot(T, curve(nm, tjob, T), color=col, ls=ls, lw=1.8 if ls == "-" else 1.4, label=lab)
        ax.set_xlabel("synthetic time $T$ / s"); ax.grid()
        ax.set_title(ttl, fontsize=8, loc="left"); ax.set_ylim(0.66, 0.81)
    axes[0].set_ylabel("expected device ratio $r$")
    axes[0].legend(frameon=False, fontsize=6.6, loc="lower right")
    # (c) speed-up in time-to-target against the per-job overhead
    target = 0.751
    def t_hit(nm, tjob):
        out = []
        for r in res:
            tt = np.cumsum([tjob + ts * s for s in r[nm]["shots"]])
            k = np.nonzero(np.array(r[nm]["dev"]) >= target)[0]
            out.append(tt[k[0]] if k.size else np.inf)
        return np.array(out)
    tj = np.linspace(0, 30, 61)
    for nm, col, ls in [("batched SPSA", GREEN, "-"), ("JBPS", BLUE, (0, (3, 2)))]:
        sp = []
        for t in tj:
            serial = np.minimum(t_hit("COBYLA", t), t_hit("COBYLA low-shot", t))
            sp.append(np.median(serial) / np.median(t_hit(nm, t)))
        axes[2].plot(tj, sp, color=col, lw=1.8, ls=ls, label=STYLE[nm][3] + (" (coincides)" if nm == "JBPS" else ""))
    axes[2].axhline(1, color=BLACK, lw=0.8)
    axes[2].set_xlabel("per-job overhead $t_{\\rm job}$ / s"); axes[2].grid()
    axes[2].set_ylabel("speed-up vs. better COBYLA arm")
    axes[2].legend(frameon=False, fontsize=6.6, loc="lower right")
    axes[2].set_title("(c) time to $r^\\star=0.751$ (median)", fontsize=8, loc="left")
    fig.tight_layout()
    mf.save(fig, "fig_walltime")


if __name__ == "__main__":
    fig_concept()
    fig_sim_batching()
    fig_walltime()
