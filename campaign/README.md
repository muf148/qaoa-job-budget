# Stage 2: checkpoint campaign, depth test and simulation study

| file | what it is |
|---|---|
| `PROTOCOL.md` | prespecified protocol, fixed before any hardware job; deviations in its Section 8 |
| `jbps_core.py` | instances, exact simulator, device surrogate, every optimizer in ask/tell form |
| `hw_core.py` | swap-network circuit, chain selection, job ledger (reads `job.usage()`, flags missing usage) |
| `NB19_checkpoint_campaign.ipynb` | 4 arms x 6 interleaved starts at n = 8 with checkpoint read-outs (~37 min QPU) |
| `NB20_depth_after_optimization.ipynb` | JBPS on hardware at n = 12, p = 2, 3, 5 (~8 min QPU) |
| `analyze_campaign.py` | the prespecified analysis of NB19 |
| `analyze_metered_time.py` | jobs, wall time and metered QPU to the target, with the QPU charge read from the stored metrics |
| `make_campaign_figure.py` | figure of the hardware results (`fig_campaign.pdf`) and the numbers quoted with it |
| `qaoa_jobs_checkpoint_campaign_8assets_ibm_fez.json` | NB19: raw counts and metrics of all 330 jobs (18 Dec 2026) |
| `qaoa_jobs_depth_hwopt_12assets_ibm_fez.json` | NB20: raw counts and metrics of all 13 jobs (18 Dec 2026) |
| `sim_compare.py`, `sim_walltime.py` | simulation study: competitors, ablations, synthetic wall time |

Run order: each notebook with `DRY_RUN = True` first (a few seconds, no cost), then with
`DRY_RUN = False`. Then `python analyze_campaign.py qaoa_jobs_checkpoint_campaign_8assets_ibm_fez.json`.
The simulations additionally need `cma` (`pip install cma`).

## Results in brief

NB19 (n = 8, p = 3, six interleaved starts, 330 jobs, 1800 s metered QPU). Read-out ratio after
1, 3 and 10 jobs: JBPS 0.721, 0.756, 0.771; batched SPSA 0.730, 0.771, 0.784; COBYLA 0.665,
0.692, 0.754; COBYLA low-shot (at equal metered time) 0.671, 0.726, 0.765. Median jobs to the
target r* = 0.751: JBPS 2, batched SPSA 1, COBYLA 7.5 (reached from 4 of 6 starts), COBYLA
low-shot 6.

NB20 (n = 12, 13 jobs, 387 s metered QPU). Read-out after JBPS on the device: 0.722 (p = 2),
0.709 (p = 3), 0.644 (p = 5). At the classically optimal parameters in the same job: 0.723,
0.721, 0.656.
