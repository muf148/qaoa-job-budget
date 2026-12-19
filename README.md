# Batched optimizers for QAOA on remote quantum computers

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25403849.svg)](https://doi.org/10.5281/zenodo.25403849)

Data, notebooks and analysis for *"Batched optimizers for QAOA on remote quantum computers"*
(M. Faryad, arXiv:2609.13669). The first arXiv version of the paper carried the title "Batched
pattern search for QAOA parameter optimization on cloud-accessed quantum hardware".

Everything here reproduces the paper: run the notebooks to regenerate the data, or run the
analysis scripts on the released data to regenerate the figures and numbers.

---

## What the study does

Cardinality-constrained portfolio problems (choose $n/2$ of $n$ assets, $n = 6, 8, 10, 12$)
are solved with QAOA on IBM's 156-qubit Heron r2 processor `ibm_fez`, with the **submitted
job** as the unit of cost. A job pays a queueing and turnaround overhead that does not depend
on how many circuits it carries, so an optimizer that can name a whole batch of trial points in
advance can evaluate them in one job. Every instance is small enough to enumerate, so the exact
optimum and the exact ranking of every feasible portfolio are known.

The study has two stages on the same device, instances and circuits.

**Stage 1, matched-budget runs (20 and 21 August 2026).** A job-batched pattern search (JBPS)
against COBYLA, one run per size under the same budget of jobs *and* shots, a repeat from
three further starts at $n = 8$, and a depth scan at classically optimal parameters.

| arm | what one job buys |
|---|---|
| batched pattern search | $4p+2$ parameter vectors, $S_{\rm job}/(4p+2)$ shots each |
| COBYLA (serial) | 1 parameter vector, all $S_{\rm job}$ shots |

**Stage 2, checkpoint campaign and depth test (18 December 2026).** Four arms at $n = 8$ from
six interleaved starts (JBPS, a batched SPSA, COBYLA, and COBYLA with 1/14 of the shots per
evaluation), with the point each arm would return re-measured in separate read-out jobs at
fixed checkpoints; and JBPS run on the device at $n = 12$ for $p = 2, 3, 5$. The design, the
target and the analysis were fixed in `campaign/PROTOCOL.md` before the first job of this
stage; the target is computed from the depth scan of stage 1. A simulation study separates
batching from the search rule.

Results in brief:

* After one job JBPS holds parameters whose noiseless quality COBYLA needs 3, 4, 5 and 12 jobs
  to match at $n = 6, 8, 10, 12$.
* In independent read-outs the batched optimizers are ahead of COBYLA by 0.06 to 0.09 in
  approximation ratio after each of the first three jobs. The gain is large for poor starts
  and absent for starts that are already good.
* The gain comes from batching, not from pattern search: five different batched rules agree
  to within about 0.02 in simulation, and batched SPSA is slightly ahead of JBPS on the device.
* Two or three QAOA layers give a better read-out than five at $n = 12$, also after
  optimization on the device.

---

## Layout

```
notebooks/    stage 1: one self-contained notebook per instance size, replicates, depth scan
data/         stage 1: the JSON each notebook wrote, including every IBM job id
campaign/     stage 2: protocol, notebooks, job data, analysis and the simulation study
analysis/     scripts that redraw the figures of stage 1 and of the simulation study
```

### `notebooks/`

| file | what it runs | metered QPU |
|---|---|---|
| `NB16a_qaoa_jobs_6_assets.ipynb` | 6 assets, budget 3 | ~100 s |
| `NB16b_qaoa_jobs_8_assets.ipynb` | 8 assets, budget 4 | ~193 s |
| `NB16c_qaoa_jobs_10_assets.ipynb` | 10 assets, budget 5 | ~448 s |
| `NB16d_qaoa_jobs_12_assets.ipynb` | 12 assets, budget 6 | ~587 s |
| `NB17_replicates_8_assets.ipynb` | three further initialisations at 8 assets | 536 s |
| `NB18_depth_scan.ipynb` | depth $p = 1\ldots5$ at classically optimal parameters | 152 s |

All six were executed on `ibm_fez`; the notebooks in this repository carry their output. Total
for stage 1: 193 jobs, 1,617 s of metered QPU time.

Each notebook is standalone — no imports from this repository — and each has a `DRY_RUN`
switch that runs the whole experiment against a calibrated noise surrogate in about a minute
at zero cost. **Start there.** Set `DRY_RUN = False`, check `ACCOUNT_NAME` and
`BACKEND_NAME`, and run top to bottom.

A ledger enforces the QPU budget at run time: before every submission it predicts the metered
cost, switches to the device's own reported usage after two jobs, and refuses to submit a job
that would exceed the cap.

### `data/`

`qaoa_jobs_<n>assets_ibm_fez.json` — one file per run, containing

* `provenance` — every hyperparameter, the backend, the date
* `circuit` — gate counts, two-qubit depth, the physical chain, the calibration CZ error
* `problem` — returns, covariance, exact optimum, exact baselines
* `ledger` — per job: IBM job id, rows, shots, predicted and measured QPU seconds, wall
  clock, **and the raw integer counts of every parameter row**
* `bps` / `serial` — full optimisation traces, including the exact noiseless quality of the
  incumbent after every job
* `readouts` — the deep read-out distributions and the $\gamma = 0$ control
* `drift` — the repeat of the first job, submitted last
* `final` — the metrics table

`qaoa_jobs_depth_scan_ibm_fez.json` and `qaoa_jobs_replicates_8assets_ibm_fez.json` hold the
replicates and the depth scan, in the same format.

Because the raw counts are included, every quantity in the paper can be recomputed from these
files alone — including ones we did not report, such as CVaR at a different $\alpha$.

### `campaign/`

The second stage of the study. Its design was fixed in `campaign/PROTOCOL.md` before any of
its hardware jobs ran.

* **Checkpoint campaign** (`NB19`): four arms at $n = 8$, $p = 3$ — the batched pattern
  search, a batched SPSA, COBYLA, and COBYLA with 1/14 of the shots per evaluation — from six
  interleaved starts, with the point each arm would return re-measured at fixed checkpoints
  in a separate read-out job. 330 jobs, 1800 s of metered QPU time.
* **Depth test** (`NB20`): the batched search run on the device at $n = 12$ for
  $p = 2, 3, 5$, with the classically optimal parameters re-measured in the same read-out
  job. 13 jobs, 387 s.
* **Simulation study**: other batched rules (CMA-ES, finite-difference gradient, random
  directions), serial pattern search, ablations of the search's features, and quality
  against synthetic wall time.

See `campaign/README.md` for the files and the results in brief.

### `analysis/`

`make_figures.py` redraws the figures of stage 1 from `data/`, and
`make_simulation_figures.py` those of the simulation study from `campaign/sim_results/`.
The figure of stage 2 is drawn by `campaign/make_campaign_figure.py`.

---

## Reproducing

```bash
pip install -r requirements.txt
cd analysis
python make_figures.py
python make_simulation_figures.py
cd ../campaign
python analyze_campaign.py qaoa_jobs_checkpoint_campaign_8assets_ibm_fez.json
python analyze_metered_time.py qaoa_jobs_checkpoint_campaign_8assets_ibm_fez.json
python make_campaign_figure.py
```

To reproduce the data, run the notebooks. Each has a `DRY_RUN` switch; start there. You will
need an IBM Quantum account with access to a Heron device. The free Open Plan is sufficient
for the $n = 6$ and $n = 8$ runs of stage 1.

---

## Licence

Code (notebooks and scripts): MIT.
Data (`data/`) and figures: CC-BY-4.0.

## Citation

```bibtex
@misc{faryad2026jobs,
  author = {Faryad, Muhammad},
  title  = {Batched optimizers for QAOA on remote quantum computers},
  year   = {2026},
  eprint = {2609.13669},
  archivePrefix = {arXiv}
}
```



## Acknowledgements

Stage 1 used the IBM Quantum Open Plan, including its promotional allocation of March 2026.
Stage 2 used the Flex Plan. We acknowledge the use of IBM Quantum Credits for this work. The
views expressed are those of the author, and do not reflect the official policy or position of
IBM or the IBM Quantum team.
