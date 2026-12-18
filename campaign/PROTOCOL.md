# Prespecified protocol: checkpoint campaign and depth test

*Written and fixed on 17 December 2026, before any hardware job of this protocol was
submitted (first job: 18 December 2026). Deviations are listed in Section 8, with their reason.*

Author: M. Faryad (LUMS). Device: IBM `ibm_fez` (Heron r2), Open Plan, job mode, no
Session and no Batch. Code: `jbps_core.py`, `hw_core.py`, `NB19_checkpoint_campaign.ipynb`,
`NB20_depth_after_optimization.ipynb`, `analyze_campaign.py` (all in this folder).

## 1. Questions

* **Q1.** Do batched optimizers give better parameters than serial
  COBYLA after the first few jobs, measured by *independent* read-outs on the device and not
  by a noiseless oracle?
* **Q2.** Is the early gain due to batching or to pattern search? We
  test this on hardware with a competitive batchable optimizer (batched SPSA). We test it in
  simulation with ablations (Section 7).
* **Q3.** Does giving COBYLA fewer shots per evaluation, and so more jobs for the
  same metered QPU time, remove the gap?
* **Q4.** After optimization *on the device*, is the best depth at
  n = 12 still p = 2 or 3?

## 2. Instance and circuit

These are unchanged from the earlier runs (NB16b, NB16d). NB19 uses the 8-asset instance (B = 4,
λ = 1.653, μ = 9) at p = 3. NB20 uses the 12-asset instance (B = 6, λ = 1.360, μ = 13) at
p = 2, 3 and 5. The circuits are the swap-network synthesis on the lowest-error chain of the
day, with dynamical decoupling and gate and measurement twirling. The objective is
CVaR with α = 0.5.

## 3. NB19: four arms, six starts, interleaved

| arm | rows per job | shots per row | jobs | metered QPU per arm (Eq. 7) |
|---|---|---|---|---|
| JBPS (Algorithm 1, ρ0 = 0.25, tolerance ½σ/√S) | 14 | 1024 | 10 | 83 s |
| batched SPSA (7 perturbation pairs; c = 0.1; first step 0.25, self-calibrated from job 1; Spall gains 0.602/0.101, A = 1) | 14 | 1024 | 10 | 83 s |
| COBYLA (ρbeg = 0.25) | 1 | 14 336 | 10 | 83 s |
| COBYLA low-shot (ρbeg = 0.25) | 1 | 1024 | 24 | 81 s |

* **Starts.** We use six linear ramps with Δt ∈ {0.30, 0.42, 0.54, 0.66, 0.78, 0.90}. Within
  a start, every arm begins at the same point.
* **Interleaving.** Each round sends one job of each 10-job arm, plus 2 or 3 low-shot jobs.
  Over 10 rounds that gives 24 low-shot jobs. The order inside each round is a random
  permutation with seed 20261217 + start.
* **The returned point** of each arm after job *k* is defined as follows. JBPS: the incumbent.
  SPSA: the current iterate. COBYLA (both arms): the point with the best measured CVaR so far.
* **Checkpoint read-out.** After the last job of a start, ONE further job re-measures the
  returned point of every arm at checkpoints 1, 2, 3, 5 and 10. For the low-shot arm the
  checkpoints are 2, 5, 7, 12 and 24, which match the metered QPU time. The job also
  measures the start point and a γ = 0 control. That is 22 rows at 4096 shots each. These
  read-outs are not used by any optimizer.
* **Budget.** Predicted QPU is 368 s per start, 36.8 min in total, with a hard cap of 45 min.
  If the QPU allocation runs out, the starts are completed in the order listed. Only
  complete starts are analysed.

## 4. Hardware-quality target (fixed now, from already published data)

The target is r* = r_unif + 0.9 (r_ref − r_unif) = **0.751**. Here r_unif = 0.456 is the
uniform-feasible baseline at n = 8, and r_ref = 0.784 is the measured read-out ratio at the
classically optimal p = 3 parameters in the earlier depth scan (NB18). In words, the
target is 90 % of the improvement over uniform that the device delivered at the best
parameters known.

## 5. Endpoints and analysis (analyze_campaign.py)

The unit of replication is the start (n = 6). The metric is the approximation ratio
conditioned on feasibility, from the checkpoint read-outs.

* **H1 (primary, one-sided).** At checkpoints 1, 2 and 3, read-out(JBPS) > read-out(COBYLA)
  and read-out(SPSA) > read-out(COBYLA). We report the paired mean difference, a 95 %
  bootstrap CI over starts (10 000 resamples), and the exact sign-flip permutation p-value.
  With six starts the smallest attainable p-value is 1/64.
* **H2 (primary).** Jobs to reach r*: the first checkpoint whose read-out is ≥ r*, censored
  if r* is never reached. With it we report the measured submission-to-result wall time and
  the metered QPU time spent by that arm up to that checkpoint, as the median and the
  per-start values.
* **H3 (secondary, two-sided, no directional prediction).** JBPS − SPSA at each checkpoint.
  Simulation predicts SPSA slightly ahead (≈ 0.01).
* **H4 (secondary, two-sided).** JBPS − COBYLA low-shot at matched metered QPU, and
  separately against measured wall time.
* The γ = 0 control must stay within 0.02 of r_unif. If it does not, that start is reported
  but flagged.
* No data are excluded except under the budget rule of Section 3 or a job that fails on the
  device. A failed job is resubmitted once with identical rows.

## 6. NB20: depth after hardware optimization

JBPS runs at p = 2, 3 and 5 on the 12-asset instance. It takes 12 jobs from the Δt = 0.5
ramp with 2048 shots per row. Each job carries three PUBs, one iteration of each depth, so the
three depths share every calibration. A final read-out job, at 8192 shots, measures for each
depth the JBPS-returned point and the noiseless-optimal point of the earlier scan (NB18).
Predicted QPU is 8.3 min.

* **H5.** The read-out after hardware optimization is higher at p = 2 or 3 than at p = 5.
  If H5 fails, the depth claim of the paper is withdrawn and replaced by what is measured.

Device fallback: if `ibm_fez` is retired or unavailable for more than 7 days, the same
protocol runs on another Heron r2 device of the Open Plan. The device is named in the paper.

## 7. Simulation study (no QPU), already run, reported as supplementary

The surrogate is P_dev = R[(1 − η)P + ηU], with η from the fitted noise law of the earlier runs,
readout flips of 1.5 % and 3 % per-job drift of η. Each comparison is made at matched jobs
and shots, with 100 random starts at n = 8 (p = 3) and 40 to 100 at n = 6, 10 and 12. The
arms are JBPS, COBYLA, COBYLA low-shot, batched SPSA, CMA-ES (population 14), and
finite-difference gradient + Adam. The ablations are serial pattern search (same stencil,
one point per job), JBPS without the momentum probe, the tolerance factor at 0, ½, 1 and 2,
and a random-direction stencil. The wall-time study sweeps the per-job overhead
t_job ∈ {0, 0.3, 1, 3, 10, 20} s.

## 8. Deviations (added after the runs)

There were two.

1. The header and Section 6 name the Open Plan. NB19 and NB20 ran on the Flex Plan, with QPU
   time awarded by the IBM Quantum research credits program. The device, the job mode and all
   settings were as specified.

2. Section 5 takes the metered QPU time of a job from `job.usage()`, called when
the job finishes. For 106 of the 330 jobs of NB19 that call returned zero, because it was
made before the runtime had posted the charge. The ledger flags these jobs (`usage_ok =
false`) and stores the model prediction for them. The charge itself is present for every job
in the stored metrics (`metrics.usage.qpu_charge_time_seconds`), and
`analyze_metered_time.py` recomputes the metered times of H2 from it. The total, 1800 s,
equals the usage shown by the IBM account. No read-out is affected. NB20 has no flagged job.
