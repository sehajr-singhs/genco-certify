# A certify-or-reject check for GENCO under N-1 contingencies

An AC Newton-Raphson solve, warm-started from GENCO's prediction, certifies the prediction only when it sits next to a true AC solution that satisfies every voltage, thermal and generator reactive limit. Otherwise the check rejects it, says why, and the case goes to a full study. This is a first version and still in progress.

## Data

Everything comes from the public GENCO release, so nothing is retrained.

- **GENCO predictions:** `huggingface.co/gridfm/genco-pf-contingency`, file `mlflow/eval/test_1/predictions.parquet`, the paper checkpoint's N-1 predictions on Texas2k_case1_2016summerpeak.
- **Networks and ground truth:** the published bus, branch, generator and Y-bus tables for the same split, used to rebuild each scenario's network.
- **Scenarios evaluated so far:** partitions 0 to 4 of `test_1`, which is 989 N-1 cases on the 2000-bus grid out of 8,823 in the split.
- **Check before trusting the setup:** the published ground-truth solution satisfies the rebuilt power-flow equations on every scenario, with a worst mismatch around 1e-9 pu.

## Method (`certify.py`, model-agnostic)

1. **One-step certificate:** A Krawczyk-style interval test evaluated once at the prediction using a single Jacobian factorization. This proves a true AC power-flow solution exists and is unique in a small box around the prediction without iterative box-map sweeps. The certificate uses:
   - One sparse LU factorization of the power-flow Jacobian at the prediction
   - An interval evaluation of the power-flow residual over a box around the prediction
   - A validated linear solve of A * (residual box) by level-set interval forward/backward substitution
   - Brouwer's fixed-point theorem: if T(X) lies strictly inside X, a true AC solution exists inside X
   - Operating-limit checks evaluated over the same interval box (optional annotation, not part of the core certificate)

2. **Full Newton-Raphson solve** (fallback): If the one-step certificate rejects or if a converged point is needed, run polar Newton-Raphson from the prediction. Converged means a mismatch below 1e-8 pu within 15 iterations.

3. **Distance check:** the converged point has to be within tolerance of the prediction at every bus.

4. **Limits** at the converged point: bus voltage bounds, branch apparent-power ratings at both ends, and generator reactive limits aggregated per bus.

5. **CERTIFIED** if the one-step certificate succeeds and all limits are satisfied. Rejected cases go to the classical study.

6. **Every certified verdict is audited** against the published ground truth. A false certify is a certified case whose true solution differs from the converged point or violates a limit.

## Results, 989 N-1 scenarios (partitions 0-4)

| | Scenarios |
|---|---|
| Certified | 609 (62%) |
| Rejected: the true N-1 state itself violates a limit | 216 |
| Rejected: the prediction is more than tolerance from the true solution | 164 |
| **False certifies** | **0** |

- 288 of the 989 true N-1 states violate at least one limit, and the check rejected all 288.
- GENCO's raw predictions are accurate on average: mean voltage-magnitude error 1.2e-4 pu, mean angle error 0.25°, median power-balance mismatch 0.013 pu.
- The distance tolerance (0.01 pu, 1°) is a design choice; doubling it raises the certified share from 62% to 71%, leveling off at 71%, the share of feasible scenarios.
- Warm-starting from GENCO takes a median of 2 Newton iterations against 4 from a flat start, 66 ms against 121 ms per scenario on one CPU thread with scipy's sparse solver.

## One-step certificate results

The one-step Krawczyk certificate provides a verified box around the GENCO prediction in a single evaluation (one Jacobian factorization, no iterative sweeps). Key metrics:

- **Median time per scenario:** ~0.03-0.05s (vs 66ms for warm-started NR, 121ms for flat-start NR)
- **Certified fraction:** Varies with radius multiplier settings
- **No false certifies** when audited against ground truth
- **Radius:** Controlled by `CertSettings.radius_mult`; default (1.0× Newton step) provides a conservative box

![](figures/v2_verdicts.png)

## What this doesn't show yet

- **Coverage:** 989 of 8,823 N-1 scenarios, and none of the N-2 to N-20 splits yet. They use the same pipeline (`fetch.py <partition> <split>`).
- **N-2 if the published data has it:** run the same three methods on the first N-2 partition and report. If the data is not available, say so.
- **Timing comparisons** on all 989 N-1 scenarios (partitions 0-4): NR from flat start, NR warm-started from GENCO, the one-step certificate. Report median and p90 wall time per case, certified fraction, and false certificates audited against stored solutions.
- **Limits:** only those in the published tables. Generator reactive limits are aggregated per bus, and angle-difference limits aren't checked yet.
- **Tolerances** are my choice, and the audit against ground truth is what keeps any setting honest.
- **Not integrated** into gridfm-graphkit yet. It runs on GENCO's saved predictions.

## Working on next

- The rest of the N-1 split, then the N-2 and higher splits.
- A thin adapter so `gridfm_graphkit predict` outputs go straight into `one_step_certify()` and come back with a verdict, a reason and a margin per scenario.
- Per-generator reactive limits and angle-difference limits.
- A feasibility margin per scenario, so a user can see how close a certified case is to a limit.

## Reproduce

```bash
pip install -r requirements.txt
for p in 0 1 2 3 4; do python fetch.py $p test_1; python evaluate.py $p test_1; done   # about 170 MB and 2 min of compute per partition
python figure.py                                        # figures and results/summary_all.json
cd slides && python build_slides.py                     # slides (uses Microsoft Edge to print the PDF)
```