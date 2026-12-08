# Verdict and security flag, separated (Dec 8)

Following Alban's point that limits are not part of whether a power-flow prediction is correct, `certify()` now
returns two things (`Settings.limits_in_verdict=False`, the new default):

- **verdict**: CERTIFIED if Newton, warm-started from GENCO's prediction, converges to a solution within 0.01 pu and
  1 degree of the prediction; REJECTED otherwise. No ground truth is used.
- **security** (optional): SECURE or INSECURE, the voltage, thermal and generator reactive limits checked at that
  certified solution.

Recomputed from the saved per-scenario results (`results/per_scenario_test_1_part*.csv`, 989 N-1 scenarios, Texas
2,000-bus, partitions 0 to 4), no new runs:

| | count |
|---|---|
| scenarios | 989 |
| verdict CERTIFIED (prediction sits next to a true solution) | 825 |
| of those, solution different from the published ground truth | 0 |
| security flag INSECURE among certified | 216 |
| security flag agrees with the ground truth's limits | 825 of 825 |
| verdict REJECTED (prediction too far from the solution) | 164 |

The old combined rule (`limits_in_verdict=True`) gives the earlier 609 certified, 216 rejected for limits, 164 far.
Reading limits straight off the predictions would flag 907 of 989 as violating, against 288 true violations, which is
why the flag is computed at the certified solution rather than on the prediction.
