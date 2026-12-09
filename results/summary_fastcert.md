# Fast existence certificate and timing (Kaggle `genco-fastcert`, one CPU machine, 989 N-1 scenarios, Texas 2,000-bus)

All numbers from `results/fastcert_all.json`.

**Verdict (certify.py, split):** 825 of 989 certified, 0 land on a solution different from the published ground truth;
164 rejected (prediction too far). Security flag: 216 of the certified break a limit; the flag matches the ground truth
on all 825. Reading limits straight off the raw predictions would flag 907 of 989, against 288 true violations.

**Cost per case (median, seconds):** flat-start Newton 0.073 (4.06 iterations on average), GENCO warm-started Newton
0.037 (2.24 iterations), certify.py's check 0.038, interval certificate 0.179 (2 factorizations). So the warm start
halves the cost of a flat solve, and the certify.py check costs the same as warm-started Newton.

**Interval existence certificate (Krawczyk, mean-value form):** with one Newton step from the prediction, 0 of 989
certified at every setting. With two Newton steps and a box of radius kappa x |step| + 1e-8, it proves that a unique true
power-flow solution exists in the box for 411 (kappa 2), 419 (4), 433 (8) and 452 (16) of 989 predictions, with **0 false
certificates** (every certified box audited against the stored solution). Larger floors (1e-6, 1e-4) certify nothing.
The certificate is about 5x the cost of warm-started Newton: it is a rigorous proof, not a speedup.
