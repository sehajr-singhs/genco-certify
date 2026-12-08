"""Run the cheap existence certificate and the timing comparison on the published GENCO test sets.

For every scenario of a partition:

  d. the new certificate: newton_steps Newton steps from the prediction, one Jacobian
     factorization at the center, s1 = -J(center)^-1 F(center), and one Krawczyk interval test on
     a box of radius kappa*|s1| + floor, swept over kappa in {2, 4, 8, 16} and floor in
     {1e-8, 1e-6, 1e-4};
  a. flat-start Newton-Raphson;
  b. Newton-Raphson warm-started from GENCO's prediction;
  c. certify.py's check (warm Newton, distance test, limit flag);

and audits every CERTIFIED box against the stored true solution with box_contains.

The setting sweep shares one setup per (steps, form), because the factorizations do not depend on
the radius. The cost of the certificate itself (method d) is measured as a separate single call at
the default setting, kappa = 4, floor = 1e-6, which is what a user would pay.

Usage:
  python evaluate_fastcert.py [--split test_1] [--parts 0,1,2,3,4] [--max N]
                              [--out results/fastcert_all.json] [--two-step-if-low]
                              [--natural-diagnostic] [--natural-max 50]
Writes one JSON file with per-case rows and per-setting summaries.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np

from certificate import box_contains, newton_krawczyk_certify, newton_krawczyk_certify_grid
from certify import Settings, certify, limits, newton
from pfdata import Partition

KAPPAS = (2.0, 4.0, 8.0, 16.0)
FLOORS = (1e-8, 1e-6, 1e-4)
DEFAULT = (4.0, 1e-6)


def setting_key(kappa, floor, steps, form="mean_value"):
    prefix = "" if steps == 1 else f"steps{steps}_"
    if form != "mean_value":
        prefix = f"{form}_" + prefix
    return f"{prefix}k{kappa:g}_f{floor:g}"


def run_case(net, b, p, st, plans, baselines=True, defaults=True):
    """One scenario. Returns (record, per-setting outcomes keyed by setting_key).

    plans is a list of (newton_steps, form) tuples; every (kappa, floor) pair is run for each.
    """
    Vm_t = b.Vm.values
    Va_t = np.radians(b.Va.values)
    Vm_p = p.vm_pu.values
    Va_p = p.va.values  # GENCO stores angles in radians

    Vt = Vm_t * np.exp(1j * Va_t)
    St = Vt * np.conj(net.Y @ Vt)
    gt_mis = max(np.max(np.abs((St.real - net.P_spec)[net.pv | net.pq])),
                 np.max(np.abs((St.imag - net.Q_spec)[net.pq])))
    gt_lim = limits(net, Vm_t, Va_t, St, st)
    Vp = Vm_p * np.exp(1j * Va_p)
    Sp = Vp * np.conj(net.Y @ Vp)
    raw_lim = limits(net, Vm_p, Va_p, Sp, st)

    outcomes = {}
    grid_seconds = {}
    for steps, form in plans:
        t0 = time.perf_counter()
        grid = newton_krawczyk_certify_grid(net, Vm_p, Va_p, KAPPAS, FLOORS, newton_steps=steps,
                                            form=form, st=st)
        grid_seconds[f"{form}_steps{steps}"] = time.perf_counter() - t0
        for (kappa, floor), (out, box) in grid.items():
            aud = None
            if out["verdict"] == "CERTIFIED" and box is not None:
                contained, dist = box_contains(box, Vm_t, Va_t)
                aud = {"contains": bool(contained), "excess": float(dist)}
                box = None  # drop the per-bus arrays, keep the JSON small
            outcomes[setting_key(kappa, floor, steps, form)] = {
                "verdict": out["verdict"], "reason": out.get("reason", ""),
                "rho": out.get("rho"), "audit": aud,
                "radius_vm": out.get("radius_vm"), "radius_va_deg": out.get("radius_va_deg"),
                "step_vm": out.get("step_vm"), "step_va_deg": out.get("step_va_deg"),
                "max_dist_from_pred_vm": out.get("max_dist_from_pred_vm"),
                "max_dist_from_pred_va_deg": out.get("max_dist_from_pred_va_deg"),
                "inclusion_margin": out.get("inclusion_margin"),
                "security_proven_on_box": out.get("security_proven_on_box"),
                "factorizations": out.get("factorizations"),
            }

    rec0 = {"scenario": int(p.scenario.iloc[0]), "gt_mismatch_pu": float(gt_mis),
            "gt_limits_ok": bool(gt_lim["ok"]), "raw_limits_ok": bool(raw_lim["ok"]),
            "raw_mae_vm": float(np.mean(np.abs(Vm_p - Vm_t))),
            "raw_mae_va_deg": float(np.degrees(np.mean(np.abs(np.angle(np.exp(1j * (Va_p - Va_t)))))))}
    if defaults:
        t0 = time.perf_counter()
        out, _ = newton_krawczyk_certify(net, Vm_p, Va_p, DEFAULT[0], DEFAULT[1], st=st)
        rec0["t_fastcert_s"] = time.perf_counter() - t0
        rec0["fastcert_factorizations"] = out.get("factorizations")
    rec0["grid_seconds"] = grid_seconds
    if not baselines:
        return rec0, outcomes

    # a. flat start
    t0 = time.perf_counter()
    conv_f, it_f, Vm_f, Va_f, S_f, _ = newton(net, np.ones_like(Vm_t),
                                              np.full_like(Va_t, net.Va_ref), st)
    t_flat = time.perf_counter() - t0

    # b. warm start from GENCO
    t0 = time.perf_counter()
    conv_w, it_w, Vm_w, Va_w, S_w, mis_w = newton(net, Vm_p, Va_p, st)
    t_warm = time.perf_counter() - t0

    # c. certify.py's check
    t0 = time.perf_counter()
    res, sol = certify(net, Vm_p, Va_p, st)
    t_cert = time.perf_counter() - t0
    sol_vs_gt = float(np.max(np.abs(sol[0] - Vm_t))) if sol is not None else None

    rec = dict(rec0, **{
        "t_flat_s": t_flat, "t_warm_s": t_warm, "t_certify_s": t_cert,
        "nr_iter_flat": int(it_f), "nr_iter_warm": int(it_w),
        "flat_converged": bool(conv_f), "warm_converged": bool(conv_w),
        "warm_final_mismatch": float(mis_w),
        "verdict": res["verdict"], "reason": res["reason"],
        "security": res.get("security"),
        "security_ok": bool(res["limits"]["ok"]) if "limits" in res else None,
        "solution_vs_gt_vm": sol_vs_gt,
    })
    return rec, outcomes


def summarize_setting(rows, key):
    vals = [r[1][key] for r in rows if key in r[1]]
    cert = [v for v in vals if v["verdict"] == "CERTIFIED"]
    audited = [v["audit"] for v in cert if v["audit"] is not None]
    false = sum(1 for a in audited if not a["contains"])
    reasons = {}
    for v in vals:
        if v["verdict"] != "CERTIFIED":
            reasons[v["reason"]] = reasons.get(v["reason"], 0) + 1
    rho = [v["rho"] for v in cert if v["rho"] is not None]
    return {
        "scenarios": len(vals),
        "certified": len(cert),
        "certified_share_pct": round(100.0 * len(cert) / max(len(vals), 1), 1),
        "boxes_audited": len(audited),
        "false_certificates": int(false),
        "reject_reasons": reasons,
        "median_rho": float(np.median(rho)) if rho else None,
        "median_max_dist_from_pred_vm": (float(np.median([v["max_dist_from_pred_vm"] for v in cert]))
                                         if cert else None),
        "median_max_dist_from_pred_va_deg": (float(np.median([v["max_dist_from_pred_va_deg"] for v in cert]))
                                             if cert else None),
        "median_inclusion_margin": (float(np.median([v["inclusion_margin"] for v in vals
                                                     if v["inclusion_margin"] is not None]))
                                    if any(v["inclusion_margin"] is not None for v in vals) else None),
        "factorizations": vals[0]["factorizations"] if vals else None,
        "security_proven_on_box": sum(1 for v in cert if v["security_proven_on_box"]),
    }


def _count(it):
    d = {}
    for x in it:
        d[x] = d.get(x, 0) + 1
    return d


def summarize_split(rows, split, parts, plan_list, default_key):
    n = len(rows)
    cert = [r for r in rows if r[0]["verdict"] == "CERTIFIED"]
    false = [r for r in cert if (r[0]["solution_vs_gt_vm"] is not None
                                 and r[0]["solution_vs_gt_vm"] > 1e-4)]
    sec_match = sum(1 for r in cert if bool(r[0]["security_ok"]) == bool(r[0]["gt_limits_ok"]))
    t = lambda k: np.array([r[0][k] for r in rows], dtype=float)
    settings = {}
    for steps, form in plan_list:
        for kappa in KAPPAS:
            for floor in FLOORS:
                key = setting_key(kappa, floor, steps, form)
                if key in rows[0][1]:
                    settings[key] = summarize_setting(rows, key)
    grid = {}
    for r in rows:
        for k, v in r[0].get("grid_seconds", {}).items():
            grid.setdefault(k, []).append(v)
    return {
        "split": split,
        "partitions": list(parts),
        "n_scenarios": n,
        "n_ground_truth_consistent": sum(1 for r in rows if r[0]["gt_mismatch_pu"] < 1e-4),
        "verdict": {
            "certified": len(cert),
            "rejected": n - len(cert),
            "reject_reasons": _count(r[0]["reason"] for r in rows if r[0]["verdict"] != "CERTIFIED"),
            "solution_differs_from_ground_truth": len(false),
            "security_insecure_among_certified": sum(1 for r in cert if not r[0]["security_ok"]),
            "security_flag_matches_ground_truth": sec_match,
            "ground_truth_limit_violating": sum(1 for r in rows if not r[0]["gt_limits_ok"]),
            "raw_prediction_limit_failing": sum(1 for r in rows if not r[0]["raw_limits_ok"]),
        },
        "timing_s": {
            "n": n,
            "d_fastcert_median": float(np.median(t("t_fastcert_s"))),
            "d_fastcert_p90": float(np.percentile(t("t_fastcert_s"), 90)),
            "a_flat_median": float(np.median(t("t_flat_s"))),
            "a_flat_p90": float(np.percentile(t("t_flat_s"), 90)),
            "b_warm_median": float(np.median(t("t_warm_s"))),
            "b_warm_p90": float(np.percentile(t("t_warm_s"), 90)),
            "c_certify_median": float(np.median(t("t_certify_s"))),
            "c_certify_p90": float(np.percentile(t("t_certify_s"), 90)),
            "fastcert_median_factorizations": rows[0][0].get("fastcert_factorizations"),
            "grid_median_seconds": {k: float(np.median(v)) for k, v in grid.items()},
        },
        "newton_iterations": {
            "flat_mean": float(np.mean([r[0]["nr_iter_flat"] for r in rows])),
            "warm_mean": float(np.mean([r[0]["nr_iter_warm"] for r in rows])),
            "flat_converged": sum(1 for r in rows if r[0]["flat_converged"]),
            "warm_converged": sum(1 for r in rows if r[0]["warm_converged"]),
        },
        "settings": settings,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test_1")
    ap.add_argument("--parts", default=None,
                    help="comma separated partitions; default: 0-4 for test_1, otherwise 0")
    ap.add_argument("--max", type=int, default=10 ** 9, help="max scenarios per partition")
    ap.add_argument("--out", default=os.path.join("results", "fastcert_all.json"))
    ap.add_argument("--two-step-if-low", action="store_true",
                    help="if the best one-step setting certifies under half of partition 0, also sweep two Newton steps")
    ap.add_argument("--natural-diagnostic", action="store_true",
                    help="also run the natural (non mean value) Krawczyk form, first scenarios only")
    ap.add_argument("--natural-max", type=int, default=50,
                    help="scenarios used for the natural-form diagnostic")
    args = ap.parse_args(argv)

    parts = ([int(x) for x in args.parts.split(",")] if args.parts
             else ([0, 1, 2, 3, 4] if args.split == "test_1" else [0]))
    st = Settings()
    out = {
        "created_by": "evaluate_fastcert.py",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "machine": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "kaggle_kernel": os.environ.get("KAGGLE_KERNEL_RUN_TYPE", "no"),
            "cpus": os.cpu_count(),
        },
        "grid": {"kappa": list(KAPPAS), "floor": list(FLOORS), "newton_steps": [1],
                 "forms": ["mean_value"],
                 "default_setting": setting_key(DEFAULT[0], DEFAULT[1], 1)},
        "method_order_per_case": ["d: newton_krawczyk_certify_grid (all settings)",
                                  "d2: one single certificate call at the default setting (timed)",
                                  "a: flat-start Newton", "b: warm-start Newton", "c: certify.py check"],
        "splits": {},
    }

    partitions = [Partition(args.split, part) for part in parts]
    rows = []
    t_start = time.time()
    for P in partitions:
        scen = P.scen[: args.max]
        print(f"{args.split} part {P.part}: {len(scen)} scenarios", flush=True)
        t0 = time.time()
        for i, s in enumerate(scen):
            net, b = P.build(s)
            rec, outc = run_case(net, b, P.prediction(s), st, [(1, "mean_value")])
            rows.append((rec, outc))
            if i % 25 == 0:
                print(f"  {i} {s} {rec['verdict']} {time.time() - t0:.0f}s", flush=True)
        print(f"{args.split} part {P.part} done in {time.time() - t0:.0f}s", flush=True)

    plan_list = [(1, "mean_value")]
    best1 = max(summarize_setting(rows, setting_key(k, f, 1))["certified_share_pct"]
                for k in KAPPAS for f in FLOORS)
    print(f"best one-step certified share: {best1}%", flush=True)
    if args.two_step_if_low and best1 < 50.0:
        print("under half: also sweeping two Newton steps before the test", flush=True)
        i = 0
        for P in partitions:
            scen = P.scen[: args.max]
            t0 = time.time()
            for s in scen:
                net, b = P.build(s)
                rec2, outc = run_case(net, b, P.prediction(s), st, [(2, "mean_value")],
                                      baselines=False, defaults=False)
                rows[i][1].update(outc)
                rows[i][0].setdefault("grid_seconds", {}).update(rec2.get("grid_seconds", {}))
                i += 1
            print(f"two-step part {P.part} done in {time.time() - t0:.0f}s", flush=True)
        plan_list.append((2, "mean_value"))

    if args.natural_diagnostic:
        P = partitions[0]
        scen = P.scen[: args.natural_max]
        print(f"natural-form diagnostic on {len(scen)} scenarios", flush=True)
        t0 = time.time()
        for i, s in enumerate(scen):
            net, b = P.build(s)
            rec2, outc = run_case(net, b, P.prediction(s), st, [(1, "natural")],
                                  baselines=False, defaults=False)
            rows[i][1].update(outc)
            rows[i][0].setdefault("grid_seconds", {}).update(rec2.get("grid_seconds", {}))
        plan_list.append((1, "natural"))
        print(f"natural diagnostic done in {time.time() - t0:.0f}s", flush=True)

    out["grid"]["newton_steps"] = [p[0] for p in plan_list]
    out["grid"]["forms"] = sorted({p[1] for p in plan_list})
    out["elapsed_s"] = time.time() - t_start
    s = summarize_split(rows, args.split, parts, plan_list, setting_key(DEFAULT[0], DEFAULT[1], 1))
    s["per_case"] = [
        dict(rec, **{"fastcert": {k: {"verdict": v["verdict"], "reason": v["reason"],
                                      "audit_contains": None if v["audit"] is None else v["audit"]["contains"],
                                      "excess": None if v["audit"] is None else v["audit"]["excess"],
                                      "margin": v["inclusion_margin"]}
                      for k, v in outc.items()}})
        for rec, outc in rows]
    out["splits"][args.split] = s

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", args.out, flush=True)
    best = sorted(s["settings"].items(), key=lambda kv: -kv[1]["certified"])
    print(args.split, s["n_scenarios"], "scenarios; best:", best[0][0], best[0][1]["certified"],
          "certified, false", best[0][1]["false_certificates"], flush=True)


if __name__ == "__main__":
    main()
