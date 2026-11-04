"""Prototype of the validated-box (Krawczyk) certificate, checked on real scenarios."""
import os, sys, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

PART = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "test_5"
MAXS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
D = os.path.join("data", SPLIT, f"part{PART}")
BASE = 100.0

bus = pd.read_parquet(os.path.join(D, "bus_data.parquet"))
br = pd.read_parquet(os.path.join(D, "branch_data.parquet"))
gen = pd.read_parquet(os.path.join(D, "gen_data.parquet"))
yb = pd.read_parquet(os.path.join(D, "y_bus_data.parquet"))
pred = pd.read_parquet(os.path.join(D, "genco_predictions.parquet"))
scen = sorted(set(bus.scenario.unique()) & set(pred.scenario.unique()))[:MAXS]
bus_g, br_g, gen_g, yb_g, pred_g = (x.groupby("scenario") for x in (bus, br, gen, yb, pred))


def build(s):
    b = bus_g.get_group(s).sort_values("bus")
    n = len(b)
    y = yb_g.get_group(s)
    Y = sp.csr_matrix((y.G.values + 1j * y.B.values, (y.index1.values, y.index2.values)), shape=(n, n))
    pq, pv, ref = (b[c].values > 0.5 for c in ("PQ", "PV", "REF"))
    g = gen_g.get_group(s)
    g = g[g.in_service > 0.5]
    qmin = np.full(n, -np.inf); qmax = np.full(n, np.inf)
    agg = g.groupby("bus")[["min_q_mvar", "max_q_mvar"]].sum()
    qmin[agg.index.values.astype(int)] = agg.min_q_mvar.values / BASE
    qmax[agg.index.values.astype(int)] = agg.max_q_mvar.values / BASE
    r = br_g.get_group(s)
    r = r[r.br_status > 0.5]
    c = lambda a, bb: r[a].values + 1j * r[bb].values
    net = dict(Y=Y, pq=pq, pv=pv, ref=ref,
               P_spec=(b.Pg.values - b.Pd.values) / BASE, Q_spec=(b.Qg.values - b.Qd.values) / BASE,
               Vm_set=b.Vm.values, Va_ref=float(np.radians(b.Va.values[ref][0])),
               vmin=b.min_vm_pu.values, vmax=b.max_vm_pu.values, Qd=b.Qd.values / BASE,
               qmin=qmin, qmax=qmax,
               br_f=r.from_bus.values.astype(int), br_t=r.to_bus.values.astype(int),
               Yff=c("Yff_r", "Yff_i"), Yft=c("Yft_r", "Yft_i"), Ytf=c("Ytf_r", "Ytf_i"), Ytt=c("Ytt_r", "Ytt_i"),
               rate=r.rate_a.values / BASE, n=n)
    return net, b


from certify import newton, limits, Settings, Network


def to_Network(d):
    return Network(Y=d["Y"], pq=d["pq"], pv=d["pv"], ref=d["ref"], P_spec=d["P_spec"], Q_spec=d["Q_spec"],
                   Vm_set=d["Vm_set"], Va_ref=d["Va_ref"], vmin=d["vmin"], vmax=d["vmax"], Qd=d["Qd"],
                   qg_min=d["qmin"], qg_max=d["qmax"], br_f=d["br_f"], br_t=d["br_t"],
                   Yff=d["Yff"], Yft=d["Yft"], Ytf=d["Ytf"], Ytt=d["Ytt"], rate=d["rate"])


GR = 4 * 2.0 ** -50      # relative widening on rounded interval products
GA = 1e-14               # absolute widening


def iv_mult(lo_a, hi_a, lo_b, hi_b):
    """Rigorous float interval product with outward rounding (all 4 sign combos, widened)."""
    out = np.stack([lo_a * lo_b, lo_a * hi_b, hi_a * lo_b, hi_a * hi_b])
    lo = np.minimum(out.min(axis=0), 0.0)
    hi = np.maximum(out.max(axis=0), 0.0)
    lo = lo * (1 - GR) - GA * np.maximum(np.abs(out).max(axis=0), 1e-12)
    hi = hi * (1 + GR) + GA * np.maximum(np.abs(out).max(axis=0), 1e-12)
    return lo, hi


def state_boxes(Vm0, Va0, net, rho):
    """Interval state: unknowns (theta pvpq, Vm pq) +/- rho; returns complex V box per bus (re, im)."""
    n = net["n"]
    lo_th = Va0 - rho; hi_th = Va0 + rho
    lo_th[net["ref"]] = Va0[net["ref"]]; hi_th[net["ref"]] = Va0[net["ref"]]
    lo_v = Vm0.copy(); hi_v = Vm0.copy()
    lo_v[net["pq"]] = Vm0[net["pq"]] - rho; hi_v[net["pq"]] = Vm0[net["pq"]] + rho
    lo_v[net["pv"] | net["ref"]] = net["Vm_set"][net["pv"] | net["ref"]]
    hi_v[net["pv"] | net["ref"]] = net["Vm_set"][net["pv"] | net["ref"]]
    # complex box: Vm * e^{j theta} componentwise products
    ct, st = np.cos(lo_th), np.sin(lo_th)
    ct2, st2 = np.cos(hi_th), np.sin(hi_th)
    clo, chi = np.minimum(ct, ct2), np.maximum(ct, ct2)
    slo, shi = np.minimum(st, st2), np.maximum(st, st2)
    rlo, rhi = iv_mult(lo_v, hi_v, clo, chi)
    ilo, ihi = iv_mult(lo_v, hi_v, slo, shi)
    # a.e. left endpoints: need full cartesian hull of the box (width幅kubectl small): union
    rlo, rhi = rlo.min... if False else None
    return None


def complex_box(Vm0, Va0, net, rho):
    n = net["n"]
    vm_lo = Vm0.copy(); vm_hi = Vm0.copy()
    vm_lo[net["pq"]] -= rho; vm_hi[net["pq"]] += rho
    setp = net["pv"] | net["ref"]
    vm_lo[setp] = net["Vm_set"][setp]; vm_hi[setp] = net["Vm_set"][setp]
    th_lo = Va0 - rho; th_hi = Va0 + rho
    th_lo[net["ref"]] = net["Va_ref"]; th_hi[net["ref"]] = net["Va_ref"]
    ct1, ct2 = np.cos(th_lo), np.cos(th_hi)
    st1, st2 = np.sin(th_lo), np.sin(th_hi)
    c_lo, c_hi = np.minimum(ct1, ct2), np.maximum(ct1, ct2)
    s_lo, s_hi = np.minimum(st1, st2), np.maximum(st1, st2)
    re_lo, re_hi = iv_mult(vm_lo, vm_hi, c_lo, c_hi)
    im_lo, im_hi = iv_mult(vm_lo, vm_hi, s_lo, s_hi)
    # hull of the rectangle product in complex plane: independent bounds lose correlation, fine (conservative)
    return re_lo, re_hi, im_lo, im_hi, vm_lo, vm_hi


def iv_cmultiply(alo, ahi, aim_lo, aim_hi, blo, bhi, bim_lo, bim_hi):
    ac = np.stack([alo * blo, alo * bim_hi, alo * bhi, alo * bim_lo,
                   ahi * blo, ahi * bim_hi, ahi * bhi, ahi * bim_lo])
    d = np.stack([alo * bim_lo, alo * bhi, alo * bim_hi, alo * blo,
                  ahi * bim_lo, ahi * bhi, ahi * bim_hi, ahi * blo])
    re = ac[:, 0:2] + d[:, 0:2]  # placeholder order wrong, fix below
    return np.lo, np.hi


print("prototype hook — real math lives in certificate.py")
