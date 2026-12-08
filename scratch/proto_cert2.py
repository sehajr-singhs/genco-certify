"""Temporary probe: end-to-end sanity check of the certificate on real scenario data."""
import os, sys, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from certify import Network, Settings, certify, limits

PART = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SPLIT = sys.argv[2] if len(sys.argv) > 2 else "test_1"
NMAX = int(sys.argv[3]) if len(sys.argv) > 3 else 12
D = os.path.join("data", SPLIT, f"part{PART}")
BASE = 100.0

bus = pd.read_parquet(os.path.join(D, "bus_data.parquet"))
br = pd.read_parquet(os.path.join(D, "branch_data.parquet"))
gen = pd.read_parquet(os.path.join(D, "gen_data.parquet"))
yb = pd.read_parquet(os.path.join(D, "y_bus_data.parquet"))
pred = pd.read_parquet(os.path.join(D, "genco_predictions.parquet"))
scen = sorted(set(bus.scenario.unique()) & set(pred.scenario.unique()))[:NMAX]
bus_g, br_g, gen_g, yb_g, pred_g = (x.groupby("scenario") for x in (bus, br, gen, yb, pred))
print(f"{SPLIT} part{PART}: {len(scen)} scenarios")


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
    net = Network(
        Y=Y, pq=pq, pv=pv, ref=ref,
        P_spec=(b.Pg.values - b.Pd.values) / BASE, Q_spec=(b.Qg.values - b.Qd.values) / BASE,
        Vm_set=b.Vm.values, Va_ref=float(np.radians(b.Va.values[ref][0])),
        vmin=b.min_vm_pu.values, vmax=b.max_vm_pu.values, Qd=b.Qd.values / BASE,
        qg_min=qmin, qg_max=qmax,
        br_f=r.from_bus.values.astype(int), br_t=r.to_bus.values.astype(int),
        Yff=c("Yff_r", "Yff_i"), Yft=c("Yft_r", "Yft_i"), Ytf=c("Ytf_r", "Ytf_i"), Ytt=c("Ytt_r", "Ytt_i"),
        rate=r.rate_a.values / BASE)
    return net, b


st = Settings()


def load_case(s):
    net, b = build(s)
    p = pred_g.get_group(s).sort_values("bus")
    Vm_t, Va_t = b.Vm.values, np.radians(b.Va.values)
    Vm_p, Va_p = p.vm_pu.values, p.va.values
    return net, Vm_t, Va_t, Vm_p, Va_p


if __name__ == "__main__":
    import certificate as cc
    from certificate import kantorovich_certify, box_contains, CertSettings

    ok_cert = 0
    for k, s in enumerate(scen):
        net, Vm_t, Va_t, Vm_p, Va_p = load_case(s)
        t0 = time.perf_counter()
        outcert, _ = certify(net, Vm_p, Va_p, st)
        t1 = time.perf_counter()
        outk, box = kantorovich_certify(net, Vm_p, Va_p, st)
        t2 = time.perf_counter()
        verdict = outk["verdict"]
        line = (f"k={k:3d} nr={outcert['verdict']:9s} kv={verdict:9s} "
                f"t_nr={1000*(t1-t0):6.1f} t_kv={1000*(t2-t1):6.1f} "
                f"step={outk.get('newton_step', -1):9.2e} rho={outk.get('rho', -1):9.2e} "
                f"reason={outk.get('reason','-'):26s}")
        if verdict == "CERTIFIED":
            ok_cert += 1
            cont, dist = box_contains(box, Vm_t, Va_t)
            line += f" containGT={cont} distGT={dist:8.1e}"
        print(line, flush=True)
    print("certified:", ok_cert, "/", len(scen))
