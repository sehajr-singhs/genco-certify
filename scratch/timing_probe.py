"""Quick cost check of the candidate validated-box certificate steps on real scenarios."""
import os, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from certify import Network, Settings, newton, limits

PART, SPLIT, MAXS = 0, "test_5", 2
D = os.path.join("data", SPLIT, f"part{PART}")
BASE = 100.0
bus = pd.read_parquet(os.path.join(D, "bus_data.parquet"))
br = pd.read_parquet(os.path.join(D, "branch_data.parquet"))
yb = pd.read_parquet(os.path.join(D, "y_bus_data.parquet"))
pred = pd.read_parquet(os.path.join(D, "genco_predictions.parquet"))
scen = sorted(set(bus.scenario.unique()) & set(pred.scenario.unique()))[:MAXS]
bus_g, br_g, yb_g, pred_g = (x.groupby("scenario") for x in (bus, br, yb, pred))

for s in scen:
    b = bus_g.get_group(s).sort_values("bus")
    n = len(b)
    y = yb_g.get_group(s)
    Y = sp.csr_matrix((y.G.values + 1j * y.B.values, (y.index1.values, y.index2.values)), shape=(n, n))
    pq, pv, ref = (b[c].values > 0.5 for c in ("PQ", "PV", "REF"))
    p = pred_g.get_group(s).sort_values("bus")
    Vm0, Va0 = p.vm_pu.values, np.asarray(p.va.values, dtype=float)
    Vm0 = Vm0.copy(); Va0 = Va0.copy()
    Vm0[pv | ref] = b.Vm.values[pv | ref]
    Va0[ref] = float(np.radians(b.Va.values[ref][0]))
    net = Network(Y=Y, pq=pq, pv=pv, ref=ref, P_spec=(b.Pg.values - b.Pd.values) / BASE,
                  Q_spec=(b.Qg.values - b.Qd.values) / BASE, Vm_set=b.Vm.values,
                  Va_ref=float(np.radians(b.Va.values[ref][0])), vmin=b.min_vm_pu.values,
                  vmax=b.max_vm_pu.values, Qd=b.Qd.values / BASE, qg_min=np.zeros(n), qg_max=np.full(n, np.inf),
                  br_f=np.zeros(0, dtype=int), br_t=np.zeros(0, dtype=int), Yff=np.zeros(0), Yft=np.zeros(0),
                  Ytf=np.zeros(0), Ytt=np.zeros(0), rate=np.zeros(0))
    st = Settings()
    V = Vm0 * np.exp(1j * Va0)
    S = V * np.conj(Y @ V)
    dP = S.real - net.P_spec
    dQ = S.imag - net.Q_spec
    F0 = np.concatenate([dP[net.pv | net.pq], dQ[net.pq]])

    t0 = time.perf_counter()
    # Jacobian (copied logic from newton) at x0
    pvpq = np.where(net.pv | net.pq)[0]
    pqix = np.where(net.pq)[0]
    Ibus = Y @ V
    dV = sp.diags(V); dI = sp.diags(Ibus); dVn = sp.diags(V / np.abs(V))
    dS_dVa = 1j * dV @ np.conj(dI - Y @ dV)
    dS_dVm = dV @ np.conj(Y @ dVn) + np.conj(dI) @ dVn
    J11 = dS_dVa[pvpq][:, pvpq].real
    J12 = dS_dVm[pvpq][:, pqix].real
    J21 = dS_dVa[pqix][:, pvpq].imag
    J22 = dS_dVm[pqix][:, pqix].imag
    J = sp.bmat([[J11, J12], [J21, J22]], format="csc")
    t1 = time.perf_counter()
    lu = spla.splu(J)
    t2 = time.perf_counter()
    s0 = lu.solve(-F0)
    t3 = time.perf_counter()
    eta = np.max(np.abs(s0))
    t4 = time.perf_counter()
    I = np.eye(n if False else J.shape[0])
    Yinv = lu.solve(I)
    t5 = time.perf_counter()
    A = -Yinv
    Yabs = np.abs(Yinv)
    fm = np.concatenate([dP[net.pv | net.pq], dQ[net.pq]])
    fd_rm = Yabs @ (Yinv @ fm - (Yinv @ fm))
    c = Yinv @ fm
    t6 = time.perf_counter()
    print(f"scen {s}: J={1e3*(t1-t0):.1f}ms lu={1e3*(t2-t1):.1f}ms step={1e3*(t3-t2):.1f}ms "
          f"score={1e3*(t4-t3):.1f}ms Yinv={1e3*(t5-t4):.1f}ms matvec={1e3*(t6-t5):.1f}ms "
          f"n={n} pvpq={len(pvpq)} eta={eta:.3e} mis={np.max(np.abs(F0)):.2e}")
