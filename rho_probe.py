"""Probe: np.linalg.inv cost, and Jacobi splitting spectral radius for the Krawczyk design."""
import os, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from certify import Network, Settings

PART, SPLIT, MAXS = 0, "test_5", 3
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
    Vm0 = p.vm_pu.values.copy(); Va0 = np.asarray(p.va.values, dtype=float).copy()
    Vm0[pv | ref] = b.Vm.values[pv | ref]
    Va0[ref] = float(np.radians(b.Va.values[ref][0]))
    net = Network(Y=Y, pq=pq, pv=pv, ref=ref, P_spec=(b.Pg.values - b.Pd.values) / BASE,
                  Q_spec=(b.Qg.values - b.Qd.values) / BASE, Vm_set=b.Vm.values,
                  Va_ref=float(np.radians(b.Va.values[ref][0])), vmin=b.min_vm_pu.values,
                  vmax=b.max_vm_pu.values, Qd=b.Qd.values / BASE, qg_min=np.zeros(n), qg_max=np.full(n, np.inf),
                  br_f=np.zeros(0, dtype=int), br_t=np.zeros(0, dtype=int), Yff=np.zeros(0), Yft=np.zeros(0),
                  Ytf=np.zeros(0), Ytt=np.zeros(0), rate=np.zeros(0))
    V = Vm0 * np.exp(1j * Va0)
    pvpq = np.where(net.pv | net.pq)[0]
    pqix = np.where(net.pq)[0]
    Ibus = Y @ V
    dV = sp.diags(V); dI = sp.diags(Ibus); dVn = sp.diags(V / np.abs(V))
    dS_dVa = 1j * dV @ np.conj(dI - Y @ dV)
    dS_dVm = dV @ np.conj(Y @ dVn) + np.conj(dI) @ dVn
    J = sp.bmat([[dS_dVa[pvpq][:, pvpq].real, dS_dVm[pvpq][:, pqix].real],
                 [dS_dVa[pqix][:, pvpq].imag, dS_dVm[pqix][:, pqix].imag]], format="csc")

    t0 = time.perf_counter()
    dJ = J.toarray()
    t1 = time.perf_counter()
    Ainv = np.linalg.inv(dJ)
    t2 = time.perf_counter()
    Dd = sp.diags(J.diagonal())
    N = (sp.eye(J.shape[0], format="csr") - Dd @ J).tocsr()
    t3 = time.perf_counter()
    lam = spla.eigs(N.asformat("csr"), k=1, which="LM", maxiter=5000, return_eigenvectors=False)
    t4 = time.perf_counter()
    Dl = np.abs(J.diagonal())
    print(f"scen {s}: dense={1e3*(t1-t0):.0f}ms inv={1e3*(t2-t1):.0f}ms N-form={1e3*(t3-t2):.0f}ms "
          f"rhoJacobi={abs(lam[0]):.4f} infN={np.max(np.abs(N).sum(axis=1)):.3f} "
          f"minD={Dl.min():.1f} {time.time()-os.times()[4] if False else ''}")
