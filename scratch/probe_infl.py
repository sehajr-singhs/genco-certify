"""Temporary probe: measure ValidatedLU correctness, level counts, and interval-image inflation."""
import os, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from proto_cert2 import build, scen, pred_g, st  # reuse loader
import certificate as cc
from certificate import ValidatedLU, residual_interval, cbox_from_box, jacobian, widen, kantorovich_certify

s = scen[1]   # case k=1 from earlier run: certified by NR, small eta
net, b = build(s)
p = pred_g.get_group(s).sort_values("bus")
Vm0 = p.vm_pu.values.copy(); Va0 = p.va.values.copy()
setp = net.pv | net.ref
Vm0[setp] = net.Vm_set[setp]; Va0[net.ref] = net.Va_ref
V0 = Vm0 * np.exp(1j * Va0)
pvpq_idx = np.where(net.pv | net.pq)[0]
pq_idx = np.where(net.pq)[0]
S0 = V0 * np.conj(net.Y @ V0)
F0 = np.concatenate([(S0.real - net.P_spec)[pvpq_idx], (S0.imag - net.Q_spec)[pq_idx]])
t0 = time.perf_counter()
lu = spla.splu(jacobian(net, V0), options={"Equil": False})
t1 = time.perf_counter()
print(f"splu: {1000*(t1-t0):.1f} ms, nnz(L)={lu.L.nnz}, nnz(U)={lu.U.nnz}")
s0 = lu.solve(-F0)
eta = np.max(np.abs(s0))
print(f"eta={eta:.3e}, m={pvpq_idx.size + pq_idx.size}")

vlu = ValidatedLU(lu, pvpq_idx.size + pq_idx.size)
print(f"nlev_fwd={len(vlu.f_levels)}, nlev_bwd={len(vlu.b_levels)}")

# 1) correctness: float RHS, zero-width box
rng = np.random.default_rng(0)
err = 0.0
for _ in range(3):
    w = rng.normal(size=pvpq_idx.size + pq_idx.size) * 1e-3
    z = vlu.solve(w, w)
    z_ref = lu.solve(w)
    scale = np.max(np.abs(z_ref))
    err = max(err, np.max(np.abs(z - z_ref)) / max(scale, 1e-300))
print(f"float-RHS relative error vs lu.solve: {err:.2e}")

# 2) row-sum measure: solve over [+-1]
w = np.full(pvpq_idx.size + pq_idx.size, 1.0)
lo, hi = vlu.solve(w, w)
print(f"enclosure of A*[+1] : max(hi)={np.max(hi):.4e}  (||A||_inf bound)")
t0 = time.perf_counter()
for _ in range(3):
    vlu.solve(w, w)
t1 = time.perf_counter()
print(f"per vlu.solve: {1000*(t1-t0)/3:.1f} ms")
rho = 2 * eta
m = pvpq_idx.size + pq_idx.size
cbox = cbox_from_box(net, Vm0, Va0, np.full(m, -rho), np.full(m, rho), pvpq_idx, pq_idx)
res = residual_interval(net, cbox[4], cbox[5], cbox[6], cbox[7])
w_lo = np.concatenate([res[0][pvpq_idx], res[2][pq_idx]])
w_hi = np.concatenate([res[1][pvpq_idx], res[3][pq_idx]])
wmax = np.max(np.maximum(np.abs(w_lo), np.abs(w_hi)))
print(f"max|F(X) interval| = {wmax:.3e}  (rho={rho:.3e}, ratio={wmax/rho:.1f})")
z_lo, z_hi = vlu.solve(w_lo, w_hi)
zmax = np.max(np.maximum(np.abs(z_lo), np.abs(z_hi)))
zmid = np.max(np.abs((z_lo + z_hi) / 2))
print(f"max|A*F(X) image|  = {zmax:.3e}  ratio vs rho = {zmax/rho:.1f}, mid-magn={zmid:.3e}")
J = jacobian(net, V0)
Jrow = J.copy(); Jrow.data = np.abs(Jrow.data)
row_J = np.asarray(Jrow.sum(axis=1)).ravel()
print(f"nnz(J)={J.nnz}, max row-sum |J| = {np.max(row_J):.3f}")

