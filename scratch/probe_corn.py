"""Compare interval residual over a small box against exact float F at corners/center."""
import numpy as np
from probe_infl import build, scen, pred_g   # reuse; probe_infl's module body also runs (fine, small)
import certificate as cc
from certificate import residual_interval, cbox_from_box, jacobian, kantorovich_certify

s = scen[1]
net, b = build(s)
p = pred_g.get_group(s).sort_values("bus")
Vm0 = p.vm_pu.values.copy(); Va0 = p.va.values.copy()
setp = net.pv | net.ref
Vm0[setp] = net.Vm_set[setp]; Va0[net.ref] = net.Va_ref
pvpq_idx = np.where(net.pv | net.pq)[0]
pq_idx = np.where(net.pq)[0]
m = pvpq_idx.size + pq_idx.size

def F_exact(vm, va):
    V = vm * np.exp(1j * va)
    S = V * np.conj(net.Y @ V)
    return np.concatenate([(S.real - net.P_spec)[pvpq_idx], (S.imag - net.Q_spec)[pq_idx]])

V0 = Vm0 * np.exp(1j * Va0)
S0 = V0 * np.conj(net.Y @ V0)
F0 = np.concatenate([(S0.real - net.P_spec)[pvpq_idx], (S0.imag - net.Q_spec)[pq_idx]])
print("|F0| inf-name:", np.max(np.abs(F0)), " 2-norm:", np.linalg.norm(F0))

# interval residual at a tiny zero-ish box: should match F0 within ~1e-11
eps = 1e-12
cbox = cbox_from_box(net, Vm0, Va0, np.full(m, -eps), np.full(m, eps), pvpq_idx, pq_idx)
res = residual_interval(net, cbox[4], cbox[5], cbox[6], cbox[7])
w_lo = np.concatenate([res[0][pvpq_idx], res[2][pq_idx]])
w_hi = np.concatenate([res[1][pvpq_idx], res[3][pq_idx]])
print("zero-ish box: max deviation from F0:", float(np.max(np.maximum(np.abs(w_lo - F0), np.abs(w_hi - F0)))))

# box at rho = 1e-3: interval vs exact float F at corners
rho = 1e-3
cbox = cbox_from_box(net, Vm0, Va0, np.full(m, -rho), np.full(m, rho), pvpq_idx, pq_idx)
res = residual_interval(net, cbox[4], cbox[5], cbox[6], cbox[7])
w_lo = np.concatenate([res[0][pvpq_idx], res[2][pq_idx]])
w_hi = np.concatenate([res[1][pvpq_idx], res[3][pq_idx]])
width = float(np.max(w_hi - w_lo))
print(f"rho=1e-3 interval max width: {width:.3e}   (expect ~ 2*sigma|J|*rho; max|J| row = 6417)")
# exact F at a few random points inside the box
rng = np.random.default_rng(3)
mx = 0.0
for _ in range(8):
    d = rng.uniform(-rho, rho, size=m)
    vm = Vm0.copy(); va = Va0.copy()
    vm[pq_idx] = Vm0[pq_idx] + d[pvpq_idx.size:]
    va[pvpq_idx] = Va0[pvpq_idx] + d[:pvpq_idx.size]
    Fx = F_exact(vm, va)
    outside = float(np.max(np.maximum(Fx - w_hi, w_lo - Fx)))
    mx = max(mx, outside)
print("max distance of exact F outside interval:", mx)
