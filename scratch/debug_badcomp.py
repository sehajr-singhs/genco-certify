"""Isolate the bad component of the zero-width interval residual."""
import numpy as np
from probe_infl import build, scen, pred_g
from certificate import residual_interval, cbox_from_box

s = scen[1]
net, b = build(s)
p = pred_g.get_group(s).sort_values("bus")
Vm0 = p.vm_pu.values.copy(); Va0 = p.va.values.copy()
setp = net.pv | net.ref
Vm0[setp] = net.Vm_set[setp]; Va0[net.ref] = net.Va_ref
pvpq_idx = np.where(net.pv | net.pq)[0]
pq_idx = np.where(net.pq)[0]
m = pvpq_idx.size + pq_idx.size
print("dims: pv+pq =", pvpq_idx.size, "pq =", pq_idx.size, "m =", m)

cbox = cbox_from_box(net, Vm0, Va0, np.full(m, 0.0), np.full(m, 0.0), pvpq_idx, pq_idx)
re_lo, re_hi, im_lo, im_hi = cbox[4], cbox[5], cbox[6], cbox[7]
print("cbox re/im degenerate:", float(np.max(np.abs(re_hi - re_lo))), float(np.max(np.abs(im_hi - im_lo))))
V = Vm0 * np.exp(1j * Va0)
YV = net.Y @ V
res = residual_interval(net, re_lo, re_hi, im_lo, im_hi)
yv_re_lo, yv_re_hi, yv_im_lo, yv_im_hi = res[4], res[5], res[6], res[7]
yv_re_mid = (yv_re_lo + yv_re_hi) / 2
yv_im_mid = (yv_im_lo + yv_im_hi) / 2
err_re = np.maximum(np.abs(yv_re_mid - YV.real), (yv_re_hi - yv_re_lo) / 2)
err_im = np.maximum(np.abs(yv_im_mid - YV.imag), (yv_im_hi - yv_im_lo) / 2)
k = int(np.argmax(err_re + err_im))
print("worst bus:", k, " err_re:", err_re[k], " err_im:", err_im[k])
print("  V =", V[k], " YV exact =", YV[k])
print("  yv interval re:", yv_re_lo[k], yv_re_hi[k], " im:", yv_im_lo[k], yv_im_hi[k])
row = net.Y.getrow(k)
print("  Y row nnz:", row.nnz, " entries:", list(zip(row.indices.tolist(), np.round(np.real(row.data), 5).tolist())))
print("  neighbor vs:", V[row.indices])
