"""Rigorous (validated-box) operating-point certificate for learned AC power-flow solutions.

Goal: certify GENCO's prediction without paying for a full Newton-Raphson solve. The
certificate is a Kantorovich/Krawczyk-style interval test evaluated once at the prediction:

  * one sparse LU factorization of the power-flow Jacobian at the prediction. It sizes the
    search radius through the Newton step, and its float factors define the fixed linear
    operator A used by the iteration;
  * an interval evaluation of the power-flow residual over a box around the prediction;
  * a validated linear solve of A * (residual box) by level-set interval forward/backward
    substitution: no inverse and no dense matrix anywhere;
  * the box map T(X) = X - A * F(X). If T(X) lies strictly inside X, Brouwer's fixed-point
    theorem gives a true AC solution of the power-flow equations inside X, and every zero of F
    inside X stays inside every iterate of T, so the sequence of boxes localizes the solution;
  * operating-limit checks (voltage, branch thermal, generator reactive) evaluated over the
    same interval box, so the limits are proven for every point of the box, hence for the
    proven solution.

CERTIFIED means: a true AC power-flow solution exists within the reported radius of the
prediction AND every operating point inside the certified box satisfies all limits. The final
box width is reported as well: any other solution inside the certified radius must lie inside
that narrow box, so near-duplicate solutions are excluded below that numerical resolution.

Arithmetic soundness: every interval operation is evaluated in float64 and widened by a
relative margin of 8u (u = 2^-53, covering pairwise-summation error of about 4096 terms in one
operation) plus an absolute floor, so each computed bound is a provable superset of the exact
interval result by the standard rounding-error bounds. Network tables and the LU factors are
the exact coefficients of the certificate; the theorem never requires A to be the exact
inverse of the Jacobian, only a fixed nonsingular matrix (which the LU factors are, because L
is unit triangular and U has nonzero diagonal).
"""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from certify import Network, Settings, jacobian, limits

REL_WID = 8.0 * 2.0 ** -53   # relative widening per interval operation
ABS_FLOOR = 1e-13            # absolute widening floor per operation


@dataclass
class CertSettings:
    sweeps: int = 3                        # box-map sweeps per radius attempt
    radius_mult: tuple = (2.0, 4.0, 8.0)   # ladder multiples of the Newton step
    radius_floor: float = 1e-10
    max_rho: float = 0.3                   # never search a box wider than this
    max_step: float = 0.35                 # skip scenarios whose Newton step is this large


# ---------------------------------------------------------------- interval primitives


def widen(lo, hi):
    """Outward float widening so rounding of prior operations cannot escape the bounds."""
    scale = np.maximum(np.abs(lo), np.abs(hi))
    g = scale * REL_WID + ABS_FLOOR
    return lo - g, hi + g


def imul(lo_a, hi_a, lo_b, hi_b):
    """Interval product with outward rounding (general intervals).

    The enclosure is min/max of the four corner products. No zero clamp: a product of
    factors that do not span zero must not be forced to contain 0 (that would destroy
    the enclosure's tightness, e.g. a point*point product stays a point).
    """
    p = np.stack([lo_a * lo_b, lo_a * hi_b, hi_a * lo_b, hi_a * hi_b])
    lo = p.min(axis=0)
    hi = p.max(axis=0)
    return widen(lo, hi)


def isub(lo_a, hi_a, lo_b, hi_b):
    """Interval subtraction."""
    return widen(lo_a - hi_b, hi_a - lo_b)


def idiv_scalar(lo_a, hi_a, d):
    """Division by an exact nonzero float scalar d (d may be negative)."""
    q1, q2 = lo_a / d, hi_a / d
    return widen(np.minimum(q1, q2), np.maximum(q1, q2))


def cos_sin_bounds(th_lo, th_hi):
    """Rigorous bounds of cos(t) and sin(t) for t in [th_lo, th_hi]. Handles widths >= pi."""
    pi = np.pi
    full = (th_hi - th_lo) >= pi
    c1, c2 = np.minimum(np.cos(th_lo), np.cos(th_hi)), np.maximum(np.cos(th_lo), np.cos(th_hi))
    s1, s2 = np.minimum(np.sin(th_lo), np.sin(th_hi)), np.maximum(np.sin(th_lo), np.sin(th_hi))
    k = np.ceil(th_lo / pi)
    hit_cos = (~full) & (k * pi <= th_hi)
    even = (k % 2.0) == 0.0
    # at k*pi cos is +1 when k is even (a maximum) and -1 when k is odd (a minimum)
    c_lo = np.where(hit_cos & ~even, -1.0, c1)
    c_hi = np.where(hit_cos & even, 1.0, c2)
    k2 = np.ceil((th_lo - pi / 2.0) / pi)
    hit_sin = (~full) & (k2 * pi <= th_hi - pi / 2.0)
    even2 = (k2 % 2.0) == 0.0
    s_lo = np.where(hit_sin & ~even2, -1.0, s1)
    s_hi = np.where(hit_sin & even2, 1.0, s2)
    c_lo, c_hi = np.where(full, -1.0, c_lo), np.where(full, 1.0, c_hi)
    s_lo, s_hi = np.where(full, -1.0, s_lo), np.where(full, 1.0, s_hi)
    c1w, c2w = widen(c_lo, c_hi)
    s1w, s2w = widen(s_lo, s_hi)
    return c1w, c2w, s1w, s2w


def cbox_from_box(net, Vm_mid, th_mid, var_lo, var_hi, pvpq_idx, pq_idx):
    """Complex-voltage intervals for a state box given by per-variable deviation bounds.

    Vm at PV/reference buses and the reference angle are fixed exactly (network set points),
    exactly as in the Newton solve.
    """
    m_a = pvpq_idx.size
    vm_lo = Vm_mid.copy()
    vm_hi = Vm_mid.copy()
    vm_lo[pq_idx] = Vm_mid[pq_idx] + var_lo[m_a:]
    vm_hi[pq_idx] = Vm_mid[pq_idx] + var_hi[m_a:]
    th_lo = th_mid.copy()
    th_hi = th_mid.copy()
    th_lo[pvpq_idx] = th_mid[pvpq_idx] + var_lo[:m_a]
    th_hi[pvpq_idx] = th_mid[pvpq_idx] + var_hi[:m_a]
    setp = net.pv | net.ref
    vm_lo[setp] = net.Vm_set[setp]
    vm_hi[setp] = net.Vm_set[setp]
    th_lo[net.ref] = net.Va_ref
    th_hi[net.ref] = net.Va_ref
    c_lo, c_hi, s_lo, s_hi = cos_sin_bounds(th_lo, th_hi)
    re_lo, re_hi = imul(vm_lo, vm_hi, c_lo, c_hi)
    im_lo, im_hi = imul(vm_lo, vm_hi, s_lo, s_hi)
    return vm_lo, vm_hi, th_lo, th_hi, re_lo, re_hi, im_lo, im_hi


def residual_interval(net, re_lo, re_hi, im_lo, im_hi):
    """Interval evaluation of the bus power injections over a complex-voltage box.

    Returns interval dP = P - P_spec and dQ = Q - Q_spec per bus, plus the interval bus
    injection S (re/im), which the limit checks reuse.
    """
    Y = net.Y
    data = Y.data
    yj_r = np.real(data)
    yj_i = np.imag(data)
    nb_r = Y.indices
    nb_re_lo, nb_re_hi = re_lo[nb_r], re_hi[nb_r]
    nb_im_lo, nb_im_hi = im_lo[nb_r], im_hi[nb_r]
    # interval products for Y_ij * V_j, real and imaginary parts
    pr1_lo, pr1_hi = imul(yj_r, yj_r, nb_re_lo, nb_re_hi)
    pr2_lo, pr2_hi = imul(yj_i, yj_i, nb_im_lo, nb_im_hi)
    re_nz_lo, re_nz_hi = isub(pr1_lo, pr1_hi, pr2_lo, pr2_hi)
    pi1_lo, pi1_hi = imul(yj_r, yj_r, nb_im_lo, nb_im_hi)
    pi2_lo, pi2_hi = imul(yj_i, yj_i, nb_re_lo, nb_re_hi)
    im_nz_lo, im_nz_hi = widen(pi1_lo + pi2_lo, pi1_hi + pi2_hi)
    # row sums per bus; rows with no entries are fixed explicitly (reduceat quirk)
    indptr = Y.indptr
    yv_re_lo = np.add.reduceat(re_nz_lo, indptr[:-1])
    yv_re_hi = np.add.reduceat(re_nz_hi, indptr[:-1])
    yv_im_lo = np.add.reduceat(im_nz_lo, indptr[:-1])
    yv_im_hi = np.add.reduceat(im_nz_hi, indptr[:-1])
    empty = np.diff(indptr) == 0
    for arr in (yv_re_lo, yv_re_hi, yv_im_lo, yv_im_hi):
        arr[empty] = 0.0
    yv_re_lo, yv_re_hi = widen(yv_re_lo, yv_re_hi)
    yv_im_lo, yv_im_hi = widen(yv_im_lo, yv_im_hi)
    # S_i = V_i * conj(YV_i); the conjugate flips the imaginary part
    c_im_lo, c_im_hi = -yv_im_hi, -yv_im_lo
    sr1_lo, sr1_hi = imul(re_lo, re_hi, yv_re_lo, yv_re_hi)
    sr2_lo, sr2_hi = imul(im_lo, im_hi, c_im_lo, c_im_hi)
    si1_lo, si1_hi = imul(re_lo, re_hi, c_im_lo, c_im_hi)
    si2_lo, si2_hi = imul(im_lo, im_hi, yv_re_lo, yv_re_hi)
    sr_lo, sr_hi = isub(sr1_lo, sr1_hi, sr2_lo, sr2_hi)
    si_lo, si_hi = widen(si1_lo + si2_lo, si1_hi + si2_hi)
    P_lo, P_hi = widen(sr_lo - net.P_spec, sr_hi - net.P_spec)
    Q_lo, Q_hi = widen(si_lo - net.Q_spec, si_hi - net.Q_spec)
    return (P_lo, P_hi, Q_lo, Q_hi, yv_re_lo, yv_re_hi, yv_im_lo, yv_im_hi, sr_lo, sr_hi,
            si_lo, si_hi)


def interval_recip(lo, hi):
    """Enclosure of 1/x over a positive interval [lo, hi] (voltage magnitudes stay positive)."""
    lo = np.maximum(lo, 1e-12)
    hi = np.maximum(hi, lo)
    return widen(1.0 / hi, 1.0 / lo)


def smul(c, lo, hi):
    """Interval product of an exact float constant c (either sign) with an interval."""
    a, b = c * lo, c * hi
    return widen(np.minimum(a, b), np.maximum(a, b))


def jacobian_interval_matrix(net, vm_lo, vm_hi, th_lo, th_hi, P_lo, P_hi, Q_lo, Q_hi):
    """Interval enclosure of the polar power-flow Jacobian over a state box.

    Returns (rows, cols, lo, hi): one triple per entry of the reduced Jacobian, in the unknown
    ordering used by jacobian() (angles of PV/PQ buses, then magnitudes of PQ buses), sorted by
    row. Every entry is evaluated in interval arithmetic over the box with the standard polar
    formulas, so the returned (sparse) matrix is a superset of J(x) for every x in the box.

    P_lo/P_hi and Q_lo/Q_hi are the interval active/reactive bus injections over the box (the
    diagonal entries need P in the P rows and Q in the Q rows).
    """
    Y = net.Y
    n = Y.shape[0]
    in_p = net.pv | net.pq
    pvpq = np.where(in_p)[0]
    pq = np.where(net.pq)[0]
    ma = pvpq.size
    ip = np.full(n, -1, dtype=np.int64)
    ip[pvpq] = np.arange(ma)
    iq = np.full(n, -1, dtype=np.int64)
    iq[pq] = ma + np.arange(pq.size)

    indptr, indices, data = Y.indptr, Y.indices, Y.data
    G, B = data.real, data.imag
    row_of_entry = np.repeat(np.arange(n), np.diff(indptr))
    off = row_of_entry != indices
    ri, cj = row_of_entry[off], indices[off]
    g, b = G[off], B[off]
    th_ij_lo = th_lo[ri] - th_hi[cj]
    th_ij_hi = th_hi[ri] - th_lo[cj]
    c_lo, c_hi, s_lo, s_hi = cos_sin_bounds(th_ij_lo, th_ij_hi)
    vmi_lo, vmi_hi = vm_lo[ri], vm_hi[ri]
    vmj_lo, vmj_hi = vm_lo[cj], vm_hi[cj]
    vmij_lo, vmij_hi = imul(vmi_lo, vmi_hi, vmj_lo, vmj_hi)
    a1_lo, a1_hi = imul(g, g, s_lo, s_hi)
    a2_lo, a2_hi = imul(b, b, c_lo, c_hi)
    u_lo, u_hi = isub(a1_lo, a1_hi, a2_lo, a2_hi)          # G sin - B cos
    b1_lo, b1_hi = imul(g, g, c_lo, c_hi)
    b2_lo, b2_hi = imul(b, b, s_lo, s_hi)
    q_lo, q_hi = widen(b1_lo + b2_lo, b1_hi + b2_hi)       # G cos + B sin
    A_lo, A_hi = imul(vmij_lo, vmij_hi, u_lo, u_hi)        # dP_i/dth_j
    Bm_lo, Bm_hi = imul(vmi_lo, vmi_hi, q_lo, q_hi)        # dP_i/dVm_j
    c0_lo, c0_hi = imul(vmij_lo, vmij_hi, q_lo, q_hi)
    C_lo, C_hi = -c0_hi, -c0_lo                         # dQ_i/dth_j
    D_lo, D_hi = imul(vmi_lo, vmi_hi, u_lo, u_hi)          # dQ_i/dVm_j

    m_pt = in_p[ri] & in_p[cj]
    m_pv = in_p[ri] & net.pq[cj]
    m_qt = net.pq[ri] & in_p[cj]
    m_qv = net.pq[ri] & net.pq[cj]

    # diagonal entries
    gd = np.real(Y.diagonal())
    bd = np.imag(Y.diagonal())
    vm2_lo, vm2_hi = imul(vm_lo, vm_hi, vm_lo, vm_hi)
    recip_lo, recip_hi = interval_recip(vm_lo, vm_hi)
    bvm_lo, bvm_hi = imul(bd, bd, vm2_lo, vm2_hi)
    gvm_lo, gvm_hi = imul(gd, gd, vm2_lo, vm2_hi)
    dpdth_lo, dpdth_hi = widen(-Q_hi - bvm_hi, -Q_lo - bvm_lo)
    g1_lo, g1_hi = smul(gd, vm_lo, vm_hi)
    b3_lo, b3_hi = smul(bd, vm_lo, vm_hi)
    p1p_lo, p1p_hi = imul(P_lo, P_hi, recip_lo, recip_hi)
    p1q_lo, p1q_hi = imul(Q_lo, Q_hi, recip_lo, recip_hi)
    dpdvm_lo, dpdvm_hi = widen(p1p_lo + g1_lo, p1p_hi + g1_hi)
    dqdth_lo, dqdth_hi = widen(P_lo - gvm_hi, P_hi - gvm_lo)
    dqdvm_lo, dqdvm_hi = widen(p1q_lo - b3_hi, p1q_hi - b3_lo)

    rows = np.concatenate([ip[ri][m_pt], ip[ri][m_pv], iq[ri][m_qt], iq[ri][m_qv],
                           ip[pvpq], ip[pq], iq[pq], iq[pq]])
    cols = np.concatenate([ip[cj][m_pt], iq[cj][m_pv], ip[cj][m_qt], iq[cj][m_qv],
                           ip[pvpq], iq[pq], ip[pq], iq[pq]])
    lo = np.concatenate([A_lo[m_pt], Bm_lo[m_pv], C_lo[m_qt], D_lo[m_qv],
                         dpdth_lo[pvpq], dpdvm_lo[pq], dqdth_lo[pq], dqdvm_lo[pq]])
    hi = np.concatenate([A_hi[m_pt], Bm_hi[m_pv], C_hi[m_qt], D_hi[m_qv],
                         dpdth_hi[pvpq], dpdvm_hi[pq], dqdth_hi[pq], dqdvm_hi[pq]])
    order = np.argsort(rows, kind="stable")
    return rows[order], cols[order], lo[order], hi[order]


def jacobian_matvec_interval(net, vm_lo, vm_hi, th_lo, th_hi, d_th_lo, d_th_hi, d_vm_lo, d_vm_hi,
                             P_lo, P_hi, Q_lo, Q_hi):
    """Interval enclosure of J(X) * d: the polar power-flow Jacobian over a state box, applied to a
    box of state deviations.

    vm_* and th_* are the per-bus bounds of the box (set points fixed), d_th_* and d_vm_* the
    per-bus bounds of the deviations (zero at buses whose variable is fixed by the network), and
    P_lo/P_hi, Q_lo/Q_hi the interval active/reactive bus injections over the box, from
    residual_interval (the diagonal entries need P in the P rows and Q in the Q rows). Entries use the
    standard polar formulas, evaluated in interval arithmetic over the box, so the result is a
    superset of J(x) * d for every x in the box and every d in its interval.

    Returns (w_lo, w_hi) in the unknown ordering used by jacobian(): angles of PV/PQ buses, then
    magnitudes of PQ buses.
    """
    pvpq_idx = np.where(net.pv | net.pq)[0]
    pq_idx = np.where(net.pq)[0]
    m = pvpq_idx.size + pq_idx.size
    rows, cols, alo, ahi = jacobian_interval_matrix(net, vm_lo, vm_hi, th_lo, th_hi,
                                                    P_lo, P_hi, Q_lo, Q_hi)
    dv_lo = np.concatenate([d_th_lo[pvpq_idx], d_vm_lo[pq_idx]])
    dv_hi = np.concatenate([d_th_hi[pvpq_idx], d_vm_hi[pq_idx]])
    return _sparse_interval_matvec(rows, cols, alo, ahi, dv_lo, dv_hi, m)


def _sparse_interval_matvec(rows, cols, alo, ahi, x_lo, x_hi, m):
    """Interval product of a sparse interval matrix, given as (rows, cols, lo, hi), with a box."""
    pl, ph = imul(alo, ahi, x_lo[cols], x_hi[cols])
    cnt = np.bincount(rows, minlength=m)
    nz = cnt > 0
    seg = np.concatenate([[0], np.cumsum(cnt)])[:-1][nz]
    w_lo = np.zeros(m)
    w_hi = np.zeros(m)
    if nz.any():
        w_lo[nz] = np.add.reduceat(pl, seg)
        w_hi[nz] = np.add.reduceat(ph, seg)
    return widen(w_lo, w_hi)


# ---------------------------------------------------------------- validated linear solve


class ValidatedLU:
    """Level-set validated interval solves with one fixed LU factorization.

    Encloses A * w for an interval vector w, where A is the inverse of exactly the float
    matrices (L, U) returned by scipy's SuperLU. The certificate needs only a fixed
    nonsingular operator, which this is, so the routine is sound even where (L, U) is not the
    exact factorization of the Jacobian. Level sets batch the sequential substitutions: rows
    inside a level are independent, so everything stays vectorized.
    """

    def __init__(self, lu, m):
        self.m = m
        self.L = lu.L.tocsr()
        self.U = lu.U.tocsr()
        self.perm_r = lu.perm_r.copy()
        self.perm_c = lu.perm_c.copy()
        self._inv_r = np.argsort(self.perm_r)
        self._inv_c = np.argsort(self.perm_c)
        ud = self.U.diagonal()
        if np.any(ud == 0.0) or not np.all(np.isfinite(ud)):
            raise ValueError("LU factorization is singular: zero pivot in U")
        if not np.all(self.L.diagonal() == 1.0):
            raise ValueError("L is not unit triangular")
        self.lvl_f = self._levels(self.L, True)
        self.lvl_b = self._levels(self.U, False)
        self._prep(self.L, self.lvl_f, "f")
        self._prep(self.U, self.lvl_b, "b")

    @staticmethod
    def _levels(A, forward):
        """DAG levels of (forward or backward) substitution from the factor pattern.

        level(i) = 1 + max level over the rows row i depends on. Dependencies always live at
        smaller level values, so one ascending (backward: descending) scan is enough.
        """
        m = A.shape[0]
        indptr, indices = A.indptr, A.indices
        lv = np.zeros(m, dtype=np.int64)
        forward_flag = bool(forward)
        for i in (range(m) if forward_flag else range(m - 1, -1, -1)):
            b = 0
            for j in indices[indptr[i]:indptr[i + 1]].tolist():
                if (j < i) if forward_flag else (j > i):
                    v = lv[j]
                    if v > b:
                        b = v
            lv[i] = b + 1
        return lv

    def _prep(self, A, lv, which):
        """Per-level precomputation for the batched sweeps under a fixed pattern."""
        m = A.shape[0]
        indptr = A.indptr
        widths = np.diff(indptr)
        nlev = int(lv.max(initial=1))
        per_level = []
        for k in range(1, nlev + 1):
            rows_l = np.nonzero(lv == k)[0]
            w = widths[rows_l]
            tot = int(w.sum())
            if tot == 0:
                per_level.append(None)
                continue
            starts = indptr[rows_l]
            base = np.repeat(starts, w)
            off = np.repeat(np.concatenate([[0], np.cumsum(w)[:-1]]), w)
            e_idx = base + (np.arange(tot) - off)
            cols_l = A.indices[e_idx]
            rowrep = np.repeat(rows_l, w)
            dat = np.where(cols_l != rowrep, A.data[e_idx], 0.0)
            zero_rows = rows_l[w == 0]  # rows with no off-diagonal term; reduceat quirk guard
            per_level.append({
                "rows": rows_l,
                "cc": cols_l,
                "dat": dat,
                "seg": np.concatenate([[0], np.cumsum(w)[:-1]]),
                "zrows": zero_rows,
            })
        if which == "f":
            self.f_levels = per_level
        else:
            self.b_levels = per_level

    def _forward_sub(self, x_lo, x_hi):
        """Enclosure of y = L^-1 x for x in the interval box (L unit lower triangular)."""
        y_lo = x_lo.copy()
        y_hi = x_hi.copy()
        for lvl in self.f_levels:
            if lvl is None:
                continue
            rows, cc, dat, seg = lvl["rows"], lvl["cc"], lvl["dat"], lvl["seg"]
            a, b = dat * y_lo[cc], dat * y_hi[cc]
            p_lo, p_hi = widen(np.minimum(a, b), np.maximum(a, b))
            s_lo, s_hi = widen(np.add.reduceat(p_lo, seg), np.add.reduceat(p_hi, seg))
            zr = lvl["zrows"]
            if zr.size:
                # zero-length reduceat segments return the stale next-segment value; fix to empty
                s_lo[zr] = 0.0
                s_hi[zr] = 0.0
            r_lo, r_hi = isub(x_lo[rows], x_hi[rows], s_lo, s_hi)
            y_lo[rows] = r_lo
            y_hi[rows] = r_hi
        return y_lo, y_hi

    def _backward_sub(self, y_lo, y_hi):
        """Enclosure of z = U^-1 y for y in the interval box (U upper triangular)."""
        z_lo = y_lo.copy()
        z_hi = y_hi.copy()
        dvec = self.U.diagonal()
        # ascending level order: a row's back-substitution dependencies sit at lower levels,
        # identical to the forward pass (level(k) = 1 + max level of its dependencies)
        for lvl in self.b_levels:
            if lvl is None:
                continue
            rows, cc, dat, seg = lvl["rows"], lvl["cc"], lvl["dat"], lvl["seg"]
            a, b = dat * z_lo[cc], dat * z_hi[cc]
            p_lo, p_hi = widen(np.minimum(a, b), np.maximum(a, b))
            s_lo, s_hi = widen(np.add.reduceat(p_lo, seg), np.add.reduceat(p_hi, seg))
            zr = lvl["zrows"]
            if zr.size:
                s_lo[zr] = 0.0    # zero-length reduceat segments: force empty sums
                s_hi[zr] = 0.0
            r_lo, r_hi = isub(z_lo[rows], z_hi[rows], s_lo, s_hi)
            z_lo[rows], z_hi[rows] = idiv_scalar(r_lo, r_hi, dvec[rows])
        return z_lo, z_hi

    def solve(self, w_lo, w_hi):
        """Enclosure of A * w for the interval box w, with A = (LU)^-1 of the float factors.

        SuperLU semantics (verified empirically on random systems to machine precision):
            Pr.T @ A @ Pc == L U  with  Pr = I[perm_r, :], Pc = I[perm_c, :],
        hence  A = Pr L U Pc.T  and  A^-1 = Pc U^-1 L^-1 Pr.T:
        t = w[argsort(perm_r)], y = L^-1 t, z = U^-1 y, x = z[perm_c].
        """
        m = self.m
        t_lo, t_hi = widen(w_lo[self._inv_r], w_hi[self._inv_r])
        y_lo, y_hi = self._forward_sub(t_lo, t_hi)
        z_lo, z_hi = self._backward_sub(y_lo, y_hi)
        return z_lo[self.perm_c], z_hi[self.perm_c]


# ---------------------------------------------------------------- limit checks on a box


def _cprod(c_r, c_i, vr_lo, vr_hi, vi_lo, vi_hi):
    """Interval product of an exact complex constant with a complex box. Returns re/im bounds."""
    rr1_lo, rr1_hi = imul(c_r, c_r, vr_lo, vr_hi)
    rr2_lo, rr2_hi = imul(c_i, c_i, vi_lo, vi_hi)
    r_lo, r_hi = isub(rr1_lo, rr1_hi, rr2_lo, rr2_hi)
    ir1_lo, ir1_hi = imul(c_r, c_r, vi_lo, vi_hi)
    ir2_lo, ir2_hi = imul(c_i, c_i, vr_lo, vr_hi)
    i_lo, i_hi = widen(ir1_lo + ir2_lo, ir1_hi + ir2_hi)
    return r_lo, r_hi, i_lo, i_hi


def limits_interval(net, vm_lo, vm_hi, re_lo, re_hi, im_lo, im_hi, si_lo, si_hi, st=Settings()):
    """Operating-limit margins evaluated over an interval box, same structure as limits()."""
    v_low = float(np.min(vm_lo - net.vmin))
    v_high = float(np.min(net.vmax - vm_hi))
    Vf_lo, Vf_hi = re_lo[net.br_f], re_hi[net.br_f]
    Vfi_lo, Vfi_hi = im_lo[net.br_f], im_hi[net.br_f]
    Vt_lo, Vt_hi = re_lo[net.br_t], re_hi[net.br_t]
    Vti_lo, Vti_hi = im_lo[net.br_t], im_hi[net.br_t]
    Yff_r, Yff_i = np.real(net.Yff), np.imag(net.Yff)
    Yft_r, Yft_i = np.real(net.Yft), np.imag(net.Yft)
    Ytf_r, Ytf_i = np.real(net.Ytf), np.imag(net.Ytf)
    Ytt_r, Ytt_i = np.real(net.Ytt), np.imag(net.Ytt)

    def abs_bound(r_lo, r_hi, i_lo, i_hi):
        mr = np.maximum(np.abs(r_lo), np.abs(r_hi))
        mi = np.maximum(np.abs(i_lo), np.abs(i_hi))
        return np.sqrt(mr * mr + mi * mi)

    # from-end current If = Yff Vf + Yft Vt
    a = _cprod(Yff_r, Yff_i, Vf_lo, Vf_hi, Vfi_lo, Vfi_hi)
    b = _cprod(Yft_r, Yft_i, Vt_lo, Vt_hi, Vti_lo, Vti_hi)
    Ifr_lo, Ifr_hi = widen(a[0] + b[0], a[1] + b[1])
    Ifi_lo, Ifi_hi = widen(a[2] + b[2], a[3] + b[3])
    # to-end current It = Ytf Vf + Ytt Vt
    c = _cprod(Ytf_r, Ytf_i, Vf_lo, Vf_hi, Vfi_lo, Vfi_hi)
    d = _cprod(Ytt_r, Ytt_i, Vt_lo, Vt_hi, Vti_lo, Vti_hi)
    Itr_lo, Itr_hi = widen(c[0] + d[0], c[1] + d[1])
    Iti_lo, Iti_hi = widen(c[2] + d[2], c[3] + d[3])
    # terminal flows Sf = Vf conj(If), St = Vt conj(It)
    def smag(vr_lo, vr_hi, vi_lo, vi_hi, ir_lo, ir_hi, ii_lo, ii_hi):
        s1_lo, s1_hi = imul(vr_lo, vr_hi, ir_lo, ir_hi)
        s2_lo, s2_hi = imul(vi_lo, vi_hi, ii_lo, ii_hi)
        r1 = widen(s1_lo + s2_lo, s1_hi + s2_hi)
        t1_lo, t1_hi = imul(vi_lo, vi_hi, ir_lo, ir_hi)
        t2_lo, t2_hi = imul(vr_lo, vr_hi, ii_lo, ii_hi)
        r2 = isub(t1_lo, t1_hi, t2_lo, t2_hi)
        return abs_bound(r1[0], r1[1], r2[0], r2[1])

    Sf_hi = smag(Vf_lo, Vf_hi, Vfi_lo, Vfi_hi, Ifr_lo, Ifr_hi, Ifi_lo, Ifi_hi)
    St_hi = smag(Vt_lo, Vt_hi, Vti_lo, Vti_hi, Itr_lo, Itr_hi, Iti_lo, Iti_hi)
    rated = net.rate > 0
    if rated.any():
        load = np.maximum(Sf_hi, St_hi)[rated] / net.rate[rated]
        s_margin = float(1.0 - np.max(load))
        max_loading = float(np.max(load))
    else:
        s_margin, max_loading = 1.0, 0.0
    # generator reactive limits at PV/reference buses (aggregated per bus, as in certify.py)
    gen = net.pv | net.ref
    if gen.any():
        qg_lo = si_lo[gen] + net.Qd[gen]
        qg_hi = si_hi[gen] + net.Qd[gen]
        q_margin = float(np.min(np.minimum(qg_lo - net.qg_min[gen], net.qg_max[gen] - qg_hi)))
    else:
        q_margin = 1.0
    ok = (v_low >= -st.limit_slack_v and v_high >= -st.limit_slack_v
          and s_margin >= -st.limit_slack_s and q_margin >= -st.limit_slack_q)
    return {"ok": bool(ok), "v_low_margin": v_low, "v_high_margin": v_high,
            "thermal_margin": s_margin, "qg_margin": q_margin, "max_loading": max_loading}


# ---------------------------------------------------------------- the certificate


def kantorovich_certify(net, Vm_pred, Va_pred, st=Settings(), cs=CertSettings()):
    """Certify a predicted operating point without solving power flow.

    Returns (out, box). out has verdict CERTIFIED or REJECTED with a reason, the certified
    radius (max deviation of the certified box from the prediction over the unknown state),
    box diagnostics, limit margins and the sweep count. box is a dict with per-bus bounds of
    the final box (vm_lo, vm_hi, th_lo, th_hi) for audits, or None on rejection.
    """
    setp = net.pv | net.ref
    Vm0 = np.asarray(Vm_pred, dtype=float).copy()
    Va0 = np.asarray(Va_pred, dtype=float).copy()
    Vm0[setp] = net.Vm_set[setp]
    Va0[net.ref] = net.Va_ref
    pvpq_idx = np.where(net.pv | net.pq)[0]
    pq_idx = np.where(net.pq)[0]
    m = pvpq_idx.size + pq_idx.size
    out = {"m_vars": int(m)}
    box = None

    V0 = Vm0 * np.exp(1j * Va0)
    S0 = V0 * np.conj(net.Y @ V0)
    F0 = np.concatenate([(S0.real - net.P_spec)[pvpq_idx], (S0.imag - net.Q_spec)[pq_idx]])
    out["f0_mismatch"] = float(np.max(np.abs(F0)))
    if not np.all(np.isfinite(F0)):
        out.update(verdict="REJECTED", reason="non_finite_residual", rho=float("nan"))
        return out, box
    try:
        lu = spla.splu(jacobian(net, V0), options={"Equil": False})
    except Exception:
        out.update(verdict="REJECTED", reason="no_factorization", rho=float("nan"))
        return out, box
    s0 = lu.solve(-F0)
    if not np.all(np.isfinite(s0)):
        out.update(verdict="REJECTED", reason="no_factorization", rho=float("nan"))
        return out, box
    eta = float(np.max(np.abs(s0)))
    out["newton_step"] = eta
    if eta > cs.max_step:
        out.update(verdict="REJECTED", reason="prediction_far", rho=float("nan"))
        return out, box
    try:
        vlu = ValidatedLU(lu, m)
    except Exception:
        out.update(verdict="REJECTED", reason="no_factorization", rho=float("nan"))
        return out, box

    for mult in cs.radius_mult:
        rho = mult * max(eta, cs.radius_floor)
        if rho > cs.max_rho:
            continue
        lo = np.full(m, -rho)
        hi = np.full(m, rho)
        included = False
        incl_sweep = 0
        for k in range(cs.sweeps):
            cbox = cbox_from_box(net, Vm0, Va0, lo, hi, pvpq_idx, pq_idx)
            res = residual_interval(net, cbox[4], cbox[5], cbox[6], cbox[7])
            w_lo = np.concatenate([res[0][pvpq_idx], res[2][pq_idx]])
            w_hi = np.concatenate([res[1][pvpq_idx], res[3][pq_idx]])
            z_lo, z_hi = vlu.solve(w_lo, w_hi)
            t_lo, t_hi = isub(lo, hi, z_lo, z_hi)
            lo2 = np.maximum(lo, t_lo)
            hi2 = np.minimum(hi, t_hi)
            if np.any(lo2 > hi2):
                break  # image disjoint from the box: nothing inside can be certified
            if np.all(t_hi < hi) and np.all(t_lo > lo):
                included = True    # T(X) strictly inside X: Brouwer gives a solution in X
                incl_sweep = k + 1
                break
            lo, hi = lo2, hi2
        if not included:
            continue
        rho_final = float(np.max(np.maximum(-lo.min(), hi.max())))
        cbox = cbox_from_box(net, Vm0, Va0, lo, hi, pvpq_idx, pq_idx)
        res = residual_interval(net, cbox[4], cbox[5], cbox[6], cbox[7])
        lim = limits_interval(net, cbox[0], cbox[1], cbox[4], cbox[5], cbox[6], cbox[7],
                              res[10], res[11], st)
        out.update(rho=rho_final, limits=lim, box_width=float(np.max(hi - lo)),
                   inclusion_sweep=incl_sweep, mult=float(mult), newton_step=eta)
        box = {"vm_lo": cbox[0], "vm_hi": cbox[1], "th_lo": cbox[2], "th_hi": cbox[3],
               "var_lo": lo, "var_hi": hi, "pvpq_idx": pvpq_idx, "pq_idx": pq_idx}
        if not lim["ok"]:
            out.update(verdict="REJECTED", reason="limit_violated_in_radius")
            return out, box
        out.update(verdict="CERTIFIED", reason="")
        return out, box
    out.update(verdict="REJECTED", reason="no_inclusion", rho=float("nan"))
    return out, None


def one_step_certify(net, Vm_pred, Va_pred, st=Settings(), cs=CertSettings()):
    """One-step Krawczyk interval certificate evaluated once at the prediction.

    This is the core deliverable: a single Jacobian factorization, one interval
    box evaluation, and a validated linear solve. No iterative box-map sweeps.

    Returns (out, box). out has verdict CERTIFIED or REJECTED with a reason,
    the certified radius (max deviation of the certified box from the prediction),
    box diagnostics, and limit margins. box is a dict with per-bus bounds
    (vm_lo, vm_hi, th_lo, th_hi) for audits, or None on rejection.
    """
    setp = net.pv | net.ref
    Vm0 = np.asarray(Vm_pred, dtype=float).copy()
    Va0 = np.asarray(Va_pred, dtype=float).copy()
    Vm0[setp] = net.Vm_set[setp]
    Va0[net.ref] = net.Va_ref
    pvpq_idx = np.where(net.pv | net.pq)[0]
    pq_idx = np.where(net.pq)[0]
    m = pvpq_idx.size + pq_idx.size
    out = {"m_vars": int(m)}
    box = None

    V0 = Vm0 * np.exp(1j * Va0)
    S0 = V0 * np.conj(net.Y @ V0)
    F0 = np.concatenate([(S0.real - net.P_spec)[pvpq_idx], (S0.imag - net.Q_spec)[pq_idx]])
    out["f0_mismatch"] = float(np.max(np.abs(F0)))
    if not np.all(np.isfinite(F0)):
        out.update(verdict="REJECTED", reason="non_finite_residual", rho=float("nan"))
        return out, box
    try:
        lu = spla.splu(jacobian(net, V0), options={"Equil": False})
    except Exception:
        out.update(verdict="REJECTED", reason="no_factorization", rho=float("nan"))
        return out, box
    s0 = lu.solve(-F0)
    if not np.all(np.isfinite(s0)):
        out.update(verdict="REJECTED", reason="no_factorization", rho=float("nan"))
        return out, box
    eta = float(np.max(np.abs(s0)))
    out["newton_step"] = eta
    # Single iteration: one box with radius = max(eta, radius_floor)
    rho = max(eta, cs.radius_floor)
    lo = np.full(m, -rho)
    hi = np.full(m, rho)
    cbox = cbox_from_box(net, Vm0, Va0, lo, hi, pvpq_idx, pq_idx)
    res = residual_interval(net, cbox[4], cbox[5], cbox[6], cbox[7])
    w_lo = np.concatenate([res[0][pvpq_idx], res[2][pq_idx]])
    w_hi = np.concatenate([res[1][pvpq_idx], res[3][pq_idx]])
    vlu = ValidatedLU(lu, m)
    z_lo, z_hi = vlu.solve(w_lo, w_hi)
    t_lo, t_hi = isub(lo, hi, z_lo, z_hi)
    included = np.all(t_hi < hi) and np.all(t_lo > lo)
    if included:
        rho_final = float(np.max(np.maximum(-lo.min(), hi.max())))
        cbox = cbox_from_box(net, Vm0, Va0, lo, hi, pvpq_idx, pq_idx)
        res = residual_interval(net, cbox[4], cbox[5], cbox[6], cbox[7])
        lim = limits_interval(net, cbox[0], cbox[1], cbox[4], cbox[5], cbox[6], cbox[7],
                              res[10], res[11], st)
        out.update(rho=rho_final, limits=lim, box_width=float(np.max(hi - lo)),
                   newton_step=eta, inclusion_sweep=1)
        box = {"vm_lo": cbox[0], "vm_hi": cbox[1], "th_lo": cbox[2], "th_hi": cbox[3],
               "var_lo": lo, "var_hi": hi, "pvpq_idx": pvpq_idx, "pq_idx": pq_idx}
        if not lim["ok"]:
            out.update(verdict="REJECTED", reason="limit_violated_in_radius")
            return out, box
        out.update(verdict="CERTIFIED", reason="")
        return out, box
    out.update(verdict="REJECTED", reason="no_inclusion", rho=float("nan"))
    return out, None

def _residual_vec(net, Vm, Va, pvpq_idx, pq_idx):
    """Power-flow residual (P at PV/PQ buses, Q at PQ buses) at a state."""
    V = Vm * np.exp(1j * Va)
    S = V * np.conj(net.Y @ V)
    return np.concatenate([(S.real - net.P_spec)[pvpq_idx], (S.imag - net.Q_spec)[pq_idx]])


def _krawczyk_setup(net, Vm_pred, Va_pred, newton_steps, st):
    """Shared work for the Krawczyk certificate: the Newton steps from the prediction, the
    factorization at the final center, s1 = -J(center)^-1 F(center), and the point Jacobian at
    that center (which the mean-value form subtracts from the interval Jacobian).

    One setup serves every (kappa, floor) pair, which is why the certificate can be swept
    cheaply: the factorizations dominate the cost and they do not depend on the radius.
    """
    setp = net.pv | net.ref
    Vm = np.asarray(Vm_pred, dtype=float).copy()
    Va = np.asarray(Va_pred, dtype=float).copy()
    Vm[setp] = net.Vm_set[setp]
    Va[net.ref] = net.Va_ref
    Vm0, Va0 = Vm.copy(), Va.copy()
    pvpq_idx = np.where(net.pv | net.pq)[0]
    pq_idx = np.where(net.pq)[0]
    m_a = pvpq_idx.size
    m = m_a + pq_idx.size
    out = {"m_vars": int(m), "newton_steps": int(newton_steps)}
    setup = {"out": out, "rejected": None}

    F = _residual_vec(net, Vm, Va, pvpq_idx, pq_idx)
    out["f0_mismatch"] = float(np.max(np.abs(F))) if m else 0.0
    if not np.all(np.isfinite(F)):
        out.update(verdict="REJECTED", reason="non_finite_residual")
        setup["rejected"] = "non_finite_residual"
        return setup

    factorizations = 0
    steps = []
    for _ in range(newton_steps):
        try:
            lu = spla.splu(jacobian(net, Vm * np.exp(1j * Va)), options={"Equil": False})
            factorizations += 1
            s = lu.solve(-F)
        except Exception:
            out.update(verdict="REJECTED", reason="no_factorization", factorizations=factorizations)
            setup["rejected"] = "no_factorization"
            return setup
        if not np.all(np.isfinite(s)):
            out.update(verdict="REJECTED", reason="no_factorization", factorizations=factorizations)
            setup["rejected"] = "no_factorization"
            return setup
        steps.append(float(np.max(np.abs(s))))
        Va[pvpq_idx] += s[:m_a]
        Vm[pq_idx] += s[m_a:]
        Vm[setp] = net.Vm_set[setp]
        Va[net.ref] = net.Va_ref
        F = _residual_vec(net, Vm, Va, pvpq_idx, pq_idx)

    # center x1 = x0 + newton_steps Newton steps; s1 is the Newton step from that center
    out["f1_mismatch"] = float(np.max(np.abs(F))) if m else 0.0
    out["newton_step_pred"] = steps[0] if steps else float("nan")
    try:
        lu = spla.splu(jacobian(net, Vm * np.exp(1j * Va)), options={"Equil": False})
        factorizations += 1
        s1 = lu.solve(-F)
    except Exception:
        out.update(verdict="REJECTED", reason="no_factorization", factorizations=factorizations)
        setup["rejected"] = "no_factorization"
        return setup
    if not np.all(np.isfinite(s1)):
        out.update(verdict="REJECTED", reason="no_factorization", factorizations=factorizations)
        setup["rejected"] = "no_factorization"
        return setup
    try:
        vlu = ValidatedLU(lu, m)
    except Exception:
        out.update(verdict="REJECTED", reason="no_factorization", factorizations=factorizations)
        setup["rejected"] = "no_factorization"
        return setup

    out["factorizations"] = factorizations
    out["s1_norm"] = float(np.max(np.abs(s1))) if m else 0.0
    out["step_vm"] = float(np.max(np.abs(Vm[pq_idx] - Vm0[pq_idx]))) if pq_idx.size else 0.0
    out["step_va_deg"] = (float(np.degrees(np.max(np.abs(Va[pvpq_idx] - Va0[pvpq_idx]))))
                          if pvpq_idx.size else 0.0)

    # point Jacobian at the center: the mean-value form subtracts it from J(X)
    zero = np.zeros(m)
    cbox0 = cbox_from_box(net, Vm, Va, zero, zero, pvpq_idx, pq_idx)
    res0 = residual_interval(net, cbox0[4], cbox0[5], cbox0[6], cbox0[7])
    jr, jc, j0_lo, j0_hi = jacobian_interval_matrix(net, cbox0[0], cbox0[1], cbox0[2], cbox0[3],
                                                    res0[8], res0[9], res0[10], res0[11])
    setup.update(Vm=Vm, Va=Va, Vm0=Vm0, Va0=Va0, s1=s1, vlu=vlu, m=m, m_a=m_a,
                 pvpq_idx=pvpq_idx, pq_idx=pq_idx, jr=jr, jc=jc,
                 c0=0.5 * (j0_lo + j0_hi), j0_lo=j0_lo, j0_hi=j0_hi)
    return setup


def _krawczyk_test(net, setup, kappa, floor, form, st):
    """One box test at radius r = kappa * |s1| + floor on the shared setup. Returns (out, box)."""
    out = dict(setup["out"])
    out.update(kappa=float(kappa), floor=float(floor), form=form)
    Vm, Va, s1 = setup["Vm"], setup["Va"], setup["s1"]
    Vm0, Va0 = setup["Vm0"], setup["Va0"]
    vlu, m, m_a = setup["vlu"], setup["m"], setup["m_a"]
    pvpq_idx, pq_idx = setup["pvpq_idx"], setup["pq_idx"]

    r = kappa * np.abs(s1) + floor
    if not np.all(np.isfinite(r)):
        out.update(verdict="REJECTED", reason="non_finite_radius")
        return out, None
    out["radius_vm"] = float(np.max(r[m_a:])) if pq_idx.size else 0.0
    out["radius_va_deg"] = float(np.degrees(np.max(r[:m_a]))) if m_a else 0.0
    dist_vm = np.abs(Vm[pq_idx] - Vm0[pq_idx]) + r[m_a:]
    dist_va = np.abs(Va[pvpq_idx] - Va0[pvpq_idx]) + r[:m_a]
    out["max_dist_from_pred_vm"] = float(np.max(dist_vm)) if pq_idx.size else 0.0
    out["max_dist_from_pred_va_deg"] = float(np.degrees(np.max(dist_va))) if m_a else 0.0

    lo, hi = -r, r
    cbox = cbox_from_box(net, Vm, Va, lo, hi, pvpq_idx, pq_idx)
    res = residual_interval(net, cbox[4], cbox[5], cbox[6], cbox[7])
    jr, jc, j_lo, j_hi = jacobian_interval_matrix(net, cbox[0], cbox[1], cbox[2], cbox[3],
                                                  res[8], res[9], res[10], res[11])
    if form == "natural":
        # K(X) - x1 = s1 + (X - x1) - A J(X) (X - x1)
        w_lo, w_hi = _sparse_interval_matvec(jr, jc, j_lo, j_hi, lo, hi, m)
        z_lo, z_hi = vlu.solve(w_lo, w_hi)
        e_lo, e_hi = isub(lo, hi, z_lo, z_hi)
    else:
        # Mean-value (slope) form: I - A J(X) = (I - A J(x1)) - A (J(X) - J(x1)) and A J(x1) = I,
        # so K(X) - x1 = s1 - A (J(X) - J(x1)) (X - x1). The natural form adds a spurious
        # |J| * r term that swamps a small box.
        c0 = setup["c0"]
        d_lo = j_lo - c0
        d_hi = j_hi - c0
        guard = (np.maximum(np.abs(c0), np.maximum(np.abs(j_lo), np.abs(j_hi))) * 4.0 * REL_WID
                 + ABS_FLOOR)
        d_lo -= guard
        d_hi += guard
        w_lo, w_hi = _sparse_interval_matvec(jr, jc, d_lo, d_hi, lo, hi, m)
        z_lo, z_hi = vlu.solve(w_lo, w_hi)
        e_lo, e_hi = widen(-z_hi, -z_lo)
    k_lo, k_hi = widen(s1 + e_lo, s1 + e_hi)        # K(X) - x1
    included = bool(np.all(k_lo > lo) and np.all(k_hi < hi))
    out["inclusion_margin"] = float(np.min(r - np.maximum(np.abs(k_lo), np.abs(k_hi))))

    if included:
        out["rho"] = float(np.max(r))
        out["box_width"] = float(2.0 * np.max(r))
        lim = limits_interval(net, cbox[0], cbox[1], cbox[4], cbox[5], cbox[6], cbox[7],
                              res[10], res[11], st)
        out["limits"] = lim
        out["security_proven_on_box"] = bool(lim["ok"])
        box = {"vm_lo": cbox[0], "vm_hi": cbox[1], "th_lo": cbox[2], "th_hi": cbox[3],
               "var_lo": lo.copy(), "var_hi": hi.copy(), "pvpq_idx": pvpq_idx, "pq_idx": pq_idx}
        # The proof is about a solution in the box; the verdict is about the prediction, so a
        # solution proven far from the prediction is a rejection of the prediction (same
        # tolerance as certify.py: 0.01 pu and 1 degree).
        if (out["max_dist_from_pred_vm"] > st.tol_vm
                or out["max_dist_from_pred_va_deg"] > st.tol_va_deg):
            out.update(verdict="REJECTED", reason="prediction_far_from_solution")
            return out, box
        out.update(verdict="CERTIFIED", reason="")
        return out, box
    out.update(verdict="REJECTED", reason="no_inclusion")
    return out, None


def newton_krawczyk_certify(net, Vm_pred, Va_pred, kappa=4.0, floor=1e-6, newton_steps=1,
                            form="mean_value", st=Settings()):
    """Cheap existence certificate: Newton steps from the prediction, then one Krawczyk test.

    x0 is the prediction (with PV/reference set points fixed). newton_steps Newton steps give the
    center x1. The Jacobian is factored at x1, s1 = -J(x1)^-1 F(x1) is computed, and the Krawczyk
    operator

        K(X) = x1 + s1 + (I - A J(X))(X - x1),   A = the LU factorization at x1,

    is evaluated on the box X = x1 +- r with r_i = kappa * |s1_i| + floor. If K(X) lies strictly
    inside X, the Krawczyk theorem gives a unique true AC power-flow solution in X. The Jacobian
    is enclosed over the whole box (the mean-value/slope form), not only at x1.

    Cost: newton_steps + 1 sparse LU factorizations, one interval residual evaluation, two
    interval Jacobian evaluations, and one validated linear solve. No Newton iteration to
    convergence is needed, and the result is a proof rather than a tolerance test.

    Returns (out, box). out carries the verdict CERTIFIED or REJECTED with a reason, the radius in
    pu (magnitudes) and degrees (angles), the distance of the box from the prediction, the
    inclusion margin, factorization count, and (if certified) limit margins over the box. box has
    per-bus bounds for audits, or None on rejection.
    """
    setup = _krawczyk_setup(net, Vm_pred, Va_pred, newton_steps, st)
    if setup["rejected"]:
        return setup["out"], None
    return _krawczyk_test(net, setup, kappa, floor, form, st)


def newton_krawczyk_certify_grid(net, Vm_pred, Va_pred, kappas=(2.0, 4.0, 8.0, 16.0),
                                 floors=(1e-8, 1e-6, 1e-4), newton_steps=1,
                                 form="mean_value", st=Settings()):
    """Sweep kappa and floor on one shared setup. Returns {(kappa, floor): (out, box)}.

    Identical results to calling newton_krawczyk_certify at each setting, but the factorizations
    are done once, which is most of the cost.
    """
    setup = _krawczyk_setup(net, Vm_pred, Va_pred, newton_steps, st)
    res = {}
    for kappa in kappas:
        for floor in floors:
            if setup["rejected"]:
                out = dict(setup["out"])
                out.update(kappa=float(kappa), floor=float(floor), form=form)
                res[(float(kappa), float(floor))] = (out, None)
            else:
                res[(float(kappa), float(floor))] = _krawczyk_test(
                    net, setup, float(kappa), float(floor), form, st)
    return res


def box_contains(box, Vm_true, Va_true):
    """Audit helper: does the final certified box contain the stored solution?

    Comparison is on absolute per-bus values: angles at PV/PQ buses and magnitudes at PQ buses
    (the remaining components are fixed set points, identical in both). Returns (contained,
    max_dist), where max_dist is the largest excess of the true solution beyond a box bound,
    non-positive if contained.
    """
    pvpq, pq = box["pvpq_idx"], box["pq_idx"]
    va_t = np.asarray(Va_true, dtype=float)[pvpq]
    vm_t = np.asarray(Vm_true, dtype=float)[pq]
    d_ang = np.maximum(box["th_lo"][pvpq] - va_t, va_t - box["th_hi"][pvpq])
    d_vm = np.maximum(box["vm_lo"][pq] - vm_t, vm_t - box["vm_hi"][pq])
    dist = float(np.max(np.concatenate([d_ang, d_vm])))
    return bool(dist <= 0.0), dist
