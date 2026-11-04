"""Debug ValidatedLU step by step on a small dense-ish sparse system."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from certificate import ValidatedLU

rng = np.random.default_rng(7)
n = 40
A = sp.random(n, n, density=0.25, random_state=rng) + sp.eye(n) * 4.0
lu = spla.splu(A.tocsc(), options={"Equil": False})

# check factorization semantics
L, U, pr, pc = lu.L, lu.U, lu.perm_r, lu.perm_c
# candidate: Pr = I[pr,:], Pc = I[pc,:];  Pr A Pc == L U ?
Pr = sp.eye(n, format="csr").astype(float)[pr, :]
Pc = sp.eye(n, format="csr").astype(float)[pc, :]
print("Pr A Pc == L U:", np.allclose((Pr @ A @ Pc).toarray(), (L @ U).toarray()))
print("Pr.T A Pc.T == L U:", np.allclose((Pr.T @ A @ Pc.T).toarray(), (L @ U).toarray()))

w = rng.normal(size=n) * 0.7
ref = lu.solve(w)

t = w[pr]                     # Pr.T b under convention Pr.T b = b[pr]? test both
y_exact = sp.linalg.spsolve_triangular
# exact solves with scipy sparse triangular:
y1 = spla.spsolve(lu.L, w[pr])            # L y = w[pr]
z1 = spla.spsolve(lu.U, y1)               # U z = y
cand_gather = z1[pc]
cand_scatter = np.zeros(n); cand_scatter[pc] = z1
print("gather err:", np.max(np.abs(cand_gather - ref)))
print("scatter err:", np.max(np.abs(cand_scatter - ref)))

vlu = ValidatedLU(lu, n)
lo, hi = vlu.solve(w, w)
print("vlu vs ref rel err:", np.max(np.abs(lo - ref)) / max(np.max(np.abs(ref)), 1e-300))
print("vlu encloses ref:", bool(np.all(lo <= ref) and np.all(ref <= hi)))
