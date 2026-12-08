"""Step-by-step ValidatedLU isolation."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from certificate import ValidatedLU

rng = np.random.default_rng(7)
n = 40
A = (sp.random(n, n, density=0.25, random_state=rng) + sp.eye(n) * 4.0).tocsc()
lu = spla.splu(A, options={"Equil": False})
vlu = ValidatedLU(lu, n)

w = rng.normal(size=n) * 1.7
pr, pc = lu.perm_r, lu.perm_c
inv_r, inv_c = np.argsort(pr), np.argsort(pc)
t = w[inv_r]
y_ref = spla.spsolve_triangular(lu.L, t, lower=True, unit_diagonal=True)
y_lo, y_hi = vlu._forward_sub(t, t)
print("forward max deviation:", np.max(np.maximum(np.abs(y_lo - y_ref), np.abs(y_hi - y_ref))))
print("forward includes:", bool(np.all(y_lo <= y_ref) and np.all(y_ref <= y_hi)))

z_ref = spla.spsolve_triangular(lu.U, y_ref, lower=False)
z_lo, z_hi = vlu._backward_sub(y_ref, y_ref)
print("backward max deviation:", np.max(np.maximum(np.abs(z_lo - z_ref), np.abs(z_hi - z_ref))))
print("backward includes:", bool(np.all(z_lo <= z_ref) and np.all(z_ref <= z_hi)))
