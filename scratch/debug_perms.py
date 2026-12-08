"""Find the true SuperLU perm semantics empirically."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

rng = np.random.default_rng(7)
n = 40
A = (sp.random(n, n, density=0.25, random_state=rng) + sp.eye(n) * 4.0).tocsc()
lu = spla.splu(A, options={"Equil": False})

L, U, pr, pc = lu.L, lu.U, lu.perm_r, lu.perm_c
Ic = sp.eye(n, format="csr") * 1.0
LU = (L @ U)
target = LU.toarray()
prP = np.asarray(Ic[pr, :].todense())      # Pr  with (Pr x)_i = x[pr[i]]
pcP = np.asarray(Ic[pc, :].todense())

for name, P in (("Pr", prP), ("Pr.T", prP.T)):
    for name2, Q in (("Pc", pcP), ("Pc.T", pcP.T)):
        ok1 = np.allclose((P @ np.asarray(A.todense()) @ Q), target)
        ok2 = np.allclose((P @ np.asarray(A.todense()) @ Q).T, target)
        if ok1 or ok2:
            print(f"relation: {name} A {name2} == LU  (transpose-variant: {ok2})")

# and the solve correspondence
w = rng.normal(size=n)
ref = lu.solve(w)
y1 = spla.spsolve(lu.L, w[pr]) if False else None
z = spla.spsolve(lu.U, spla.spsolve(lu.L, w[pr]))
print("w[pr] then gather z[pc]      err:", np.max(np.abs(z[pc] - ref)))
sx = np.zeros(n); sx[pc] = z
print("w[pr] then scatter at pc     err:", np.max(np.abs(sx - ref)))
z2 = spla.spsolve(lu.U, spla.spsolve(lu.L, w[pr]) if False else z) if False else None
y3 = spla.spsolve(lu.L.T, w)   # alt: transposed-system probing not needed
# try: x such that w = A x: check numeric against A@ref:
print("A@ref - w residual:", np.max(np.abs(A @ ref - w)))
