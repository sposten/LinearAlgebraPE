"""Worked examples for Part 3 (systems, elimination, rank)."""
import numpy as np
import scipy.linalg as sla
import sympy as sp

np.set_printoptions(precision=4, suppress=True)

print("== §15 three pictures ==")
A = np.array([[1.0, 2.0], [3.0, -1.0]])
b = np.array([5.0, 1.0])
print("solution:", np.linalg.solve(A, b))
print("column check: 1*col1 + 2*col2 =", 1 * A[:, 0] + 2 * A[:, 1])

print("== §16 Gaussian elimination ==")
M = sp.Matrix([[2, 1, -1, 8], [-3, -1, 2, -11], [-2, 1, 2, -3]])
M1 = M.copy()
M1[1, :] = M1[1, :] + sp.Rational(3, 2) * M1[0, :]
M1[2, :] = M1[2, :] + M1[0, :]
print("after step 1:", M1.tolist())
M2 = M1.copy()
M2[2, :] = M2[2, :] - 4 * M2[1, :]
print("after step 2 (upper triangular):", M2.tolist())
print("solution:", M[:, :3].LUsolve(M[:, 3]).T)
A3 = np.array(M[:, :3].tolist(), dtype=float)
Pm, L, U = sla.lu(A3)
print("scipy lu P=\n", Pm, "\nL=\n", L, "\nU=\n", U)
print("det from U diag * sign:", np.prod(np.diag(U)) * np.linalg.det(Pm), " np det:", np.linalg.det(A3))

print("== §17 RREF ==")
Ab = sp.Matrix([[1, 2, 1, 1, 4], [2, 4, 3, 1, 9], [1, 2, 2, 0, 5]])
R, piv = Ab.rref()
print("RREF:", R.tolist(), "pivots:", piv)
Acoef = Ab[:, :4]
print("null space:", [v.T for v in Acoef.nullspace()])
x, y, z, w = sp.symbols("x1 x2 x3 x4")
print("linsolve:", sp.linsolve((Acoef, Ab[:, 4]), x, y, z, w))
Abad = sp.Matrix([[1, 2, 1, 1, 4], [2, 4, 3, 1, 9], [1, 2, 2, 0, 6]])
print("inconsistent RREF:", Abad.rref()[0].tolist())

print("== §18 rank and subspaces ==")
print("rank A =", Acoef.rank(), " columnspace:", [v.T for v in Acoef.columnspace()])
print("rowspace:", Acoef.rowspace())
print("left null space:", [v.T for v in Acoef.T.nullspace()])
An = np.array(Acoef.tolist(), dtype=float)
print("numpy rank:", np.linalg.matrix_rank(An))
