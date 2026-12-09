"""Worked examples for Part 2 (matrices as transformations)."""
import numpy as np
import sympy as sp

np.set_printoptions(precision=4, suppress=True)

print("== §9 matrix times vector ==")
A = np.array([[2.0, 1.0], [1.0, 3.0]])
x = np.array([1.0, 1.0])
print("A @ x =", A @ x, " as columns:", 1 * A[:, 0] + 1 * A[:, 1])
print("A @ e1 =", A @ [1, 0], " A @ e2 =", A @ [0, 1])
print("A @ (2,-1) =", A @ [2, -1])

print("== §10 the zoo ==")
def R(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
print("R30 @ e1 =", R(30) @ [1, 0])
print("R90 @ (3,1) =", R(90) @ [3, 1])
P = np.array([[1, 0], [0, 0]])
print("P@P == P:", np.array_equal(P @ P, P))
u = np.array([1, 1]) / np.sqrt(2)
Pu = np.outer(u, u)
print("projection onto y=x:\n", Pu, "\n applied to (3,1):", Pu @ [3, 1])
H = np.array([[1, 0], [0, -1]])
print("reflect (3,1) across x-axis:", H @ [3, 1])

print("== §11 composition ==")
S = np.array([[1.0, 1.0], [0.0, 1.0]])   # shear
print("S @ R90 =\n", S @ R(90))
print("R90 @ S =\n", R(90) @ S)
print("(S R90) e1 =", S @ R(90) @ [1, 0], " (R90 S) e1 =", R(90) @ S @ [1, 0])
print("R30 R60 = R90 ?", np.allclose(R(30) @ R(60), R(90)))
B = np.array([[1, 2, 0], [0, 1, 3]])     # 2x3
C = np.array([[1, 0], [2, 1], [0, 4]])   # 3x2
print("B @ C =\n", B @ C, "\nC @ B =\n", C @ B)

print("== §12 determinants ==")
print("det A =", np.linalg.det(A))
print("det shear =", np.linalg.det(S), " det R30 =", np.linalg.det(R(30)), " det P =", np.linalg.det(P), " det H =", np.linalg.det(H))
M3 = sp.Matrix([[2, 0, 1], [1, 3, 2], [1, 1, 2]])
print("det 3x3 exact =", M3.det())
print("det(A S) =", np.linalg.det(A @ S), " detA*detS =", np.linalg.det(A) * np.linalg.det(S))

print("== §13 inverses ==")
print("A^-1 =\n", np.linalg.inv(A), "\n5*A^-1 =\n", 5 * np.linalg.inv(A))
print("A^-1 exact:", sp.Matrix([[2, 1], [1, 3]]).inv())
print("R30^-1 == R30^T:", np.allclose(np.linalg.inv(R(30)), R(30).T))
print("(AS)^-1 == S^-1 A^-1:", np.allclose(np.linalg.inv(A @ S), np.linalg.inv(S) @ np.linalg.inv(A)))
try:
    np.linalg.inv(np.array([[1.0, 2.0], [2.0, 4.0]]))
except np.linalg.LinAlgError as e:
    print("LinAlgError:", e)

print("== §14 change of basis ==")
Pb = np.column_stack([[3.0, 1.0], [1.0, 2.0]])
print("coords of (7,4) in basis {(3,1),(1,2)}:", np.linalg.solve(Pb, [7, 4]))
F = np.array([[0.0, 1.0], [1.0, 0.0]])   # reflect across y = x
Q = np.column_stack([[1.0, 1.0], [1.0, -1.0]])
print("Q^-1 F Q =\n", np.linalg.inv(Q) @ F @ Q)
