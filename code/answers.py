"""Checks every numeric answer in Appendix D. Run from the repo root:
    uv run --no-project --with numpy --with sympy --with scipy python code/answers.py
"""
import numpy as np
import scipy.linalg as sla
import sympy as sp

np.set_printoptions(precision=4, suppress=True)
deg = np.degrees
print("§1", np.array([2, 5]) + 4 * np.array([3, -1]))
print("§2", np.linalg.solve([[2, 1], [1, 3]], [1, 2]), sp.Matrix([[2, 1, 1], [1, 3, 2]]).rref()[0].tolist())
print("§3", np.array([1, 2, 3]).shape, np.array([[1, 2, 3]]).shape, np.array([[1], [2], [3]]).shape)
u = np.array([2.0, -1, 2])
print("§4", np.linalg.norm(u), u / np.linalg.norm(u), 3 * u - 1)
a, b = np.array([1.0, 1, 0]), np.array([1.0, 0, 1])
print("§5 angle", deg(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b))))
for d in ([1.0, 0], [1.0, 1]):
    d = np.array(d); w = np.array([2.0, 3]); p = (w @ d) / (d @ d) * d
    print("   proj", p, "resid", w - p, "dot", (w - p) @ d)
c = np.cross([1, 1, 0], [0, 1, 1]); print("§6", c, c @ [1, 1, 0], c @ [0, 1, 1], np.linalg.norm(c))
print("§7", np.linalg.solve(np.column_stack([[1, 1], [1, -1]]), [1, 5]),
      np.linalg.matrix_rank(np.column_stack([[1, 0, 1], [0, 1, 1], [2, 4, 7]])))
M = np.column_stack([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("§8 rank", np.linalg.matrix_rank(M), " 2*(4,5,6)-(1,2,3) =", 2 * np.array([4, 5, 6]) - [1, 2, 3])
print("§9", np.array([[1, 2], [3, 4]]) @ [1, -1])
R90 = np.array([[0, -1], [1, 0]]); P = np.array([[1, 0], [0, 0]])
print("§10", R90 @ [2, 1], np.array_equal(P @ P, P))
A = np.array([[1, 2], [0, 1]]); B = np.array([[0, 1], [1, 0]])
print("§11 AB", (A @ B).tolist(), "BA", (B @ A).tolist())
print("§12", np.linalg.det([[3, 1], [2, 4]]), sp.Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 10]]).det(),
      abs(np.linalg.det([[4, 1], [1, 3]])) / 2)
print("§13", np.linalg.inv([[4, 7], [2, 6]]), np.linalg.det([[1, 2], [2, 4]]), np.linalg.det([[1, 2], [2, 5]]))
Q = np.column_stack([[1, 1], [1, -1]]).astype(float)
print("§14", np.linalg.solve(Q, [5, 1]), Q @ np.diag([1, 0]) @ np.linalg.inv(Q))
print("§15", np.linalg.solve([[1, 1], [1, -1]], [3, 1]))
print("§16", np.linalg.solve([[1, 1, 1], [0, 2, 5], [2, 5, -1]], [6, -4, 27]))
x, y, z = sp.symbols("x y z")
print("§17", sp.linsolve([x + 2*y + 3*z - 4, 2*x + 4*y + 7*z - 9], x, y, z))
A18 = sp.Matrix([[1, 2], [2, 4], [3, 6]])
print("§18 rank", A18.rank(), "col", A18.columnspace(), "null", A18.nullspace(), "row", A18.rowspace(), "leftnull", A18.T.nullspace())
print("§19", sp.Matrix([[1, 2], [2, 1]]).eigenvects())
A20 = np.array([[2.0, 1], [0, 3]]); P20 = np.column_stack([[1, 0], [1, 1]]).astype(float)
print("§20", P20 @ np.diag([2.0**5, 3.0**5]) @ np.linalg.inv(P20), np.linalg.matrix_power(A20, 5))
W = np.array([[0.9, 0.2], [0.1, 0.8]]); v, V = np.linalg.eig(W)
s = V[:, np.argmax(v.real)].real; print("§21", s / s.sum(), v.real)
print("§22", np.linalg.eigvals([[0, 1], [-2, -3]]), np.linalg.eigvals([[1.1, 0], [0, 0.5]]))
print("§23", np.linalg.qr(np.column_stack([[3.0, 4], [1.0, 0]])))
X = np.column_stack([np.ones(4), [0, 1, 2, 3]]); yv = np.array([1.0, 2, 2, 4])
c24 = np.linalg.lstsq(X, yv, rcond=None)[0]; print("§24", c24, yv - X @ c24, (yv - X @ c24).sum())
S = np.array([[5.0, 2], [2, 2]]); w, Qs = np.linalg.eigh(S); print("§25", w, Qs, np.linalg.cholesky(S))
print("§26", np.linalg.svd([[2.0, 0], [0, -3]])[1], np.linalg.svd([[1.0, 1], [1, 1]])[1])
rng = np.random.default_rng(0); xx = rng.normal(size=500); yy = 2 * xx + rng.normal(scale=0.1, size=500)
D = np.column_stack([xx, yy]); Dc = D - D.mean(0); _, sv, Vt = np.linalg.svd(Dc, full_matrices=False)
print("§27 PC1", Vt[0], "explained", sv**2 / (sv**2).sum(), " (1,2)/sqrt5 =", np.array([1, 2]) / np.sqrt(5))
H = sla.hilbert(8); xt = np.ones(8); xs = np.linalg.solve(H, H @ xt)
print(f"§28 cond {np.linalg.cond(H):.3e} log10 {np.log10(np.linalg.cond(H)):.1f} err {np.linalg.norm(xs - xt):.2e}")
S2 = np.diag([2.0, 2, 2, 1]); T = np.eye(4); T[:3, 3] = [1, 0, 0]
print("§30 TS", (T @ S2) @ [1, 1, 1, 1], (T @ S2) @ [1, 1, 1, 0], " ST", (S2 @ T) @ [1, 1, 1, 1], (S2 @ T)[:3, 3])
def rx(d):
    t = np.radians(d); c, s_ = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0, 0], [0, c, -s_, 0], [0, s_, c, 0], [0, 0, 0, 1.0]])
def ry(d):
    t = np.radians(d); c, s_ = np.cos(t), np.sin(t)
    return np.array([[c, 0, s_, 0], [0, 1, 0, 0], [-s_, 0, c, 0], [0, 0, 0, 1.0]])
p = np.array([0, 0, 1, 1.0])
print("§32 RxRy p", rx(90) @ ry(90) @ p, " RyRx p", ry(90) @ rx(90) @ p)
L1, L2 = 1.0, 0.8; t1, t2 = np.radians(90), np.radians(-90)
print("§36 tip", [L1*np.cos(t1)+L2*np.cos(t1+t2), L1*np.sin(t1)+L2*np.sin(t1+t2)], "det", L1*L2*np.sin(t2))
G = np.array([[1.5, -0.5, 0], [-0.5, 1.75, -1], [0, -1, 1.0]]); print("§37", G, np.linalg.solve(G, [10.0, 0, 0]))
R = np.array([[np.cos(90), -np.sin(90)], [np.sin(90), np.cos(90)]]); print("§39a", R @ [1, 0])
print("§39b", np.eye(2) * np.array([[1, 2], [3, 4]]))
A39 = np.array([[1, 2], [3, 4]]); A39[0, 0] = 0.5; print("§39c", A39)
