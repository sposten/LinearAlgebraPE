"""Worked examples for Part 1 (vectors). Run: uv run --no-project --with numpy python code/part1_vectors.py"""
import numpy as np

np.set_printoptions(precision=4, suppress=True)

print("== §2 first check ==")
A = np.array([[2.0, 1.0], [1.0, 3.0]])
b = np.array([3.0, 5.0])
print("x =", np.linalg.solve(A, b))

print("== §3 vectors as arrays ==")
v = np.array([3.0, 1.0])
w = np.array([1.0, 2.0])
print(v, v.shape, v.ndim)
col = v.reshape(2, 1)
print(col.shape)

print("== §4 add, scale, length ==")
print("v + w =", v + w)
print("2v =", 2 * v)
print("v - w =", v - w)
print("|v| =", np.linalg.norm(v), "sqrt(10) =", np.sqrt(10))
print("unit v =", v / np.linalg.norm(v))
p, q = np.array([1.0, 2.0, 2.0]), np.array([4.0, 6.0, 2.0])
print("distance p..q =", np.linalg.norm(q - p))

print("== §5 dot product ==")
print("v.w =", v @ w, np.dot(v, w))
cos = v @ w / (np.linalg.norm(v) * np.linalg.norm(w))
print("cos theta =", cos, "theta deg =", np.degrees(np.arccos(cos)))
proj = (w @ v) / (v @ v) * v
print("proj of w onto v =", proj, " residual =", w - proj, " residual.v =", (w - proj) @ v)
alex = np.array([5.0, 1.0, 4.0])   # spicy, sweet, crunchy
sam = np.array([4.0, 2.0, 5.0])
jordan = np.array([1.0, 5.0, 1.0])
def cs(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
print("cos(alex,sam) =", cs(alex, sam), " cos(alex,jordan) =", cs(alex, jordan))

print("== §6 cross product ==")
print(np.cross([1, 0, 0], [0, 1, 0]))
a, c = np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])
n = np.cross(a, c)
print("a x c =", n, " n.a =", n @ a, " n.c =", n @ c)
print("|a x c| =", np.linalg.norm(n), " triangle area =", np.linalg.norm(n) / 2)
P0, P1, P2 = np.array([0.0, 0, 0]), np.array([2.0, 0, 0]), np.array([0.0, 3, 0])
nn = np.cross(P1 - P0, P2 - P0)
print("triangle normal =", nn, " unit =", nn / np.linalg.norm(nn))

print("== §7 linear combinations ==")
coef = np.linalg.solve(np.column_stack([v, w]), np.array([7.0, 4.0]))
print("(7,4) = a v + b w with a,b =", coef)
print("check:", coef[0] * v + coef[1] * w)

print("== §8 independence ==")
M = np.column_stack([[1, 0, 1], [0, 1, 1], [1, 1, 2]])
print("rank =", np.linalg.matrix_rank(M))
M2 = np.column_stack([[1, 0, 1], [0, 1, 1], [1, 1, 0]])
print("rank (third changed) =", np.linalg.matrix_rank(M2))
