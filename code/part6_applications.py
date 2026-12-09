"""Worked examples for Part 6 (robot arm, circuit, embeddings, attention, recommendations)."""
import numpy as np

np.set_printoptions(precision=4, suppress=True)

print("== §36 two-link arm ==")
L1, L2 = 1.0, 0.8
def fk(t1, t2):
    return np.array([L1 * np.cos(t1) + L2 * np.cos(t1 + t2), L1 * np.sin(t1) + L2 * np.sin(t1 + t2)])
def jac(t1, t2):
    s1, c1, s12, c12 = np.sin(t1), np.cos(t1), np.sin(t1 + t2), np.cos(t1 + t2)
    return np.array([[-L1 * s1 - L2 * s12, -L2 * s12], [L1 * c1 + L2 * c12, L2 * c12]])
t1, t2 = np.radians(30), np.radians(45)
print("tip:", fk(t1, t2))
def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
def Tx(d):
    return np.array([[1, 0, d], [0, 1, 0], [0, 0, 1.0]])
T = Rz(t1) @ Tx(L1) @ Rz(t2) @ Tx(L2)
print("chain of 3x3 homogeneous transforms, tip:", T[:2, 2])
J = jac(t1, t2)
print("J =\n", J, "\ndet J =", np.linalg.det(J), " L1 L2 sin t2 =", L1 * L2 * np.sin(t2))
qd = np.array([0.1, 0.2])
print("tip velocity for joint rates (0.1,0.2):", J @ qd)
v_want = np.array([0.0, 0.1])
print("joint rates for tip velocity (0, 0.1):", np.linalg.solve(J, v_want))
print("cond J at t2=45:", np.linalg.cond(J), " t2=5:", np.linalg.cond(jac(t1, np.radians(5))), " t2=0 det:", np.linalg.det(jac(t1, 0.0)))

print("== §37 circuit ==")
# nodes 1,2,3 plus ground; conductances in mS, currents in mA, voltages in V
# edges: (from, to, R in kOhm); node 0 = ground
edges = [(1, 0, 1.0), (1, 2, 2.0), (2, 0, 4.0), (2, 3, 1.0), (3, 0, 2.0)]
n_nodes = 3
A = np.zeros((len(edges), n_nodes))    # incidence matrix (ground column dropped)
for k, (a, b, R) in enumerate(edges):
    if a:
        A[k, a - 1] = 1
    if b:
        A[k, b - 1] = -1
Cdiag = np.diag([1 / R for _, _, R in edges])
G = A.T @ Cdiag @ A
print("A =\n", A, "\nG = A^T C A =\n", G)
I = np.array([10.0, 0.0, 0.0])
V = np.linalg.solve(G, I)
print("node voltages:", V)
branch_v = A @ V
branch_i = Cdiag @ branch_v
print("branch currents (mA):", branch_i)
print("KCL check A^T i =", A.T @ branch_i)
print("power check: source", 10 * V[0], " resistors", np.sum(branch_i * branch_v))

print("== §38 embeddings ==")
words = ["king", "queen", "man", "woman", "apple"]
# toy dimensions: royalty, maleness, femaleness, fruitiness
E = np.array([[0.9, 0.8, 0.1, 0.0],
              [0.9, 0.1, 0.8, 0.0],
              [0.1, 0.9, 0.1, 0.1],
              [0.1, 0.1, 0.9, 0.1],
              [0.0, 0.1, 0.1, 0.9]])
En = E / np.linalg.norm(E, axis=1, keepdims=True)
S = En @ En.T
print("cosine similarity matrix:\n", S)
target = E[0] - E[2] + E[3]
sims = En @ (target / np.linalg.norm(target))
print("king - man + woman:", target, " sims:", dict(zip(words, np.round(sims, 3))))

print("== attention ==")
X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])   # 3 tokens, d = 2
Wq = np.array([[1.0, 0.0], [0.0, 1.0]])
Wk = np.array([[1.0, 0.0], [0.0, 1.0]])
Wv = np.array([[1.0, 2.0], [3.0, 4.0]])
Q, K, Vv = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(2)
w = np.exp(scores - scores.max(axis=1, keepdims=True))
w /= w.sum(axis=1, keepdims=True)
print("scores:\n", scores, "\nweights:\n", w, "\noutput:\n", w @ Vv)

print("== recommendations ==")
R = np.array([[5, 4, 1, 1],
              [4, 5, 1, 2],
              [1, 1, 5, 4],
              [2, 1, 4, 5],
              [5, 5, 2, 1]], dtype=float)
U, s, Vt = np.linalg.svd(R, full_matrices=False)
print("singular values:", s)
R2 = U[:, :2] * s[:2] @ Vt[:2]
print("rank-2 approx:\n", R2, "\nmax abs err:", np.abs(R - R2).max())
print("V^T rows 1-2 (taste axes):\n", Vt[:2])
