"""Worked examples for Part 4 (eigenvalues, orthogonality, least squares, SVD, PCA, numerics)."""
import numpy as np
import scipy.linalg as sla
import sympy as sp

np.set_printoptions(precision=4, suppress=True)

print("== §19 eigen ==")
A = np.array([[4.0, 1.0], [2.0, 3.0]])
lam = sp.symbols("lambda")
As = sp.Matrix([[4, 1], [2, 3]])
print("char poly:", sp.factor((As - lam * sp.eye(2)).det()))
print("sympy eigenvects:", As.eigenvects())
vals, vecs = np.linalg.eig(A)
print("numpy vals:", vals, "\nnumpy vecs (columns):\n", vecs)
print("A @ (1,1) =", A @ [1, 1], " A @ (1,-2) =", A @ [1, -2])
Rot = np.array([[0.0, -1.0], [1.0, 0.0]])
print("rotation eigenvalues:", np.linalg.eigvals(Rot))
print("trace, sum:", np.trace(A), vals.sum(), " det, prod:", np.linalg.det(A), vals.prod())

print("== §20 diagonalize, Fibonacci ==")
P = np.column_stack([[1.0, 1.0], [1.0, -2.0]])
D = np.diag([5.0, 2.0])
print("P D P^-1 =\n", P @ D @ np.linalg.inv(P))
print("A^10 via eig:\n", P @ np.diag([5.0**10, 2.0**10]) @ np.linalg.inv(P))
print("A^10 direct:\n", np.linalg.matrix_power(A, 10))
Fm = np.array([[1, 1], [1, 0]], dtype=object)
print("F^30 =", np.linalg.matrix_power(Fm, 30))
phi = (1 + 5**0.5) / 2
psi = (1 - 5**0.5) / 2
print("Binet F30 =", (phi**30 - psi**30) / 5**0.5, " phi =", phi, " F31/F30 =", 1346269 / 832040)

print("== §21 Markov, PageRank ==")
W = np.array([[0.9, 0.5], [0.1, 0.5]])
x = np.array([0.0, 1.0])
for k in range(1, 4):
    x = W @ x
    print(" day", k, x)
v, V = np.linalg.eig(W)
i = np.argmin(abs(v - 1))
s = V[:, i] / V[:, i].sum()
print("eigenvalues:", v, " steady state:", s)
# 4-page web: links A->B, A->C, B->C, C->A, D->C
pages = "ABCD"
links = {"A": "BC", "B": "C", "C": "A", "D": "C"}
n = 4
L = np.zeros((n, n))
for src, outs in links.items():
    for dst in outs:
        L[pages.index(dst), pages.index(src)] = 1 / len(outs)
print("link matrix:\n", L)
d = 0.85
G = d * L + (1 - d) / n * np.ones((n, n))
r = np.ones(n) / n
for it in range(100):
    r_new = G @ r
    if np.abs(r_new - r).sum() < 1e-10:
        break
    r = r_new
print("power iteration steps:", it, " PageRank:", dict(zip(pages, np.round(r_new, 4))))
vals_g, vecs_g = np.linalg.eig(G)
k = np.argmax(vals_g.real)
print("eigvec check:", np.round((vecs_g[:, k] / vecs_g[:, k].sum()).real, 4), " top eigenvalue:", vals_g[k].real)

print("== §22 dynamics ==")
Ad = np.array([[0.0, 1.0], [-4.0, -0.5]])
print("spring-damper eigenvalues:", np.linalg.eigvals(Ad))
Ad2 = np.array([[0.0, 1.0], [-4.0, 0.0]])
print("undamped:", np.linalg.eigvals(Ad2))
Mdisc = np.array([[0.5, 0.4], [0.3, 0.6]])
print("discrete eigenvalues:", np.linalg.eigvals(Mdisc))

print("== §23 Gram-Schmidt, QR ==")
a1, a2 = np.array([1.0, 1.0, 0.0]), np.array([1.0, 0.0, 1.0])
q1 = a1 / np.linalg.norm(a1)
u2 = a2 - (a2 @ q1) * q1
q2 = u2 / np.linalg.norm(u2)
print("q1 =", q1, " u2 =", u2, " q2 =", q2, " q1.q2 =", q1 @ q2)
Q, R = np.linalg.qr(np.column_stack([a1, a2]))
print("numpy Q:\n", Q, "\nR:\n", R)

print("== §24 least squares ==")
xs = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
ys = np.array([1.1, 2.9, 5.2, 6.8, 9.1])
X = np.column_stack([np.ones_like(xs), xs])
print("X^T X =\n", X.T @ X, "\nX^T y =", X.T @ ys)
c_ne = np.linalg.solve(X.T @ X, X.T @ ys)
c, res, rk, sv = np.linalg.lstsq(X, ys, rcond=None)
print("normal eq:", c_ne, " lstsq:", c, " SSR:", res)
resid = ys - X @ c
print("residuals:", resid, " X^T r =", X.T @ resid)
print("RMS residual:", np.sqrt(np.mean(resid**2)))
print("prediction at x=5:", c[0] + 5 * c[1])
# quadratic fit
X2 = np.column_stack([np.ones_like(xs), xs, xs**2])
c2 = np.linalg.lstsq(X2, ys, rcond=None)[0]
print("quadratic coeffs:", c2, " SSR:", np.sum((ys - X2 @ c2) ** 2))

print("== §25 symmetric ==")
S = np.array([[2.0, 1.0], [1.0, 2.0]])
w, Qs = np.linalg.eigh(S)
print("eigh:", w, "\n", Qs, "\nQ L Q^T =\n", Qs @ np.diag(w) @ Qs.T)
print("Cholesky L:\n", np.linalg.cholesky(S))
Sind = np.array([[1.0, 2.0], [2.0, 1.0]])
print("indefinite eigenvalues:", np.linalg.eigvalsh(Sind), " x=(1,-1): xSx =", np.array([1, -1]) @ Sind @ np.array([1, -1]))

print("== §26 SVD ==")
B = np.array([[3.0, 0.0], [4.0, 5.0]])
U, sig, Vt = np.linalg.svd(B)
print("U=\n", U, "\nsigma =", sig, "\nVt=\n", Vt)
print("3*sqrt5, sqrt5 =", 3 * 5**0.5, 5**0.5)
print("B^T B eigenvalues:", np.linalg.eigvalsh(B.T @ B))
B1 = sig[0] * np.outer(U[:, 0], Vt[0])
print("rank-1 approx:\n", B1, "\n2-norm error:", np.linalg.norm(B - B1, 2))
print("det B =", np.linalg.det(B), " prod sigma =", sig.prod())

print("== §27 PCA ==")
rng = np.random.default_rng(7)
n = 200
t = rng.normal(0, 2.0, n)
data = np.column_stack([t + rng.normal(0, 0.6, n), 0.5 * t + rng.normal(0, 0.6, n)]) + [10, 5]
mu = data.mean(axis=0)
Xc = data - mu
C = Xc.T @ Xc / (n - 1)
ev, evec = np.linalg.eigh(C)
order = ev.argsort()[::-1]
ev, evec = ev[order], evec[:, order]
print("mean:", mu, "\ncov:\n", C, "\neigvals:", ev, " explained:", ev / ev.sum(), "\nPC1:", evec[:, 0])
U2, s2, Vt2 = np.linalg.svd(Xc, full_matrices=False)
print("SVD route: s^2/(n-1) =", s2**2 / (n - 1), " PC1 =", Vt2[0])
np.savetxt("code/pca_data.csv", data, delimiter=",", header="x,y", comments="", fmt="%.4f")

print("== §28 numerics ==")
print("0.1+0.2 =", repr(0.1 + 0.2), " eps =", np.finfo(float).eps)
print("det(0.1*I_100) =", np.linalg.det(0.1 * np.eye(100)), " cond =", np.linalg.cond(0.1 * np.eye(100)))
N = np.array([[1.0, 1.0], [1.0, 1.0001]])
print("cond near-singular:", np.linalg.cond(N))
print("solve b=(2,2.0001):", np.linalg.solve(N, [2, 2.0001]), "  b=(2,2.0002):", np.linalg.solve(N, [2, 2.0002]))
for nH in (5, 10, 12):
    H = sla.hilbert(nH)
    xt = np.ones(nH)
    bH = H @ xt
    xs_ = np.linalg.solve(H, bH)
    xi = np.linalg.inv(H) @ bH
    print(f"Hilbert n={nH}: cond={np.linalg.cond(H):.2e}  solve err={np.linalg.norm(xs_-xt):.1e} resid={np.linalg.norm(H@xs_-bH):.1e}"
          f"  inv err={np.linalg.norm(xi-xt):.1e} resid={np.linalg.norm(H@xi-bH):.1e}")
