#!/usr/bin/env python3
"""Rebuild figures 1-10 of "The Pro Enough Guide to Linear Algebra".

Run from the repo root:
  uv run --no-project --with numpy --with matplotlib python figures/make_figures.py
Figures 11-14 come from the Project Wireframe scripts in code/ (wireframe.py,
svd_compress.py, pca_scan.py, calibrate.py).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
BLUE, RED, GREEN, INK, GREY = "#2563eb", "#dc2626", "#16a34a", "#0f172a", "#94a3b8"
plt.rcParams.update({
    "svg.fonttype": "none", "font.size": 11, "axes.labelsize": 11,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(HERE / f"{name}.svg", format="svg")
    plt.close(fig)
    print("wrote", name)


def arrow(ax, start, vec, color, label=None, lw=2.0, ls="-", label_offset=(0.1, 0.1)):
    ax.annotate("", xy=(start[0] + vec[0], start[1] + vec[1]), xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls, mutation_scale=14))
    if label:
        ax.text(start[0] + vec[0] + label_offset[0], start[1] + vec[1] + label_offset[1], label,
                color=color, fontsize=11)


def setup(ax, lim):
    ax.set_xlim(*lim[:2])
    ax.set_ylim(*lim[2:])
    ax.set_aspect("equal")
    ax.axhline(0, color=GREY, lw=0.8)
    ax.axvline(0, color=GREY, lw=0.8)


def fig_add_scale():
    v, w = np.array([3, 1]), np.array([1, 2])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.2))
    setup(a, (-0.5, 5, -0.5, 3.8))
    arrow(a, (0, 0), v, BLUE, "v")
    arrow(a, (0, 0), w, GREEN, "w")
    arrow(a, v, w, GREEN, ls="--", lw=1.2)
    arrow(a, w, v, BLUE, ls="--", lw=1.2)
    arrow(a, (0, 0), v + w, RED, "v + w = (4, 3)", label_offset=(-1.2, 0.2))
    setup(b, (-4, 7, -2.5, 3))
    arrow(b, (0, 0), 2 * v, GREY, "2v")
    arrow(b, (0, 0), v, BLUE, "v", label_offset=(0.1, -0.5))
    arrow(b, (0, 0), 0.5 * v, GREEN, "v/2", label_offset=(-0.6, 0.3))
    arrow(b, (0, 0), -v, RED, "-v", label_offset=(-0.6, -0.6))
    save(fig, "fig01_add_scale")


def fig_projection():
    v, w = np.array([3.0, 1.0]), np.array([1.0, 2.0])
    p = (w @ v) / (v @ v) * v
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    setup(ax, (-0.5, 3.8, -0.5, 2.5))
    t = np.linspace(-0.2, 1.2, 2)
    ax.plot(t * v[0], t * v[1], color=GREY, lw=1, ls=":")
    arrow(ax, (0, 0), v, BLUE, "v = (3, 1)")
    arrow(ax, (0, 0), w, INK, "w = (1, 2)", label_offset=(-0.4, 0.12))
    arrow(ax, (0, 0), p, RED, "proj = (1.5, 0.5)", label_offset=(-0.2, -0.45))
    arrow(ax, p, w - p, GREEN, "residual", label_offset=(0.25, -0.5))
    u = v / np.linalg.norm(v)
    n = np.array([-u[1], u[0]])
    s = 0.15
    sq = np.array([p + s * u, p + s * u + s * n, p + s * n])
    ax.plot(sq[:, 0], sq[:, 1], color=INK, lw=1)
    save(fig, "fig02_projection")


F_SHAPE = np.array([[0, 0], [0, 1], [0.6, 1], [0.6, 0.85], [0.15, 0.85], [0.15, 0.6],
                    [0.45, 0.6], [0.45, 0.45], [0.15, 0.45], [0.15, 0], [0, 0]]) * 1.4


def draw_transformed(ax, M, title, lim=2.2):
    for c in np.arange(-2, 3):
        for line in ([[c, -2], [c, 2]], [[-2, c], [2, c]]):
            L = np.array(line, float)
            ax.plot(L[:, 0], L[:, 1], color="#e2e8f0", lw=0.8)
            T = L @ M.T
            ax.plot(T[:, 0], T[:, 1], color=BLUE, lw=0.8, alpha=0.6)
    F = F_SHAPE @ M.T
    ax.fill(F[:, 0], F[:, 1], color=RED, alpha=0.85)
    ax.plot(F[:, 0], F[:, 1], color=RED, lw=2.5)   # keeps a collapsed (projected) F visible
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)


def R(deg):
    t = np.radians(deg)
    return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])


def fig_zoo():
    mats = [(np.eye(2), "identity"), (R(30), "rotate 30°"), (np.diag([1.5, 0.6]), "scale (1.5, 0.6)"),
            (np.array([[1, 0.8], [0, 1]]), "shear k = 0.8"), (np.diag([1, -1]), "reflect across x-axis"),
            (np.diag([1, 0]), "project onto x-axis")]
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.6))
    for ax, (M, t) in zip(axes.flat, mats):
        draw_transformed(ax, M, t)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color("#cbd5e1")
    save(fig, "fig03_zoo")


def fig_order():
    S = np.array([[1.0, 1.0], [0.0, 1.0]])
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.0, 3.2))
    draw_transformed(a, S @ R(90), "rotate 90°, then shear (S R)", lim=2.5)
    draw_transformed(b, R(90) @ S, "shear, then rotate 90° (R S)", lim=2.5)
    save(fig, "fig04_order")


def fig_det():
    A = np.array([[2, 1], [1, 3]])
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    setup(ax, (-0.5, 3.6, -0.5, 4.5))
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]])
    ax.fill(sq[:, 0], sq[:, 1], color=GREY, alpha=0.5)
    ax.text(0.25, 0.4, "area 1", fontsize=10)
    P = sq @ A.T
    ax.fill(P[:, 0], P[:, 1], color=BLUE, alpha=0.25)
    ax.plot(P[:, 0], P[:, 1], color=BLUE)
    ax.text(1.4, 2.1, "area 5", color=BLUE, fontsize=12)
    for pt, off in [((2, 1), (4, 4)), ((3, 4), (4, 4)), ((1, 3), (-34, 4))]:
        ax.annotate(f"{pt}", pt, textcoords="offset points", xytext=off, fontsize=10)
    save(fig, "fig05_det_area")


def fig_three_cases():
    x = np.linspace(-1, 4, 2)
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))
    a, b, c = axes
    a.plot(x, (5 - x) / 2, color=BLUE, label="x + 2y = 5")
    a.plot(x, 3 * x - 1, color=RED, label="3x - y = 1")
    a.plot(1, 2, "o", color=INK)
    a.set_title("one solution (1, 2)", fontsize=10)
    b.plot(x, (6 - 2 * x) / 4, color=BLUE)
    b.plot(x, (4 - x) / 2, color=RED)
    b.set_title("parallel: no solution", fontsize=10)
    c.plot(x, (6 - 2 * x) / 4, color=BLUE, lw=4, alpha=0.5)
    c.plot(x, (3 - x) / 2, color=RED, ls="--")
    c.set_title("same line: infinitely many", fontsize=10)
    for ax in axes:
        ax.set_xlim(-1, 4)
        ax.set_ylim(-1, 4)
        ax.set_aspect("equal")
    a.legend(fontsize=8, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    save(fig, "fig06_three_cases")


def fig_eigen():
    A = np.array([[4.0, 1.0], [2.0, 3.0]])
    th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    U = np.column_stack([np.cos(th), np.sin(th)])
    e1 = np.array([1, 1]) / np.sqrt(2)
    e2 = np.array([1, -2]) / np.sqrt(5)
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 3.4))
    for ax, lim in ((a, 1.6), (b, 6)):
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        for e, col in ((e1, RED), (e2, GREEN)):
            ax.plot([-lim * e[0] * 2, lim * e[0] * 2], [-lim * e[1] * 2, lim * e[1] * 2], color=col, ls="--", lw=0.8)
    for u in U:
        arrow(a, (0, 0), u, GREY, lw=1)
        arrow(b, (0, 0), A @ u, GREY, lw=1)
    arrow(a, (0, 0), e1, RED, lw=2.4)
    arrow(a, (0, 0), e2, GREEN, lw=2.4)
    arrow(b, (0, 0), A @ e1, RED, "x5", lw=2.4)
    arrow(b, (0, 0), A @ e2, GREEN, "x2", lw=2.4, label_offset=(0.2, -0.3))
    a.set_title("unit vectors", fontsize=10)
    b.set_title("after A", fontsize=10)
    save(fig, "fig07_eigen")


def fig_lsq():
    xs = np.array([0, 1, 2, 3, 4.0])
    ys = np.array([1.1, 2.9, 5.2, 6.8, 9.1])
    c0, c1 = 1.04, 1.99
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    t = np.linspace(-0.3, 4.3, 2)
    ax.plot(t, c0 + c1 * t, color=BLUE, label="y = 1.04 + 1.99x")
    for x, y in zip(xs, ys):
        ax.plot([x, x], [y, c0 + c1 * x], color=RED, lw=2)
    ax.plot(xs, ys, "o", color=INK, label="data")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    save(fig, "fig08_least_squares")


def fig_svd():
    A = np.array([[3.0, 0.0], [4.0, 5.0]])
    U, s, Vt = np.linalg.svd(A)
    if np.linalg.det(Vt) < 0:      # ensure proper rotations (det = +1) when det(A) > 0
        Vt[1] *= -1
        U[:, 1] *= -1
    th = np.linspace(0, 2 * np.pi, 200)
    C = np.vstack([np.cos(th), np.sin(th)])
    stages = [(np.eye(2), "unit circle"), (Vt, "after Vᵀ (rotate)"),
              (np.diag(s) @ Vt, "after Σ (stretch)"), (A, "after U (rotate) = A")]
    fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.2))
    for i, (ax, (M, t)) in enumerate(zip(axes, stages)):
        lim = 1.6 if i < 2 else 7.2
        P = M @ C
        ax.plot(P[0], P[1], color=BLUE, lw=1.5)
        for k, col in ((0, RED), (1, GREEN)):
            d = M @ Vt[k]
            arrow(ax, (0, 0), d, col, lw=1.6)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(t, fontsize=9)
    save(fig, "fig09_svd")


def fig_pca():
    data = np.loadtxt(HERE.parent / "code" / "pca_data.csv", delimiter=",", skiprows=1)
    mu = data.mean(axis=0)
    Xc = data - mu
    _, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    sd = s / np.sqrt(len(Xc) - 1)
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    ax.plot(data[:, 0], data[:, 1], "o", color=GREY, ms=3)
    arrow(ax, mu, 2 * sd[0] * Vt[0], RED, "PC1 (92%)", lw=2.5)
    arrow(ax, mu, 2 * sd[1] * Vt[1] * np.sign(Vt[1][1]), GREEN, "PC2 (8%)", lw=2.5, label_offset=(-0.5, 0.2))
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    save(fig, "fig10_pca")


if __name__ == "__main__":
    fig_add_scale(); fig_projection(); fig_zoo(); fig_order(); fig_det()
    fig_three_cases(); fig_eigen(); fig_lsq(); fig_svd(); fig_pca()
