"""Project Wireframe, part 3: compress a grayscale image with the SVD.

The image is generated procedurally (sky gradient, sun, hills, a little house,
a striped field, mild noise), so no photo is needed. Writes
figures/fig12_svd_image.svg.

Run: uv run --no-project --with numpy --with matplotlib python code/svd_compress.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
plt.rcParams.update({"svg.fonttype": "none", "font.size": 10})


def make_image(h=240, w=320, seed=3):
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = 0.85 - 0.45 * y / h                                   # sky: light at top? darker down
    sun = (x - 250) ** 2 + (y - 55) ** 2 < 28 ** 2
    img[sun] = 1.0
    ridge = 150 + 18 * np.sin(x / 37.0) + 10 * np.sin(x / 13.0 + 1)
    img[y > ridge] = 0.35 + 0.1 * np.sin(x[y > ridge] / 9.0)     # hills
    field = y > 200
    img[field] = 0.55 + 0.25 * ((x[field] // 8) % 2)             # striped field
    house = (x > 70) & (x < 150) & (y > 150) & (y < 205)
    img[house] = 0.8
    roof = (y <= 150) & (y > 110) & (np.abs(x - 110) < (y - 110) * 1.1)
    img[roof] = 0.15
    door = (x > 100) & (x < 118) & (y > 172) & (y < 205)
    img[door] = 0.2
    img += rng.normal(0, 0.02, img.shape)
    return np.clip(img, 0, 1)


def main():
    A = make_image()
    m, n = A.shape
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    print("image shape:", A.shape, " rank:", np.linalg.matrix_rank(A))
    print("first singular values:", np.round(s[:6], 2), " s[19], s[49]:", round(s[19], 3), round(s[49], 3))
    energy = np.cumsum(s**2) / np.sum(s**2)
    ks = [1, 5, 20, 50]
    results = []
    for k in ks:
        Ak = U[:, :k] * s[:k] @ Vt[:k]
        rel = np.linalg.norm(A - Ak) / np.linalg.norm(A)
        store = k * (m + n + 1) / (m * n)
        results.append((k, Ak, rel, store))
        print(f"k={k:3d}: storage {store*100:5.1f}%  rel. error {rel*100:5.2f}%  energy kept {energy[k-1]*100:6.2f}%"
              f"  2-norm err {np.linalg.norm(A - Ak, 2):.3f} = s[k] {s[k]:.3f}")

    fig = plt.figure(figsize=(7.0, 4.6))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(A, cmap="gray", vmin=0, vmax=1)
    ax.set_title("original (100%)", fontsize=10)
    ax.axis("off")
    for idx, (k, Ak, rel, store) in enumerate(results):
        r, c = divmod(idx + 1, 3)
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(np.clip(Ak, 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"k = {k}: {store*100:.1f}% storage", fontsize=10)
        ax.axis("off")
    ax = fig.add_subplot(gs[1, 2])
    ax.semilogy(np.arange(1, len(s) + 1), s, color="#2563eb", lw=1.8)
    ax.set_xlabel("index i")
    ax.set_ylabel("singular value")
    for k in ks[1:]:
        ax.axvline(k, color="#94a3b8", lw=0.8, ls="--")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = ROOT / "figures" / "fig12_svd_image.svg"
    fig.savefig(out, format="svg", facecolor="white")
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
