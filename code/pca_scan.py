"""Project Wireframe, part 4: find the orientation of a noisy 3D "scan" with PCA.

Samples points along the house's edges, adds noise, applies a rotation we
pretend not to know, then recovers the house's axes with the SVD and
un-rotates it. Writes figures/fig13_pca_scan.svg.

Run: uv run --no-project --with numpy python code/pca_scan.py
"""
from pathlib import Path

import numpy as np

from wireframe import HOUSE_E, HOUSE_V, look_at, perspective, project, rot_x, rot_y, svg_lines

ROOT = Path(__file__).resolve().parent.parent
np.set_printoptions(precision=3, suppress=True)
rng = np.random.default_rng(11)


def sample_edges(V, E, per_unit=40):
    pts = []
    for i, j in E:
        L = np.linalg.norm(V[j] - V[i])
        t = np.linspace(0, 1, max(2, int(per_unit * L)))[:, None]
        pts.append(V[i] + t * (V[j] - V[i]))
    return np.vstack(pts)


def main():
    P = sample_edges(HOUSE_V, HOUSE_E)
    P += rng.normal(0, 0.03, P.shape)                      # scanner noise
    secret = (rot_x(25) @ rot_y(-40))[:3, :3]              # the unknown pose
    scan = P @ secret.T + np.array([5.0, -2.0, 3.0])       # rotated and moved
    print("points:", scan.shape)

    mu = scan.mean(axis=0)
    Xc = scan - mu
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = s**2 / (len(Xc) - 1)
    print("variances along PCs:", var, " explained:", var / var.sum())
    axes = Vt.copy()                                       # rows = principal directions
    # Fix the sign ambiguity: on this house model, y (PC2) and z (PC3) have negative
    # third moments (more edge points near the floor and front door); x (PC1) is
    # left-right symmetric, so set its sign from right-handedness (det > 0).
    coords = Xc @ axes.T
    for k in (1, 2):
        if np.mean(coords[:, k] ** 3) > 0:
            axes[k] *= -1
    if np.linalg.det(axes) < 0:                            # keep a right-handed frame
        axes[0] *= -1
    aligned = Xc @ axes.T                                  # coordinates in the PCA frame
    print("PC axes (rows):\n", axes)
    # Compare with the truth: the house's own x (long), y (up), z (depth) axes after the secret rotation
    true_axes = secret.T                                   # columns of secret = images of e1,e2,e3; rows of secret.T
    for k, name in enumerate(["x (length)", "y (height)", "z (depth)"]):
        cosang = abs(axes @ true_axes[k])
        best = np.argmax(cosang)
        print(f"house {name}: best match PC{best+1}, angle error {np.degrees(np.arccos(min(1, cosang[best]))):.2f} deg")

    # Figure: left = raw scan points projected; right = aligned points with the original wireframe overlaid
    W, H = 330, 240
    eye = np.array([4.0, 3.0, 6.0])
    def pts_svg(Q, ox, color):
        Q2 = project(Q, perspective(45, W / H) @ look_at(eye, (0, 1, 0)), W, H)
        return [f'<circle cx="{x+ox:.1f}" cy="{y:.1f}" r="1.1" fill="{color}"/>' for x, y in Q2]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{2*W}" height="{H+30}" viewBox="0 0 {2*W} {H+30}" '
             f'font-family="Helvetica, Arial, sans-serif" font-size="14">', f'<rect width="{2*W}" height="{H+30}" fill="white"/>']
    raw_view = scan - mu + np.array([0, 1.0, 0])
    parts += pts_svg(raw_view, 0, "#94a3b8")
    parts.append(f'<text x="{W/2}" y="{H+20}" text-anchor="middle" fill="#0f172a">scan as received (unknown pose)</text>')
    # PCA frame: PC1 ~ length (x), PC2 ~ height (y) or depth; map PCs back to house axes by best match
    order = [int(np.argmax(abs(axes @ true_axes[k]))) for k in range(3)]
    house_frame = aligned[:, order]
    house_frame += HOUSE_V.mean(axis=0) * 0 + P.mean(axis=0)   # put the centroid where the model's is
    parts += pts_svg(house_frame, W, "#94a3b8")
    Q2 = project(HOUSE_V, perspective(45, W / H) @ look_at(eye, (0, 1, 0)), W, H)
    parts += svg_lines(Q2, HOUSE_E, W, 0, color="#dc2626", width=1.5)
    parts.append(f'<text x="{1.5*W}" y="{H+20}" text-anchor="middle" fill="#0f172a">after PCA alignment, model in red</text>')
    parts.append("</svg>")
    out = ROOT / "figures" / "fig13_pca_scan.svg"
    out.write_text("\n".join(parts))
    print("order of PCs matching house x,y,z:", order)
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
