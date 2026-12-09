"""Project Wireframe: a tiny 3D wireframe renderer in NumPy.

Run from the repo root:
    uv run --no-project --with numpy python code/wireframe.py
Writes figures/fig11_house_views.svg and prints the worked numbers used in Part 5.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
np.set_printoptions(precision=3, suppress=True)

# --- §29 The model: vertices (one per row) and edges (pairs of vertex indices) ---
HOUSE_V = np.array([
    [-1.5, 0.0, -0.8], [1.5, 0.0, -0.8], [1.5, 0.0, 0.8], [-1.5, 0.0, 0.8],   # 0-3 floor
    [-1.5, 1.5, -0.8], [1.5, 1.5, -0.8], [1.5, 1.5, 0.8], [-1.5, 1.5, 0.8],   # 4-7 eaves
    [-1.5, 2.3, 0.0], [1.5, 2.3, 0.0],                                        # 8-9 ridge
    [-0.3, 0.0, 0.8], [0.3, 0.0, 0.8], [0.3, 1.0, 0.8], [-0.3, 1.0, 0.8],     # 10-13 door
])
HOUSE_E = np.array([
    [0, 1], [1, 2], [2, 3], [3, 0],          # floor
    [4, 5], [5, 6], [6, 7], [7, 4],          # eaves
    [0, 4], [1, 5], [2, 6], [3, 7],          # walls
    [8, 9], [4, 8], [7, 8], [5, 9], [6, 9],  # roof
    [10, 13], [13, 12], [12, 11],            # door
])


# --- §30 Homogeneous coordinates and 4x4 transforms ---
def to_h(V):
    """(N,3) points -> (N,4) homogeneous points with w = 1."""
    return np.hstack([V, np.ones((len(V), 1))])


def translate(tx, ty, tz):
    T = np.eye(4)
    T[:3, 3] = [tx, ty, tz]
    return T


def scale(sx, sy=None, sz=None):
    sy = sx if sy is None else sy
    sz = sx if sz is None else sz
    return np.diag([sx, sy, sz, 1.0])


def rot_y(deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1.0]])


def rot_x(deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1.0]])


# --- §31 Camera and perspective ---
def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    """World -> camera matrix. The camera sits at eye and looks down its own -z axis."""
    eye, target, up = (np.asarray(a, dtype=float) for a in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)                 # forward
    r = np.cross(f, up)
    r /= np.linalg.norm(r)                 # right
    u = np.cross(r, f)                     # true up
    R = np.eye(4)
    R[0, :3], R[1, :3], R[2, :3] = r, u, -f
    return R @ translate(*(-eye))


def perspective(fov_deg, aspect, near=0.1, far=100.0):
    """OpenGL-style projection matrix: camera space -> clip space."""
    f = 1.0 / np.tan(np.radians(fov_deg) / 2)
    return np.array([
        [f / aspect, 0, 0, 0],
        [0, f, 0, 0],
        [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
        [0, 0, -1, 0],
    ])


def project(V, M, width, height):
    """Push (N,3) points through 4x4 matrix M, divide by w, map to pixel coords."""
    clip = to_h(V) @ M.T                   # rows are points, so multiply by M transpose
    ndc = clip[:, :3] / clip[:, 3:4]       # perspective divide
    px = (ndc[:, 0] + 1) / 2 * width
    py = (1 - ndc[:, 1]) / 2 * height      # SVG y grows downward
    return np.column_stack([px, py])


def svg_lines(P2, edges, ox=0.0, oy=0.0, color="#2563eb", width=2.0):
    out = []
    for i, j in edges:
        (x1, y1), (x2, y2) = P2[i] + (ox, oy), P2[j] + (ox, oy)
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                   f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')
    return out


def render(V, edges, model, eye, target=(0, 1, 0), size=(240, 200), fov=45):
    W, H = size
    view = look_at(eye, target)
    proj = perspective(fov, W / H)
    return project(V, proj @ view @ model, W, H)


def main():
    print("== §29 model ==")
    print("vertices:", HOUSE_V.shape, " edges:", HOUSE_E.shape)

    print("== §30 transforms ==")
    p = np.array([1.5, 1.5, 0.8, 1.0])          # a point (w = 1)
    d = np.array([1.5, 1.5, 0.8, 0.0])          # a direction (w = 0)
    T = translate(2, 0, -3)
    print("T @ point =", T @ p, " T @ direction =", T @ d)
    model = translate(0, 0, -1) @ rot_y(30) @ scale(1.2)
    print("model matrix M = T Ry(30) S(1.2):\n", model)
    print("M @ corner (1.5,1.5,0.8) =", model @ p)
    a = translate(3, 0, 0) @ rot_y(90) @ np.array([1.5, 0, 0, 1])
    b = rot_y(90) @ translate(3, 0, 0) @ np.array([1.5, 0, 0, 1])
    print("T R p =", a, "  R T p =", b)

    print("== §31 camera ==")
    eye = np.array([4.0, 3.0, 6.0])
    V = look_at(eye, (0, 1, 0))
    print("view matrix:\n", V)
    print("eye in camera coords:", V @ np.append(eye, 1))
    print("target in camera coords:", V @ np.array([0, 1, 0, 1.0]))
    P = perspective(45, 240 / 200)
    c = P @ V @ np.array([1.5, 2.3, 0.0, 1.0])
    print("ridge end (1.5,2.3,0): clip =", c, " ndc =", c[:3] / c[3])
    P2 = render(HOUSE_V, HOUSE_E, np.eye(4), eye)
    print("pixel coords of first 4 vertices:\n", P2[:4])

    # Figure: four views around the house (a turntable), each its own panel
    W, H = 240, 200
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{4*W}" height="{H+30}" '
             f'viewBox="0 0 {4*W} {H+30}" font-family="Helvetica, Arial, sans-serif" font-size="14">',
             f'<rect width="{4*W}" height="{H+30}" fill="white"/>']
    for k, ang in enumerate([0, 30, 60, 90]):
        model = rot_y(ang)
        P2 = render(HOUSE_V, HOUSE_E, model, eye)
        ox = k * W
        parts.append(f'<rect x="{ox+4}" y="4" width="{W-8}" height="{H-8}" fill="none" stroke="#cbd5e1"/>')
        parts += svg_lines(P2, HOUSE_E, ox, 0)
        parts.append(f'<text x="{ox + W/2}" y="{H+20}" text-anchor="middle" fill="#0f172a">'
                     f'model = rot_y({ang}°)</text>')
    parts.append("</svg>")
    out = ROOT / "figures" / "fig11_house_views.svg"
    out.write_text("\n".join(parts))
    print("wrote", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
