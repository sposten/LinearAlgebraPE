"""Project Wireframe, part 2: calibrate a 3-axis accelerometer with least squares.

Simulates a sensor with scale errors, cross-axis coupling and bias (fixed seed),
collects readings in 24 known orientations, and fits an affine correction
    true = K @ raw + c
with one call to np.linalg.lstsq. Writes code/accel_readings.csv.

Run: uv run --no-project --with numpy --with matplotlib python code/calibrate.py
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(42)

# The hidden "truth" about our imperfect sensor (counts = M_true @ g + b_true + noise)
M_true = np.array([[1012.0, 8.0, -5.0],
                   [-6.0, 987.0, 11.0],
                   [4.0, -9.0, 1021.0]])     # ~1000 counts per g, a few % off, cross-talk
b_true = np.array([35.0, -22.0, 48.0])       # zero-g offset in counts
noise = 3.0                                  # counts, standard deviation


def orientations():
    """24 known gravity directions (unit vectors, in g): 6 faces + 8 corners + 10 edges-ish."""
    dirs = []
    for axis in range(3):
        for sgn in (1, -1):
            v = np.zeros(3)
            v[axis] = sgn
            dirs.append(v)
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):
                dirs.append(np.array([sx, sy, sz]) / np.sqrt(3))
    for (i, j) in ((0, 1), (0, 2), (1, 2)):
        for si in (1, -1):
            for sj in (1, -1):
                v = np.zeros(3)
                v[i], v[j] = si, sj
                dirs.append(v / np.sqrt(2))
    return np.array(dirs[:24])


def main():
    G = orientations()                                     # (24, 3) true gravity, in g
    raw = G @ M_true.T + b_true + rng.normal(0, noise, G.shape)
    np.savetxt(HERE / "accel_readings.csv", np.hstack([G, raw]), delimiter=",",
               header="gx,gy,gz,raw_x,raw_y,raw_z", comments="", fmt="%.4f")

    # Naive conversion from the datasheet: 1000 counts per g, no offset
    naive = raw / 1000.0
    err_naive = np.linalg.norm(naive - G, axis=1)

    # Least squares: [raw, 1] @ C = G, where C is 4x3 (K transposed stacked on c)
    Xh = np.hstack([raw, np.ones((len(raw), 1))])          # homogeneous coordinates again
    C, ssr, rank, sv = np.linalg.lstsq(Xh, G, rcond=None)
    K, c = C[:3].T, C[3]
    fixed = raw @ K.T + c
    err_fit = np.linalg.norm(fixed - G, axis=1)

    print("design matrix shape:", Xh.shape, " rank:", rank, " cond:", f"{np.linalg.cond(Xh):.3g}")
    print("K (counts -> g), times 1000:\n", K * 1000)
    print("c (g):", c)
    print("recovered M = inv(K):\n", np.linalg.inv(K))
    print("recovered bias = -inv(K) c:", -np.linalg.inv(K) @ c)
    print(f"naive error: mean {err_naive.mean()*1000:.1f} mg, max {err_naive.max()*1000:.1f} mg")
    print(f"fitted error: mean {err_fit.mean()*1000:.2f} mg, max {err_fit.max()*1000:.2f} mg")
    print("magnitudes naive (first 6):", np.linalg.norm(naive, axis=1)[:6])
    print("magnitudes fitted (first 6):", np.linalg.norm(fixed, axis=1)[:6])
    # a new reading the fit has never seen: sensor lying flat, z up
    g_new = np.array([0.0, 0.0, 1.0])
    r_new = M_true @ g_new + b_true + rng.normal(0, noise, 3)
    print("new raw:", r_new, " naive:", r_new / 1000, " calibrated:", K @ r_new + c)
    plot(err_naive, err_fit)
    return G, naive, fixed


def plot(err_naive, err_fit):
    """Figure 19: per-reading error before and after calibration."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"svg.fonttype": "none", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    idx = np.arange(1, len(err_naive) + 1)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.5, 2.8))
    a1.bar(idx, err_naive * 1000, color="#dc2626")
    a1.set_xlabel("orientation")
    a1.set_ylabel("error (mg)")
    a1.set_title("naive: 1000 counts per g", fontsize=11)
    a2.bar(idx, err_fit * 1000, color="#16a34a")
    a2.set_xlabel("orientation")
    a2.set_title("after least squares", fontsize=11)
    fig.tight_layout()
    out = HERE.parent / "figures" / "fig14_calibration.svg"
    fig.savefig(out, format="svg", facecolor="white")
    print("wrote", out.name)


if __name__ == "__main__":
    main()
