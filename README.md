# LinearAlgebraPE — The "Pro Enough" Guide to Linear Algebra

A friendly, practical, zero-gatekeeping introduction to linear algebra for students and young engineers: matrices as motions of space, a worked example for every idea, and Python (NumPy + SymPy) to check it, ending with a from-scratch 3D wireframe renderer, a sensor calibration, SVD image compression and PCA.

## Files in This Repository

- **[`pro-enough-linear-algebra-guide.md`](pro-enough-linear-algebra-guide.md)** — Full Markdown source (math, figures, Mermaid diagrams, exercises).
- **[`pro-enough-linear-algebra-guide.html`](pro-enough-linear-algebra-guide.html)** — Standalone, offline, print-ready HTML handout.
- **[`pro-enough-linear-algebra-guide.pdf`](pro-enough-linear-algebra-guide.pdf)** — Ready-to-share PDF version.
- **[`figures/`](figures/)** — SVG figures; `make_figures.py` regenerates figures 1–10, and the Project Wireframe scripts in `code/` make the rest.
- **[`code/`](code/)** — Every worked example as a runnable script (`part1_vectors.py` … `part6_applications.py`), the Project Wireframe programs (`wireframe.py`, `calibrate.py`, `svd_compress.py`, `pca_scan.py`), their data (`accel_readings.csv`, `pca_data.csv`), and `answers.py`, which checks Appendix D.

## What's Inside

1. **Part 1: Foundations** — Why linear algebra (90-second history from the *Nine Chapters* to GPUs), setting up `uv`, NumPy and SymPy, vectors as arrows and lists, length, the dot product (angles, projection, cosine similarity), the cross product, span, independence, basis and dimension.
2. **Part 2: Matrices as Transformations** — Columns as images of the basis, the transformation zoo (rotate, scale, shear, reflect, project), multiplication as composition and why order matters, determinants as area scaling, inverses, and change of basis.
3. **Part 3: Solving Systems** — Row, column and matrix pictures, Gaussian elimination and LU, RREF and solution sets, rank, nullity and the four fundamental subspaces.
4. **Part 4: Eigenvalues, Orthogonality and the SVD** — Eigenvalues, diagonalization and Fibonacci, Markov chains and PageRank, stability of dynamical systems, Gram–Schmidt and QR, least squares, symmetric matrices and the spectral theorem, the SVD and low-rank approximation, PCA, and numerical reality (floating point, conditioning, never invert).
5. **Part 5: Project Wireframe** — A running project: a 3D wireframe renderer in NumPy (homogeneous coordinates, 4×4 transforms, a look-at camera, perspective, SVG output, animation and composition order), then least-squares calibration of a 3-axis accelerometer, SVD image compression, and recovering a noisy 3D scan's orientation with PCA.
6. **Part 6: Applications and Troubleshooting** — Robot-arm kinematics and Jacobians, circuits as $A^\mathsf{T}CA$, embeddings, attention and recommendations, the "My matrices misbehave, now what?" playbook, and where to go next.
7. **Appendix A:** Cheat sheet (vectors, matrices, solvers, subspaces, decompositions, eigenvalues, least squares, graphics, Greek letters).
8. **Appendix B:** A–Z glossary.
9. **Appendix C:** Where to learn more (books, courses, docs, tools, communities).
10. **Appendix D:** Answers to every Try It Yourself problem.

## Try the Code

```bash
uv run --no-project --with numpy --with sympy --with scipy python code/part4_eigen_svd.py
uv run --no-project --with numpy python code/wireframe.py
uv run --no-project --with numpy --with matplotlib python code/calibrate.py
uv run --no-project --with numpy --with matplotlib python code/svd_compress.py
uv run --no-project --with numpy python code/pca_scan.py
uv run --no-project --with numpy --with sympy --with scipy python code/answers.py
uv run --no-project --with numpy --with matplotlib python figures/make_figures.py
```

Run them from the repository root (`part4_eigen_svd.py` writes `code/pca_data.csv`, which `make_figures.py` reads).

## Build

```bash
~/Claude/pe-guides-kit/.venv/bin/python ~/Claude/pe-guides-kit/build_guide.py pro-enough-linear-algebra-guide.md
```

Writes the `.html` and `.pdf` next to the Markdown (math rendered by MathJax, diagrams by Mermaid, both at build time).

## Read It Online

The latest edition of this guide, and the rest of the series, is free at **[proenough.com/guides](https://proenough.com/guides/)**.

## Suggest a Change

Corrections and improvements are welcome. [Open an issue](../../issues/new/choose) to flag a mistake, or send a pull request that edits `pro-enough-linear-algebra-guide.md` (the HTML and PDF are rebuilt after merging). See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the details.

## License

© 2026 Sam Posten, ProEnough LLC. Licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see [`LICENSE`](LICENSE)). You're free to read, print, share, and adapt it, including for classes and workshops, as long as you credit "Sam Posten, ProEnough LLC (proenough.com)" and share adapted versions under the same license.
