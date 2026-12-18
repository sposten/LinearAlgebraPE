# The "Pro Enough" Guide to Linear Algebra

**By Sam Posten, ProEnough LLC** · [proenough.com](https://proenough.com) · Edition 1.0 (December 2026) · Free under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

Welcome! If you're a student or an early-career engineer, linear algebra probably arrived as a semester of row-reducing matrices by hand, with nobody quite explaining why anyone would want to. Then you opened a graphics engine, a robotics library, a machine-learning paper or a circuit simulator and found the same matrices everywhere, doing all the real work. This guide connects those two experiences.

Here is the whole subject in one sentence: **linear algebra is the mathematics of things that add and scale, and of the transformations that respect adding and scaling.** Arrows in space, pixels in an image, forces on a bridge, currents in a circuit, ratings in a recommendation engine and the word vectors inside a large language model all add and scale. A matrix is a machine that moves those things around in a way that keeps straight lines straight. Once you see a matrix as a *motion of space* rather than a grid of numbers, most of the subject stops being bookkeeping and starts being pictures.

You don't need to be a mathematician to use it well. You need to be **Pro Enough**: able to picture what a matrix does, set up a problem as $A\mathbf{x} = \mathbf{b}$, push small cases through by hand, let NumPy do the big ones, and smell when an answer is nonsense (wrong shape, wrong order, a matrix that is secretly almost singular). Where this guide gives you the engineer's version of an idea instead of the full proof, it says so and points to where the proof lives.

The layout follows how the ideas build. **Part 1** sets up your tools and builds vectors: adding, scaling, length, dot and cross products, span, independence and basis. **Part 2** treats matrices as transformations: rotations, shears and projections, multiplication as composition, determinants, inverses and change of basis. **Part 3** solves systems of equations with elimination, pivots, rank and the four fundamental subspaces. **Part 4** is the power tools: eigenvalues, Markov chains, orthogonality, least squares, the spectral theorem, the SVD, PCA, and the numerical reality of doing all this in floating point. **Part 5** is one running project, **"Project Wireframe"**: you'll build a tiny 3D wireframe renderer from scratch in about a hundred lines of NumPy (model, transform, camera, perspective, SVG output), then use least squares to calibrate a 3-axis accelerometer, the SVD to compress an image, and PCA to find the orientation of a noisy 3D scan. **Part 6** tours robotics, circuits and the linear algebra inside LLMs and recommenders, then gives you the "My matrices misbehave, now what?" playbook. The appendices are a formula sheet, a glossary, a reading list, and answers to every exercise.

**Prerequisites:** high-school algebra, and a little trigonometry (sine and cosine of an angle) from Part 2 on. *The "Pro Enough" Guide to Trigonometry* covers the trig; calculus is not needed except in two short asides.

*Last updated: December 2026. The mathematics here doesn't change, but Python library versions and their defaults do, so double-check install commands and function signatures against the current NumPy and SymPy documentation.*

---

## Part 1: Foundations: Vectors and the Space They Live In

### 1. Why Linear Algebra? (And the 90-Second History Lesson)

#### Why You'll Actually Use It

Here is an honest list of places linear algebra shows up in an engineer's week:

- **Graphics and games.** Every vertex in every 3D frame is multiplied by a 4×4 matrix (often several) to get from the model to your screen. A GPU is, to a first approximation, a machine for doing that very fast.
- **Robotics and drones.** Where is the gripper, given the joint angles? Which way is the drone pointing? Chains of rotation matrices answer both.
- **Machine learning and LLMs.** A neural network layer is a matrix multiply followed by a simple nonlinearity. Word meanings become vectors, similarity becomes a dot product, and attention is a few matrix products and a softmax.
- **Data and statistics.** Fitting a line (or a plane, or a model with 50 inputs) is least squares. Finding the main directions of variation in a dataset is PCA, which is an eigenvalue problem.
- **Circuits and networks.** Kirchhoff's laws turn a resistor network into a system of linear equations; a circuit simulator solves one at every time step.
- **Physics and engineering.** Stress, inertia, quantum states and vibration modes all live in matrices and their eigenvectors.

The word *linear* is the key. A function $T$ is linear if it respects adding and scaling: $T(\mathbf{u} + \mathbf{v}) = T(\mathbf{u}) + T(\mathbf{v})$ and $T(c\mathbf{u}) = c\,T(\mathbf{u})$. That sounds restrictive, and it is, which is exactly why it's so useful. Linear problems can be solved completely, fast and reliably, by methods that scale to millions of unknowns. So engineers do a remarkable thing: they take a messy nonlinear world and approximate it, piece by piece, with linear problems they can solve. Calculus says every smooth curve looks like a line if you zoom in enough; linear algebra is what you do with all those lines.

#### The 90-Second Origin Story

1. **Ancient China: elimination on a counting board.** Chapter 8 of *The Nine Chapters on the Mathematical Art*, compiled over several centuries and complete by around the first century CE, solves systems of equations by arranging coefficients in a rectangular array of counting rods and combining columns. That is elimination, roughly two thousand years before it got a European name.
2. **1600s to 1800s: determinants and Gauss.** Leibniz and Seki Takakazu (independently, in Germany and Japan) worked with determinants in the late 1600s. Gauss used systematic elimination for least-squares problems in astronomy and geodesy in the early 1800s, and the method has carried his name ever since.
3. **1840s to 1850s: vectors and matrices get names.** Hamilton invented quaternions in 1843 to handle rotations in 3D; Grassmann's 1844 work described vector spaces of any dimension, decades before anyone was ready for it. Sylvester coined the word *matrix* in 1850, and Cayley's 1858 memoir defined matrix addition, multiplication and inverses as an algebra of their own.
4. **Late 1800s to 1930s: the big decompositions.** Beltrami (1873) and Jordan (1874) independently found the singular value decomposition. Gibbs and Heaviside turned quaternion ideas into the dot and cross products engineers use. In 1936 Eckart and Young showed that chopping the SVD gives the best low-rank approximation of a matrix, the idea behind Section 26.
5. **1940s onward: computers.** Solving linear systems was one of the first jobs given to electronic computers, and numerical linear algebra became its own field. Libraries called BLAS and LAPACK (1970s through 1990s) became the engines inside MATLAB, NumPy, R and nearly every scientific tool you'll touch. Today GPUs built for graphics, and now for AI, are essentially matrix-multiplication accelerators.

The thread running through all of it: every generation found a new thing that adds and scales, and the same toolkit worked again.

> **Try It Yourself (2 mins):** A game character stands at position $(2, 5)$ and moves with velocity $(3, -1)$ units per second. Where is it after 4 seconds? Write the answer as "start plus 4 times velocity", and notice you just did your first linear combination.

---

### 2. Setting Up Your Linear Algebra Lab

Linear algebra by hand builds intuition; linear algebra by computer catches your arithmetic slips and handles the 1000×1000 cases. You want both from the start.

#### The Tools and What Each Is For

| Tool | What it does | Use it for |
| :--- | :--- | :--- |
| **Python 3** | The glue language | Every code example in this guide |
| **NumPy** | Fast arrays and `numpy.linalg` (solve, eig, svd, lstsq) | All numeric work |
| **SymPy** | Exact symbolic math (a computer algebra system, CAS) | Exact row reduction, fractions, characteristic polynomials |
| **SciPy** | More linear algebra (`scipy.linalg`), sparse matrices | LU and QR factorizations, big sparse systems |
| **matplotlib** | Plotting | Seeing what a transformation does |
| **Desmos / GeoGebra** | Free graphing in the browser (both have matrix tools) | Dragging vectors around to build intuition |
| **Wolfram Alpha** | Free web answer engine | Checking a determinant or inverse in seconds |

MATLAB and its free cousin GNU Octave are also excellent and common in universities and industry; Julia is a strong modern option. This guide uses Python because you'll meet it everywhere else.

#### One Command to Get Going

If you don't have a terminal you're comfortable with yet, *The "Pro Enough" New User's Guide to Linux* covers that, and *The "Pro Enough" Guide to Python* covers the language. The easiest way to get Python plus libraries without fighting your system is **`uv`**, a fast Python package and project manager. Install it once (see `docs.astral.sh/uv`), then:

```bash
# Run any script with the libraries it needs, no virtual-env fuss:
uv run --no-project --with numpy --with sympy --with matplotlib python my_script.py

# Or open a Jupyter notebook with the same libraries:
uv run --no-project --with jupyterlab --with numpy --with sympy --with matplotlib jupyter lab
```

Every script in this guide's `code/` folder runs that way. The examples were tested with NumPy 2.5 and SymPy 1.14; anything from NumPy 2.0 on should behave the same.

#### Your First Check

Solve the system $2x + y = 3$, $x + 3y = 5$ two ways:

```python
import numpy as np
import sympy as sp

A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
b = np.array([3.0, 5.0])
print(np.linalg.solve(A, b))          # numeric, floating point

M = sp.Matrix([[2, 1, 3],
               [1, 3, 5]])            # augmented matrix [A | b]
print(M.rref())                        # exact row reduction
```

```text
[0.8 1.4]
(Matrix([
[1, 0, 4/5],
[0, 1, 7/5]]), (0, 1))
```

NumPy gives you floats; SymPy gives you exact fractions ($x = 4/5$, $y = 7/5$) plus the list of pivot columns `(0, 1)`, which will mean something by Part 3. Use SymPy to check hand work, NumPy for real data.

> [!TIP]
> **Work small examples by hand first, then check with code.** A disagreement means either an arithmetic slip or a misunderstanding, and both are worth finding. Keep the matrices tiny (2×2, 3×3) when learning; the ideas are identical at 1000×1000.

> **Try It Yourself (5 mins):** Install `uv` and run the code above. Then change `b` to `[1, 2]` (and the last column of `M` to match) and solve again. Check your answer by plugging it back into both equations.

---

### 3. Vectors: Arrows and Lists

A vector has two personalities, and being fluent in linear algebra mostly means switching between them without thinking.

#### Personality 1: An Arrow

To a physicist or a game developer, a vector is an **arrow**: a length and a direction. A velocity of 3 m/s east and 1 m/s north is an arrow. It doesn't matter where you draw it; slide it anywhere and it's the same vector. When we want to describe a *point*, we draw the arrow from the origin to that point.

#### Personality 2: A List of Numbers

To a programmer or a statistician, a vector is an **ordered list of numbers**. The arrow above is $(3, 1)$. A pixel color is $(255, 128, 0)$. A house listing might be (square feet, bedrooms, age in years, price). A 768-number list might describe the meaning of a word. Nobody can draw a 768-dimensional arrow, but every rule from the 2D and 3D pictures still works on the list.

We usually write vectors as bold lowercase letters, and stand them up as **columns**:

$$
\mathbf{v} = \begin{pmatrix} 3 \\ 1 \end{pmatrix}, \qquad
\mathbf{w} = \begin{pmatrix} 1 \\ 2 \end{pmatrix}.
$$

The numbers are the **components** (or coordinates). The set of all lists of $n$ real numbers is called $\mathbb{R}^n$ ("R n"): $\mathbb{R}^2$ is the plane, $\mathbb{R}^3$ is space, $\mathbb{R}^{768}$ is where word embeddings live. The number $n$ is the **dimension**.

Plain numbers, as opposed to vectors, are called **scalars**, because their main job in this subject is to scale vectors.

#### Vectors in NumPy

```python
import numpy as np
v = np.array([3.0, 1.0])
print(v, v.shape, v.ndim)       # [3. 1.] (2,) 1
col = v.reshape(2, 1)           # an explicit 2x1 column
print(col.shape)                # (2, 1)
```

Notice the shape `(2,)`. A 1D NumPy array is neither a row nor a column; it's just a list, and NumPy figures out which way to stand it up from context. That's convenient 95% of the time and the source of most confusing bugs the other 5% (Section 39 has the details). When you need a definite column, reshape to `(n, 1)`.

#### Points vs Vectors: A Distinction Worth Keeping

A **point** is a location; a **vector** is a displacement. Point minus point is a vector (how to get from one to the other). Point plus vector is a point. Point plus point is meaningless (what is Boston plus Chicago?). Both are stored as lists of numbers, so the computer won't stop you from adding two points, but your geometry will be wrong. Part 5 introduces *homogeneous coordinates*, a clever trick that makes the computer keep track of the difference for you.

> **Try It Yourself (3 mins):** Predict the `.shape` of each, then check in Python: `np.array([1, 2, 3])`, `np.array([[1, 2, 3]])`, and `np.array([[1], [2], [3]])`. Which one is a row, which a column, and which is neither?

---

### 4. Adding, Scaling and Measuring Vectors

#### Adding: Tip to Tail

To add two vectors, add their components: $(3, 1) + (1, 2) = (4, 3)$. As arrows: put the tail of $\mathbf{w}$ at the tip of $\mathbf{v}$, and the sum runs from the start of $\mathbf{v}$ to the end of $\mathbf{w}$. Do it in the other order and you trace the other two sides of a parallelogram and land in the same place, which is why $\mathbf{v} + \mathbf{w} = \mathbf{w} + \mathbf{v}$.

Physically: walk 3 blocks east and 1 north, then 1 east and 2 north; you end up 4 east and 3 north of where you started.

#### Scaling: Stretch, Shrink, Flip

Multiplying by a scalar multiplies every component: $2\mathbf{v} = (6, 2)$, same direction, twice as long. $-1 \cdot \mathbf{v} = (-3, -1)$ points the opposite way. $0.5\,\mathbf{v}$ is half as long. Subtraction is adding a flipped vector: $\mathbf{v} - \mathbf{w} = (2, -1)$, which is the arrow from the tip of $\mathbf{w}$ to the tip of $\mathbf{v}$.

![Left panel: vectors v equals (3, 1) and w equals (1, 2) drawn from the origin, with dashed copies forming a parallelogram whose diagonal is v plus w equals (4, 3). Right panel: v, 2v, half of v and minus v on one line through the origin.](figures/fig01_add_scale.svg)

*Figure 1. Left: adding tip to tail gives the diagonal of a parallelogram. Right: scaling stretches, shrinks or flips a vector but never turns it off its line.*

#### Length (the Norm)

The length of a vector comes straight from Pythagoras:

$$
\|\mathbf{v}\| = \sqrt{v_1^2 + v_2^2 + \cdots + v_n^2}.
$$

For $\mathbf{v} = (3, 1)$: $\|\mathbf{v}\| = \sqrt{9 + 1} = \sqrt{10} \approx 3.162$. In 3D it's the same formula with three terms, and in 768 dimensions it's the same formula with 768 terms. This is called the **Euclidean norm** or **2-norm**. (Other norms exist: the 1-norm adds absolute values, "taxicab distance"; you'll meet it in machine learning.)

The **distance** between two points is the length of their difference. From $\mathbf{p} = (1, 2, 2)$ to $\mathbf{q} = (4, 6, 2)$: $\mathbf{q} - \mathbf{p} = (3, 4, 0)$, length $\sqrt{9 + 16} = 5$.

A **unit vector** has length 1. Divide any nonzero vector by its length to get one pointing the same way; this is called **normalizing**:

$$
\hat{\mathbf{v}} = \frac{\mathbf{v}}{\|\mathbf{v}\|} = \frac{(3, 1)}{\sqrt{10}} \approx (0.9487,\ 0.3162).
$$

Unit vectors are pure direction. Game engines normalize constantly: a "forward" direction, a surface normal, a light direction.

```python
v, w = np.array([3.0, 1.0]), np.array([1.0, 2.0])
print(v + w, 2 * v, v - w)          # [4. 3.] [6. 2.] [ 2. -1.]
print(np.linalg.norm(v))            # 3.1622776601683795
print(v / np.linalg.norm(v))        # [0.9487 0.3162]
p, q = np.array([1.0, 2, 2]), np.array([4.0, 6, 2])
print(np.linalg.norm(q - p))        # 5.0
```

> [!NOTE]
> **The rules are boring on purpose.** Vector addition is commutative and associative, scaling distributes over addition, there's a zero vector and every vector has a negative. Any collection of objects that obeys those rules is called a **vector space**, and everything in this guide works for it: polynomials, audio signals, images and quantum states all qualify. That's why one subject covers so much ground.

> **Try It Yourself (4 mins):** Let $\mathbf{u} = (2, -1, 2)$. (a) Find $\|\mathbf{u}\|$ by hand. (b) Find the unit vector in the direction of $\mathbf{u}$. (c) Compute $3\mathbf{u} - (1, 1, 1)$. Check all three with NumPy.

---

### 5. The Dot Product: Angles, Projections and Similarity

If you learn one operation in this guide by heart, make it this one. The dot product is how linear algebra measures angles, shadows and similarity, and it is the single most common operation inside a neural network.

#### The Definition

Multiply matching components and add:

$$
\mathbf{v} \cdot \mathbf{w} = v_1 w_1 + v_2 w_2 + \cdots + v_n w_n.
$$

For $\mathbf{v} = (3, 1)$ and $\mathbf{w} = (1, 2)$: $\mathbf{v}\cdot\mathbf{w} = 3 + 2 = 5$. The answer is a scalar, not a vector. Note also that $\mathbf{v}\cdot\mathbf{v} = \|\mathbf{v}\|^2$.

#### The Geometry: Angles

The same number has a geometric meaning:

$$
\mathbf{v} \cdot \mathbf{w} = \|\mathbf{v}\|\,\|\mathbf{w}\|\cos\theta,
$$

where $\theta$ is the angle between the arrows. (Why these agree is the law of cosines in disguise; *The "Pro Enough" Guide to Trigonometry* has that law.) Rearranged, it gives you the angle between any two vectors in any dimension:

$$
\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\,\|\mathbf{w}\|} = \frac{5}{\sqrt{10}\sqrt{5}} = \frac{5}{\sqrt{50}} \approx 0.7071,
$$

so $\theta = 45°$. The sign alone is already useful:

| Dot product | Angle | Meaning |
| :--- | :--- | :--- |
| Positive | Less than 90° | Pointing roughly the same way |
| Zero | Exactly 90° | **Orthogonal** (perpendicular) |
| Negative | More than 90° | Pointing roughly opposite ways |

A game uses exactly this test to decide whether an enemy is in front of or behind the player: dot the player's facing direction with the vector to the enemy and check the sign. Back-face culling in a renderer is the same test with a surface normal and the direction to the camera.

#### Projection: The Shadow of One Vector on Another

The **projection** of $\mathbf{w}$ onto $\mathbf{v}$ is the shadow $\mathbf{w}$ casts on the line through $\mathbf{v}$ when the light shines perpendicular to that line:

$$
\operatorname{proj}_{\mathbf{v}}\mathbf{w} = \frac{\mathbf{w}\cdot\mathbf{v}}{\mathbf{v}\cdot\mathbf{v}}\,\mathbf{v}.
$$

For our pair: $\frac{5}{10}(3, 1) = (1.5, 0.5)$. The leftover piece $\mathbf{w} - \operatorname{proj}_{\mathbf{v}}\mathbf{w} = (-0.5, 1.5)$ is perpendicular to $\mathbf{v}$: check, $(-0.5)(3) + (1.5)(1) = 0$. So any vector splits into a part *along* a direction and a part *perpendicular* to it. That split is the seed of least squares (Section 24), Gram–Schmidt (Section 23) and every "component of force along the ramp" problem in physics.

![The vector w equals (1, 2) and the line through v equals (3, 1). A dashed perpendicular drops from the tip of w to the point (1.5, 0.5) on that line; the projection is drawn in red and the perpendicular residual in green, with a right-angle mark.](figures/fig02_projection.svg)

*Figure 2. Projecting $\mathbf{w}$ onto $\mathbf{v}$. The residual (green) is perpendicular to $\mathbf{v}$, which is what makes the projection the closest point on the line.*

#### Similarity: The Dot Product as a Vibe Check

Normalize both vectors first and the dot product is just $\cos\theta$, a number from $-1$ to $1$ called **cosine similarity**. It ignores length and compares direction only. Rate three friends' food tastes as (spicy, sweet, crunchy) on a 1 to 5 scale: Alex $(5, 1, 4)$, Sam $(4, 2, 5)$, Jordan $(1, 5, 1)$.

```python
def cos_sim(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

alex, sam, jordan = np.array([5., 1, 4]), np.array([4., 2, 5]), np.array([1., 5, 1])
print(cos_sim(alex, sam))     # 0.966  -> very similar tastes
print(cos_sim(alex, jordan))  # 0.416  -> not so much
```

Search engines, recommendation systems and LLM embedding lookups do exactly this, with vectors of hundreds or thousands of components and millions of items (Section 38).

In NumPy, `v @ w` and `np.dot(v, w)` both compute the dot product of 1D arrays. **`v * w` does not**: it multiplies component by component and returns a vector. That one is in the troubleshooting section for a reason.

> **Try It Yourself (5 mins):** (a) Find the angle between $(1, 1, 0)$ and $(1, 0, 1)$ by hand. (b) Project $(2, 3)$ onto $(1, 0)$ and then onto $(1, 1)$. (c) Check that each residual is perpendicular to the direction you projected onto.

---

### 6. The Cross Product (3D Only)

The dot product takes two vectors and returns a number. The **cross product** takes two vectors in 3D and returns a third vector perpendicular to both. It only exists in three dimensions (there's a 7D oddity mathematicians enjoy, but you'll never need it), and it's the workhorse of 3D graphics and mechanics.

#### The Formula

$$
\mathbf{a} \times \mathbf{b} =
\begin{pmatrix}
a_2 b_3 - a_3 b_2 \\
a_3 b_1 - a_1 b_3 \\
a_1 b_2 - a_2 b_1
\end{pmatrix}.
$$

A memory trick: for the first component, cover up the first row and take the "criss-cross" of what's left; the second component follows the cycle $3 \to 1$, and the third $1 \to 2$. Or just let `np.cross` do it.

Worked example: $\mathbf{a} = (1, 2, 3)$, $\mathbf{b} = (4, 5, 6)$:

$$
\mathbf{a}\times\mathbf{b} = (2\cdot 6 - 3\cdot 5,\ 3\cdot 4 - 1\cdot 6,\ 1\cdot 5 - 2\cdot 4) = (-3,\ 6,\ -3).
$$

Check perpendicularity: $(-3)(1) + 6(2) + (-3)(3) = 0$ and $(-3)(4) + 6(5) + (-3)(6) = 0$. Both zero, as promised.

#### What It Means

- **Direction:** perpendicular to both inputs, chosen by the **right-hand rule**: point your right hand's fingers along $\mathbf{a}$, curl them toward $\mathbf{b}$, and your thumb points along $\mathbf{a}\times\mathbf{b}$. So $\hat{\mathbf{x}}\times\hat{\mathbf{y}} = \hat{\mathbf{z}}$, and swapping the order flips the sign: $\mathbf{b}\times\mathbf{a} = -(\mathbf{a}\times\mathbf{b})$.
- **Length:** $\|\mathbf{a}\times\mathbf{b}\| = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$, which is the **area of the parallelogram** the two vectors span. For our example, $\|(-3, 6, -3)\| = \sqrt{54} \approx 7.348$, so the triangle with sides $\mathbf{a}$ and $\mathbf{b}$ has area about $3.674$.
- Parallel vectors have a zero cross product, since there's no parallelogram.

#### Where You'll Use It

- **Surface normals.** A triangle with corners $P_0, P_1, P_2$ has normal $(P_1 - P_0)\times(P_2 - P_0)$. Every lighting calculation in a renderer starts here, and the right-hand rule (corner order) decides which side of the triangle is the "front".
- **Torque and angular momentum.** $\boldsymbol{\tau} = \mathbf{r}\times\mathbf{F}$: the force times the lever arm, pointing along the axis it would twist around (*The "Pro Enough" Guide to Physics* covers this).
- **Building a camera frame.** Given a forward direction and an "up" hint, two cross products give you a full right/up/forward set of axes. You'll do exactly that in Section 31.

```python
a, b = np.array([1., 2, 3]), np.array([4., 5, 6])
n = np.cross(a, b)
print(n, n @ a, n @ b)              # [-3.  6. -3.] 0.0 0.0
print(np.linalg.norm(n) / 2)        # 3.674..., triangle area
```

> [!CAUTION]
> **Handedness is a convention, and tools disagree.** OpenGL-style math is traditionally right-handed; Direct3D, Unity and Unreal use left-handed coordinate systems by default. The cross product formula doesn't change, but what "front-facing" or "clockwise" means does. When normals come out pointing inward, check handedness and vertex order first.

> **Try It Yourself (4 mins):** Compute $(1, 1, 0)\times(0, 1, 1)$ by hand, check that it's perpendicular to both inputs, and find the area of the parallelogram the two vectors span.

---

### 7. Linear Combinations and Span

#### Everything Is a Recipe

A **linear combination** of vectors is any sum of scaled copies: $a\mathbf{v} + b\mathbf{w}$ for some scalars $a$ and $b$. That's it: the two operations from Section 4, together. And it's the single most important pattern in the subject. A color on your screen is a linear combination of red, green and blue. A chord is a linear combination of pure tones. A position in a game is "start plus time times velocity". A neural-network neuron computes a linear combination of its inputs before anything else happens.

The natural question: **which vectors can I make?** With $\mathbf{v} = (3, 1)$ and $\mathbf{w} = (1, 2)$, can I make $(7, 4)$? We need

$$
a\begin{pmatrix}3\\1\end{pmatrix} + b\begin{pmatrix}1\\2\end{pmatrix} = \begin{pmatrix}7\\4\end{pmatrix}
\quad\Longleftrightarrow\quad
\begin{aligned} 3a + b &= 7 \\ a + 2b &= 4 \end{aligned}
$$

From the first, $b = 7 - 3a$; substitute: $a + 14 - 6a = 4$, so $a = 2$, $b = 1$. Check: $2(3, 1) + 1(1, 2) = (7, 4)$. Notice what just happened: **asking "is this a linear combination?" is the same as solving a system of linear equations.** That equivalence is the bridge between this part and Part 3.

#### Span: Everywhere the Recipes Reach

The **span** of a set of vectors is the set of *all* their linear combinations: every place you can reach by scaling and adding them.

- The span of one nonzero vector is a **line** through the origin.
- The span of two vectors that don't lie on the same line is a **plane** through the origin. In 2D, that's the whole plane: $(3, 1)$ and $(1, 2)$ can reach every point in $\mathbb{R}^2$.
- The span of two vectors that *do* lie on the same line, like $(1, 2)$ and $(2, 4)$, is still just that line. The second vector added nothing new.
- In 3D, three vectors that don't all lie in one plane span all of space.

A span always contains the origin (take all coefficients zero) and is always flat: a point, line, plane or higher-dimensional "flat" through the origin. These flat sets through the origin are called **subspaces**, and they're the stage on which everything in Part 3 happens.

```python
v, w = np.array([3.0, 1.0]), np.array([1.0, 2.0])
coef = np.linalg.solve(np.column_stack([v, w]), [7.0, 4.0])
print(coef)                          # [2. 1.]
```

`np.column_stack` stands $\mathbf{v}$ and $\mathbf{w}$ side by side as the columns of a matrix, and `solve` finds the recipe. You've just met the column picture of a matrix, which is the subject of Part 2.

> **Try It Yourself (5 mins):** (a) Write $(1, 5)$ as a combination of $(1, 1)$ and $(1, -1)$. (b) Is $(2, 4, 7)$ in the span of $(1, 0, 1)$ and $(0, 1, 1)$? Explain in one sentence what the answer means geometrically.

---

### 8. Linear Independence, Basis and Dimension

#### Redundancy

In 3D, take $\mathbf{a} = (1, 0, 1)$, $\mathbf{b} = (0, 1, 1)$ and $\mathbf{c} = (1, 1, 2)$. Three vectors in 3D should span all of space, right? But $\mathbf{c} = \mathbf{a} + \mathbf{b}$. It's redundant: anything you can make with all three, you can make with just $\mathbf{a}$ and $\mathbf{b}$. All three lie in one plane, and their span is that plane, not space.

A set of vectors is **linearly independent** if none of them is a combination of the others. The tidy formal version: the only way to make zero,

$$
c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \cdots + c_k\mathbf{v}_k = \mathbf{0},
$$

is with all the $c_i = 0$. If some other recipe makes zero (like $1\cdot\mathbf{a} + 1\cdot\mathbf{b} - 1\cdot\mathbf{c} = \mathbf{0}$), the set is **linearly dependent**: at least one vector is dead weight.

An analogy: a set of directions to give a delivery driver. "North" and "east" are independent; "northeast" adds no new places you can reach, so the trio north, east, northeast is dependent.

Quick tests: two vectors are dependent exactly when one is a multiple of the other. Any set containing the zero vector is dependent. More than $n$ vectors in $\mathbb{R}^n$ are always dependent (four vectors in 3D can't all be needed). For anything bigger, let the computer count with **rank**, the number of independent columns, which Part 3 explains properly:

```python
M = np.column_stack([[1, 0, 1], [0, 1, 1], [1, 1, 2]])
print(np.linalg.matrix_rank(M))     # 2  -> dependent, they span a plane
M2 = np.column_stack([[1, 0, 1], [0, 1, 1], [1, 1, 0]])
print(np.linalg.matrix_rank(M2))    # 3  -> independent, they span space
```

#### Basis: The Minimal Complete Toolkit

A **basis** of a space is a set of vectors that is both:

1. **Spanning:** you can make every vector in the space, and
2. **Independent:** no vector is redundant.

So a basis is the smallest complete set of building blocks. Given a basis, every vector has **exactly one** recipe, and the coefficients in that recipe are its **coordinates** in that basis.

The **standard basis** of $\mathbb{R}^3$ is $\mathbf{e}_1 = (1, 0, 0)$, $\mathbf{e}_2 = (0, 1, 0)$, $\mathbf{e}_3 = (0, 0, 1)$ (also written $\hat{\mathbf{x}}, \hat{\mathbf{y}}, \hat{\mathbf{z}}$ or $\hat{\imath}, \hat{\jmath}, \hat{k}$). The vector $(4, -2, 7)$ is literally $4\mathbf{e}_1 - 2\mathbf{e}_2 + 7\mathbf{e}_3$, which is why the coordinates look like the vector itself. But $(3, 1)$ and $(1, 2)$ are also a perfectly good basis for the plane, and in that basis the point $(7, 4)$ has coordinates $(2, 1)$, as you found in Section 7. Same point, different description. Choosing a *good* basis for a problem is one of the most powerful moves in applied math: it's the whole idea behind eigenvectors (Section 19), Fourier analysis and PCA (Section 27).

#### Dimension

Every basis of a given space has the same number of vectors. That number is the space's **dimension**. A line through the origin has dimension 1, a plane 2, $\mathbb{R}^n$ has dimension $n$. The set of polynomials of degree at most 2, $a + bx + cx^2$, has basis $\{1, x, x^2\}$ and dimension 3, which is a hint that "vector" means much more than "arrow".

```mermaid
flowchart LR
  A["A set of vectors"] --> B{"Do they span the space?"}
  B -- "no" --> C["Too few or in a flat: add vectors"]
  B -- "yes" --> D{"Are they independent?"}
  D -- "no" --> E["Redundant: remove one"]
  D -- "yes" --> F["A basis: count = dimension"]
```

*Figure 3. A basis is the sweet spot between "can't reach everything" and "has spare parts".*

> **Try It Yourself (5 mins):** Are $(1, 2, 3)$, $(4, 5, 6)$ and $(7, 8, 9)$ linearly independent? Guess first, then check with `matrix_rank`. If they're dependent, find the recipe that writes the third as a combination of the first two.

## Part 2: Matrices as Transformations

### 9. Matrices: Machines That Move Space

A matrix is a rectangular grid of numbers, and most courses start there: rows, columns, entries $a_{ij}$. All true, and about as illuminating as describing a song as a list of air pressures. The idea that makes everything click is this: **a matrix is a function that moves vectors, and its columns tell you where the basis vectors land.**

#### The Columns Are the Whole Story

Take

$$
A = \begin{pmatrix} 2 & 1 \\ 1 & 3 \end{pmatrix}.
$$

Multiply it by the standard basis vectors and you get its columns back: $A\mathbf{e}_1 = (2, 1)$ and $A\mathbf{e}_2 = (1, 3)$. Now any vector $\mathbf{x} = (x_1, x_2)$ is the recipe $x_1\mathbf{e}_1 + x_2\mathbf{e}_2$, and because $A$ is linear it must send it to the *same recipe* applied to where $\mathbf{e}_1$ and $\mathbf{e}_2$ went:

$$
A\mathbf{x} = x_1\begin{pmatrix}2\\1\end{pmatrix} + x_2\begin{pmatrix}1\\3\end{pmatrix}.
$$

That's the **column picture of matrix–vector multiplication**: $A\mathbf{x}$ is a linear combination of the columns of $A$, with the entries of $\mathbf{x}$ as the weights. For $\mathbf{x} = (1, 1)$, $A\mathbf{x} = (2, 1) + (1, 3) = (3, 4)$. For $\mathbf{x} = (2, -1)$: $2(2, 1) - (1, 3) = (3, -1)$.

The same answer comes out of the **row picture** you may have been taught: each output entry is the dot product of a row of $A$ with $\mathbf{x}$. Row 1 is $(2, 1)\cdot(1, 1) = 3$; row 2 is $(1, 3)\cdot(1, 1) = 4$. Both pictures are correct and you'll want both. The row picture is how you compute by hand; the column picture is how you *think*.

#### What "Linear" Looks Like

Draw a square grid, apply a matrix to every point, and look. You'll always see three things:

1. The origin stays put.
2. Straight lines stay straight.
3. Parallel, evenly spaced grid lines stay parallel and evenly spaced.

The grid gets rotated, stretched, sheared or flipped, but never bent. That's what linear means geometrically, and it's why you can describe the whole transformation with just the images of the basis vectors: once you know where one grid cell goes, you know where every cell goes.

#### Shapes and Sizes

A matrix with $m$ rows and $n$ columns is "$m$ by $n$" ($m\times n$). It takes vectors with $n$ components and returns vectors with $m$ components, so it's a function from $\mathbb{R}^n$ to $\mathbb{R}^m$. A $3\times 2$ matrix takes 2D vectors to 3D (embedding a plane in space); a $2\times 3$ matrix takes 3D vectors to 2D (like a camera flattening a scene onto a screen, which is exactly what you'll build in Part 5).

```python
A = np.array([[2.0, 1.0],
              [1.0, 3.0]])
print(A @ np.array([1.0, 1.0]))     # [3. 4.]
print(A[:, 0], A[:, 1])             # the columns: [2. 1.] [1. 3.]
print(A.shape)                      # (2, 2)
```

In NumPy, `@` is matrix multiplication. `A[:, 0]` is column 0 and `A[0, :]` (or `A[0]`) is row 0. NumPy counts from zero; math books count from one. You will forget this at least once.

> **Try It Yourself (4 mins):** (a) Compute $\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}1\\-1\end{pmatrix}$ with both the row picture and the column picture. (b) Write down the matrix that sends $\mathbf{e}_1$ to $(2, 0)$ and $\mathbf{e}_2$ to $(1, 1)$, without doing any arithmetic.

---

### 10. The Transformation Zoo

Five families of 2D transformations cover most of what you'll meet in graphics, robotics and data work. For each one, the trick is the same: ask where $\mathbf{e}_1$ and $\mathbf{e}_2$ go, and write those as columns.

#### Rotation

Rotating counterclockwise by angle $\theta$ sends $\mathbf{e}_1 = (1, 0)$ to $(\cos\theta, \sin\theta)$ and $\mathbf{e}_2 = (0, 1)$ to $(-\sin\theta, \cos\theta)$ (draw it; the second is the first turned another 90°). So

$$
R(\theta) = \begin{pmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{pmatrix}.
$$

$R(30°)\,\mathbf{e}_1 = (0.866, 0.5)$, and $R(90°) = \begin{pmatrix}0&-1\\1&0\end{pmatrix}$ sends $(3, 1)$ to $(-1, 3)$. Rotations keep lengths and angles; matrices like that are called **orthogonal**, and they get their own section later. (*The "Pro Enough" Guide to Trigonometry* has the unit-circle background if those sines and cosines feel shaky.)

#### Scaling

$\begin{pmatrix} s_x & 0 \\ 0 & s_y \end{pmatrix}$ stretches by $s_x$ horizontally and $s_y$ vertically. A **diagonal matrix** like this is the simplest possible transformation: each axis is handled independently. Equal factors ($s_x = s_y$) zoom uniformly; unequal factors squash circles into ellipses.

#### Shear

$\begin{pmatrix} 1 & k \\ 0 & 1 \end{pmatrix}$ leaves $\mathbf{e}_1$ alone and tips $\mathbf{e}_2$ over to $(k, 1)$. Squares become parallelograms with the same base and height, like pushing the top of a deck of cards sideways. Italic fonts are (roughly) a shear of upright ones.

#### Reflection

$\begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}$ flips across the $x$-axis: $(3, 1) \mapsto (3, -1)$. $\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$ flips across the line $y = x$ by swapping coordinates. Reflections turn a left hand into a right hand, which will show up as a negative determinant in Section 12.

#### Projection

$\begin{pmatrix} 1 & 0 \\ 0 & 0 \end{pmatrix}$ flattens everything onto the $x$-axis: $(x, y) \mapsto (x, 0)$. Projection onto the line through a unit vector $\mathbf{u}$ is the matrix $\mathbf{u}\mathbf{u}^\mathsf{T}$ (that's Section 5's projection formula written as a matrix). For the line $y = x$, $\mathbf{u} = (1, 1)/\sqrt2$ and

$$
P = \begin{pmatrix} 0.5 & 0.5 \\ 0.5 & 0.5 \end{pmatrix}, \qquad P\begin{pmatrix}3\\1\end{pmatrix} = \begin{pmatrix}2\\2\end{pmatrix}.
$$

Projecting twice is the same as projecting once ($P^2 = P$): once you're on the line, you stay. Projections destroy information (many points land on the same spot), so you can't undo them. Keep that in mind for Section 13.

![Six panels each showing a light grey square grid, its image under a 2D matrix as a blue grid, and a red letter F shape. Panels: identity, rotation by 30 degrees, scaling by 1.5 and 0.6, shear with k equals 0.8, reflection across the x-axis, and projection onto the x-axis where the F collapses to a line.](figures/fig03_zoo.svg)

*Figure 4. The transformation zoo. The letter F is there because it has no symmetry: you can see rotation, mirroring and squashing at a glance.*

```python
def R(deg):
    t = np.radians(deg)                 # numpy trig wants radians
    return np.array([[np.cos(t), -np.sin(t)],
                     [np.sin(t),  np.cos(t)]])

print(R(30) @ [1, 0])                   # [0.866 0.5  ]
print(R(90) @ [3, 1])                   # [-1.  3.]
u = np.array([1, 1]) / np.sqrt(2)
P = np.outer(u, u)                      # u u^T, projection onto y = x
print(P @ [3, 1])                       # [2. 2.]
```

> [!WARNING]
> **Degrees vs radians.** `np.cos(30)` is the cosine of 30 *radians*. Convert with `np.radians` (or `np.deg2rad`). A rotation that looks "random" is almost always this bug.

> **Try It Yourself (5 mins):** (a) Write the matrix that rotates by 90° counterclockwise and apply it to $(2, 1)$. (b) Write the matrix that reflects across the $x$-axis. (c) Check by multiplication that the projection onto the $x$-axis satisfies $P^2 = P$.

---

### 11. Matrix Multiplication Is Composition

#### The Rule, and Where It Comes From

If $B$ moves space and then $A$ moves the result, the combined motion is another linear transformation, so it has a matrix. We call that matrix $AB$, and it's defined so that

$$
(AB)\mathbf{x} = A(B\mathbf{x}).
$$

Read right to left, like function composition $f(g(x))$: **$AB$ means "do $B$ first, then $A$".** To find its columns, push each column of $B$ through $A$: column $j$ of $AB$ is $A$ times column $j$ of $B$. In entry form that's the familiar rule, entry $(i, j)$ of $AB$ is row $i$ of $A$ dotted with column $j$ of $B$:

$$
\begin{pmatrix} a & b \\ c & d \end{pmatrix}
\begin{pmatrix} e & f \\ g & h \end{pmatrix}
=
\begin{pmatrix} ae + bg & af + bh \\ ce + dg & cf + dh \end{pmatrix}.
$$

#### Order Matters

Let $S = \begin{pmatrix}1&1\\0&1\end{pmatrix}$ (shear) and $R = R(90°) = \begin{pmatrix}0&-1\\1&0\end{pmatrix}$. Then

$$
SR = \begin{pmatrix}1&-1\\1&0\end{pmatrix}, \qquad RS = \begin{pmatrix}0&-1\\1&1\end{pmatrix}.
$$

Different. Rotate-then-shear sends $\mathbf{e}_1$ to $(1, 1)$; shear-then-rotate sends it to $(0, 1)$. In general **$AB \neq BA$**. You already know this from life: putting on socks then shoes is not the same as shoes then socks. In code, mixing up the order is the most common transform bug in graphics and robotics, and Section 32 shows what it looks like on screen.

![Two panels. Left: the F shape after rotating 90 degrees then shearing. Right: after shearing then rotating 90 degrees. The two results face different directions and have different slants.](figures/fig04_order.svg)

*Figure 5. Same two matrices, different order, different result.*

Some pairs do commute: two rotations of the plane ($R(30°)R(60°) = R(90°) = R(60°)R(30°)$), two diagonal scalings, any matrix with the identity. But never assume it.

What *is* always true: multiplication is **associative**, $(AB)C = A(BC)$. That's why a graphics pipeline can multiply model, view and projection matrices together once and then apply the single combined matrix to a million vertices, instead of three matrices to each vertex.

#### Shapes Must Match

An $m\times n$ matrix times an $n\times p$ matrix gives an $m\times p$ matrix; the inner sizes must agree. A $2\times 3$ times a $3\times 2$ is $2\times 2$, while the same two in the other order give a $3\times 3$:

```python
B = np.array([[1, 2, 0], [0, 1, 3]])      # 2x3
C = np.array([[1, 0], [2, 1], [0, 4]])    # 3x2
print(B @ C)          # [[ 5  2] [ 2 13]]          (2x2)
print((C @ B).shape)  # (3, 3)
```

When NumPy says `matmul: Input operand 1 has a mismatch in its core dimension`, write the shapes side by side and check the inner pair.

#### The Identity and the Transpose

The **identity matrix** $I$ has ones on the diagonal and zeros elsewhere; it does nothing ($I\mathbf{x} = \mathbf{x}$, $AI = IA = A$). In NumPy, `np.eye(n)`.

The **transpose** $A^\mathsf{T}$ flips a matrix over its diagonal: rows become columns. A column vector's transpose is a row, which lets us write the dot product as a matrix product: $\mathbf{v}\cdot\mathbf{w} = \mathbf{v}^\mathsf{T}\mathbf{w}$. The transpose of a product reverses the order: $(AB)^\mathsf{T} = B^\mathsf{T}A^\mathsf{T}$. A matrix equal to its own transpose is **symmetric**; those are special enough to get Section 25. In NumPy, `A.T`.

#### Four Ways to See a Product

| View | What it says | When it helps |
| :--- | :--- | :--- |
| Dot products | Entry $(i,j)$ = row $i$ of $A$ · column $j$ of $B$ | Computing by hand |
| Columns | Each column of $AB$ is $A$ times a column of $B$ | Transforming many vectors at once |
| Rows | Each row of $AB$ is a row of $A$ times $B$ | Data matrices (one sample per row) |
| Outer products | $AB = \sum_k (\text{column } k \text{ of } A)(\text{row } k \text{ of } B)$ | Low-rank ideas, the SVD |

> **Try It Yourself (5 mins):** Let $A = \begin{pmatrix}1&2\\0&1\end{pmatrix}$ and $B = \begin{pmatrix}0&1\\1&0\end{pmatrix}$. Compute $AB$ and $BA$ by hand, describe in words what $B$ does, and check with NumPy.

---

### 12. Determinants: How Much Space Gets Stretched

#### The Idea

Apply a $2\times 2$ matrix to the unit square. It lands on a parallelogram spanned by the two columns. The **determinant** is that parallelogram's area, with a sign:

- $|\det A|$ is the factor by which the transformation scales *every* area (every grid cell grows by the same factor, because the grid stays even).
- The sign says whether orientation survives. Positive: counterclockwise stays counterclockwise. Negative: the plane got flipped, like a mirror image.
- **Zero**: the square was flattened onto a line or a point. Space got squashed down a dimension, and that's the single most important thing a determinant can tell you.

In 3D, the determinant is the signed volume of the parallelepiped (slanted box) spanned by the three columns, and the same three bullets apply.

#### The Formulas

For $2\times 2$:

$$
\det\begin{pmatrix} a & b \\ c & d \end{pmatrix} = ad - bc.
$$

For our usual $A = \begin{pmatrix}2&1\\1&3\end{pmatrix}$: $\det A = 6 - 1 = 5$, so $A$ multiplies every area by 5. Check the zoo: the shear has determinant $1\cdot 1 - 1\cdot 0 = 1$ (it slides but doesn't change area: same base, same height). Any rotation has $\cos^2\theta + \sin^2\theta = 1$. The reflection has $-1$. The projection has $0$.

![The unit square in grey and its image under A equals (2, 1; 1, 3), a blue parallelogram with corners at the origin, (2, 1), (3, 4) and (1, 3). The parallelogram is labeled area 5.](figures/fig05_det_area.svg)

*Figure 6. The determinant of $A$ is the area of the parallelogram its columns span: here 5.*

For $3\times 3$, expand along the first row (**cofactor expansion**), alternating signs:

$$
\det\begin{pmatrix} a & b & c \\ d & e & f \\ g & h & i \end{pmatrix}
= a(ei - fh) - b(di - fg) + c(dh - eg).
$$

Worked example:

$$
\det\begin{pmatrix} 2 & 0 & 1 \\ 1 & 3 & 2 \\ 1 & 1 & 2 \end{pmatrix}
= 2(6 - 2) - 0 + 1(1 - 3) = 8 - 2 = 6.
$$

For anything bigger, don't expand by hand; the work grows like $n!$. Computers instead eliminate to a triangular matrix (Part 3), whose determinant is just the product of its diagonal.

#### The Rules Worth Knowing

- $\det(AB) = \det A \cdot \det B$. Scale areas by 5, then by 1, and you've scaled by 5. This one rule explains most of the others.
- $\det(A^{-1}) = 1/\det A$, and $\det(A^\mathsf{T}) = \det A$.
- Swapping two rows flips the sign; multiplying a row by $c$ multiplies the determinant by $c$; adding a multiple of one row to another changes nothing.
- $\det A = 0$ exactly when the columns are linearly dependent, exactly when $A$ has no inverse.

```python
print(np.linalg.det(A))                     # 5.000000000000001
print(sp.Matrix([[2,0,1],[1,3,2],[1,1,2]]).det())   # 6, exact
```

That trailing `...0001` is floating point, not a mistake; Section 28 explains it. The practical consequence: **never test `np.linalg.det(A) == 0` to decide whether a matrix is singular.** A near-singular matrix can have a tiny-looking or a huge-looking determinant depending only on its scale. Use the condition number or rank instead (Section 28).

> [!NOTE]
> **Where determinants show up in practice.** Change-of-variables in multivariable integrals (the Jacobian determinant of multivariable calculus), testing whether a point is left or right of a line in computational geometry (the sign of a $2\times 2$ determinant), and the characteristic polynomial in Section 19. In day-to-day numerical work you'll rarely compute one directly.

> **Try It Yourself (5 mins):** (a) Find $\det\begin{pmatrix}3&1\\2&4\end{pmatrix}$. (b) Find $\det\begin{pmatrix}1&2&3\\4&5&6\\7&8&10\end{pmatrix}$ by cofactor expansion. (c) Use a determinant to find the area of the triangle with corners $(0, 0)$, $(4, 1)$ and $(1, 3)$.

---

### 13. Inverses: Undoing a Transformation

#### The Idea

If $A$ moves space, $A^{-1}$ moves it back: $A^{-1}A = AA^{-1} = I$. A rotation by 30° is undone by a rotation by $-30°$. A scaling by 2 is undone by a scaling by $\tfrac12$. A shear by $k$ is undone by a shear by $-k$.

A projection can't be undone. Once $(3, 1)$ and $(3, 5)$ have both been flattened to $(3, 0)$, no matrix can tell which one you started from. That's the general rule: **a square matrix has an inverse exactly when it doesn't squash space**, which means exactly when $\det A \neq 0$, exactly when its columns are independent. Such a matrix is called **invertible** or **nonsingular**; the other kind is **singular**.

#### The 2×2 Formula

$$
\begin{pmatrix} a & b \\ c & d \end{pmatrix}^{-1} = \frac{1}{ad - bc}\begin{pmatrix} d & -b \\ -c & a \end{pmatrix}.
$$

Swap the diagonal, negate the off-diagonal, divide by the determinant. You can see the singular case right in the formula: divide by zero. For $A = \begin{pmatrix}2&1\\1&3\end{pmatrix}$,

$$
A^{-1} = \frac15\begin{pmatrix} 3 & -1 \\ -1 & 2 \end{pmatrix} = \begin{pmatrix} 0.6 & -0.2 \\ -0.2 & 0.4 \end{pmatrix}.
$$

Check one entry of $AA^{-1}$: row 1 of $A$ times column 1 of $A^{-1}$ is $2(0.6) + 1(-0.2) = 1$. Good. For bigger matrices, the inverse comes from elimination (Section 16), and you'll almost never write it down.

#### Rules

- $(AB)^{-1} = B^{-1}A^{-1}$. The **socks-and-shoes rule**: to undo "socks then shoes", take off the shoes first.
- $(A^\mathsf{T})^{-1} = (A^{-1})^\mathsf{T}$.
- For a rotation, $R^{-1} = R^\mathsf{T}$. Undoing a rotation is free: just transpose. This is true of every orthogonal matrix, and graphics code uses it constantly to invert camera matrices.

```python
print(np.linalg.inv(A))                          # [[ 0.6 -0.2] [-0.2  0.4]]
print(sp.Matrix([[2, 1], [1, 3]]).inv())         # exact fractions
print(np.allclose(np.linalg.inv(R(30)), R(30).T))   # True
np.linalg.inv(np.array([[1.0, 2.0], [2.0, 4.0]]))   # LinAlgError: Singular matrix
```

#### Solving vs Inverting

The inverse gives a formula for solving $A\mathbf{x} = \mathbf{b}$: $\mathbf{x} = A^{-1}\mathbf{b}$. It's a fine formula on paper and a bad algorithm on a computer. Computing $A^{-1}$ and then multiplying is slower and less accurate than solving directly with elimination, which is what `np.linalg.solve(A, b)` does. Section 28 shows the accuracy difference with real numbers. The rule of thumb that will serve you for your whole career: **if you see `inv(A) @ b` in code, replace it with `solve(A, b)`.**

> **Try It Yourself (4 mins):** (a) Invert $\begin{pmatrix}4&7\\2&6\end{pmatrix}$ by the formula and check by multiplying. (b) Which of these is invertible, and why: $\begin{pmatrix}1&2\\2&4\end{pmatrix}$ or $\begin{pmatrix}1&2\\2&5\end{pmatrix}$?

---

### 14. Change of Basis: Same Vector, New Coordinates

#### Why Bother

The standard axes are just one choice. A robot arm has its own frame at every joint. A camera has a frame where "forward" is the $z$-axis. A tilted ramp has a natural frame along and perpendicular to its surface. A dataset has a natural frame along its directions of greatest spread. Problems that look messy in standard coordinates often become trivial in the right basis, so you need to translate between them fluently.

#### Coordinates in Another Basis

Put the new basis vectors in the columns of a matrix $P$. A vector with coordinates $\mathbf{c}$ in the new basis is, in standard coordinates,

$$
\mathbf{x} = P\mathbf{c} \qquad\text{and so}\qquad \mathbf{c} = P^{-1}\mathbf{x}.
$$

The first equation is just "the recipe $\mathbf{c}$ applied to the basis vectors". With basis $(3, 1), (1, 2)$, the point $\mathbf{x} = (7, 4)$ has $\mathbf{c} = (2, 1)$, as Section 7 found. In code, `np.linalg.solve(P, x)`.

A common confusion: $P$ converts *from* new coordinates *to* standard ones. If your result comes out in the wrong frame, you probably needed $P^{-1}$ (or $P^\mathsf{T}$, if the basis is orthonormal).

#### The Same Transformation in a New Basis

Now the powerful part. Reflection across the line $y = x$ is, in standard coordinates, $F = \begin{pmatrix}0&1\\1&0\end{pmatrix}$. Fine, but not obviously a reflection. Switch to the basis $\mathbf{b}_1 = (1, 1)$ (along the mirror) and $\mathbf{b}_2 = (1, -1)$ (perpendicular to it). The reflection leaves $\mathbf{b}_1$ alone and flips $\mathbf{b}_2$. So in the new basis it's simply

$$
P^{-1}FP = \begin{pmatrix} 1 & 0 \\ 0 & -1 \end{pmatrix}, \qquad P = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}.
$$

Read $P^{-1}FP$ right to left: convert new coordinates to standard ($P$), apply the transformation ($F$), convert back ($P^{-1}$). Two matrices related this way, $B = P^{-1}AP$, are called **similar**: they're the same transformation described in different coordinates. They share the things that don't depend on description: determinant, trace (the sum of the diagonal), rank and eigenvalues.

```python
F = np.array([[0.0, 1.0], [1.0, 0.0]])
P = np.column_stack([[1.0, 1.0], [1.0, -1.0]])
print(np.linalg.inv(P) @ F @ P)     # [[ 1.  0.] [ 0. -1.]]
```

That diagonal result is a preview. The basis that makes a transformation diagonal is made of its **eigenvectors**, and finding it is the subject of Section 19.

```mermaid
flowchart LR
  C["coordinates in new basis (c)"] -- "multiply by P" --> X["standard coordinates (x)"]
  X -- "apply A" --> AX["A x (standard)"]
  AX -- "multiply by P inverse" --> C2["result in new basis"]
  C -. "the shortcut: B = P^-1 A P" .-> C2
```

*Figure 7. Change of basis as a round trip. The shortcut matrix $B$ does the whole trip in one step.*

> **Try It Yourself (5 mins):** Use the basis $\mathbf{b}_1 = (1, 1)$, $\mathbf{b}_2 = (1, -1)$. (a) Find the coordinates of $(5, 1)$ in this basis. (b) Projection onto the line $y = x$ keeps $\mathbf{b}_1$ and kills $\mathbf{b}_2$; write its matrix in the new basis, then convert it to standard coordinates with $PBP^{-1}$ and compare with Section 10.

## Part 3: Solving Systems of Equations

### 15. Systems of Linear Equations: Three Pictures

Systems of linear equations are where linear algebra earns its keep. A circuit simulator, a structural analysis, a curve fit, a game physics solver and a Google-scale ranking all reduce, at their core, to "solve $A\mathbf{x} = \mathbf{b}$". Before solving anything, it pays to see the problem three ways.

Take

$$
\begin{aligned}
x + 2y &= 5 \\
3x - y &= 1.
\end{aligned}
$$

#### Picture 1: Rows (Intersecting Lines)

Each equation is a line in the plane. The solution is the point on both lines, here $(1, 2)$. In 3D, each equation in three unknowns is a plane, and you're looking for where three planes meet. Beyond 3D you can't draw it, but the idea holds: each equation is a flat "hyperplane" and the solution is their intersection.

#### Picture 2: Columns (Mixing a Recipe)

Read the same system as a question about linear combinations:

$$
x\begin{pmatrix}1\\3\end{pmatrix} + y\begin{pmatrix}2\\-1\end{pmatrix} = \begin{pmatrix}5\\1\end{pmatrix}.
$$

Which amounts of the two column vectors mix to make the target? Answer: 1 of the first and 2 of the second. This is Section 7 again, and it's the picture that generalizes best. It says immediately that $A\mathbf{x} = \mathbf{b}$ **has a solution exactly when $\mathbf{b}$ is in the span of the columns of $A$**.

#### Picture 3: The Matrix Equation

Pack the coefficients into a matrix and the system becomes one equation, $A\mathbf{x} = \mathbf{b}$:

$$
\begin{pmatrix} 1 & 2 \\ 3 & -1 \end{pmatrix}\begin{pmatrix} x \\ y \end{pmatrix} = \begin{pmatrix} 5 \\ 1 \end{pmatrix}.
$$

Geometrically: which input vector does the transformation $A$ send to $\mathbf{b}$? If $A$ is invertible, exactly one. If $A$ squashes space, then either nothing lands on $\mathbf{b}$ or a whole line (or plane) of inputs does.

#### Only Three Things Can Happen

| Outcome | Row picture (2D) | Column picture |
| :--- | :--- | :--- |
| **Exactly one solution** | Lines cross at one point | Columns independent, $\mathbf{b}$ in their span |
| **No solution** | Parallel lines | $\mathbf{b}$ is outside the span of the columns |
| **Infinitely many** | Same line twice | Columns dependent, $\mathbf{b}$ in their span |

There is never "exactly two" solutions to a linear system: if $\mathbf{x}_1$ and $\mathbf{x}_2$ both work, so does every point on the line through them. Linearity is strict that way.

![Three panels of two lines each. Left: lines x plus 2y equals 5 and 3x minus y equals 1 cross at (1, 2), marked with a dot. Middle: two parallel lines with no intersection, labeled no solution. Right: two equations drawn as the same line, labeled infinitely many solutions.](figures/fig06_three_cases.svg)

*Figure 8. The row picture of the three possible outcomes.*

```python
A = np.array([[1.0, 2.0], [3.0, -1.0]])
b = np.array([5.0, 1.0])
print(np.linalg.solve(A, b))          # [1. 2.]
print(1 * A[:, 0] + 2 * A[:, 1])      # [5. 1.]  column-picture check
```

> **Try It Yourself (5 mins):** (a) Solve $x + y = 3$, $x - y = 1$ by drawing the two lines and by NumPy. (b) Without solving, say how many solutions each pair has: $\{2x + 4y = 6,\ x + 2y = 3\}$ and $\{2x + 4y = 6,\ x + 2y = 4\}$.

---

### 16. Gaussian Elimination by Hand

#### The Idea

Elimination is the algorithm behind nearly every linear solver. The plan: use each equation to knock one variable out of the equations below it, until the system is **upper triangular** (a staircase), then solve from the bottom up. Three legal moves never change the solution set:

1. **Replace** a row by itself plus a multiple of another row.
2. **Swap** two rows.
3. **Scale** a row by a nonzero number.

We work on the **augmented matrix** $[A \mid \mathbf{b}]$, the coefficients with the right-hand side tacked on, so we don't keep rewriting $x$, $y$ and $z$.

#### Worked Example

$$
\begin{aligned}
2x + y - z &= 8 \\
-3x - y + 2z &= -11 \\
-2x + y + 2z &= -3
\end{aligned}
\qquad\longrightarrow\qquad
\left(\begin{array}{rrr|r}
2 & 1 & -1 & 8 \\
-3 & -1 & 2 & -11 \\
-2 & 1 & 2 & -3
\end{array}\right)
$$

**Step 1: clear column 1 below the pivot.** The **pivot** is the 2 in the top-left. Add $\tfrac32$ of row 1 to row 2, and add row 1 to row 3:

$$
\left(\begin{array}{rrr|r}
2 & 1 & -1 & 8 \\
0 & \tfrac12 & \tfrac12 & 1 \\
0 & 2 & 1 & 5
\end{array}\right)
$$

**Step 2: clear column 2 below the next pivot** ($\tfrac12$). Subtract 4 times row 2 from row 3:

$$
\left(\begin{array}{rrr|r}
2 & 1 & -1 & 8 \\
0 & \tfrac12 & \tfrac12 & 1 \\
0 & 0 & -1 & 1
\end{array}\right)
$$

**Step 3: back substitution.** Bottom row: $-z = 1$, so $z = -1$. Middle row: $\tfrac12 y + \tfrac12(-1) = 1$, so $y = 3$. Top row: $2x + 3 - (-1) = 8$, so $x = 2$. The solution is $(2, 3, -1)$; plug it into all three original equations to check.

A bonus: the determinant of a triangular matrix is the product of its diagonal, and replacements don't change determinants. So $\det A = 2 \cdot \tfrac12 \cdot (-1) = -1$, for free.

#### What Computers Actually Do

Two upgrades turn hand elimination into an industrial algorithm:

- **Partial pivoting.** Before clearing a column, swap up the row with the *largest* entry in that column. Dividing by tiny pivots amplifies rounding errors; dividing by big ones keeps them small. A zero pivot would force a swap anyway.
- **LU decomposition.** Record the multipliers you used. They form a lower-triangular matrix $L$, and what's left is the upper-triangular $U$, so $PA = LU$ where $P$ records the row swaps. (SciPy states it as $A = PLU$, with its $P$ the transpose of this one; same information.) Once you have $L$ and $U$, solving for a new right-hand side $\mathbf{b}$ costs only two cheap triangular solves. That's how a circuit simulator handles thousands of time steps with the same matrix.

```python
import scipy.linalg as sla
A = np.array([[2., 1, -1], [-3, -1, 2], [-2, 1, 2]])
b = np.array([8., -11, -3])
print(np.linalg.solve(A, b))       # [ 2.  3. -1.]
P, L, U = sla.lu(A)                # A = P @ L @ U
print(U)                           # first pivot is -3: the biggest in column 1
```

```text
[ 2.  3. -1.]
[[-3.     -1.      2.    ]
 [ 0.      1.6667  0.6667]
 [ 0.      0.      0.2   ]]
```

Notice the library chose $-3$ as the first pivot, not 2. That's partial pivoting at work. Different route, same answer.

Elimination on an $n\times n$ system costs about $\tfrac23 n^3$ arithmetic operations. Double $n$ and the work grows eightfold. A 1000×1000 dense solve takes a fraction of a second on a laptop; a million-unknown problem only works because real-world matrices are usually **sparse** (mostly zeros), and sparse solvers skip the zeros (`scipy.sparse.linalg`).

> [!TIP]
> **Hand elimination checklist.** Write the augmented matrix. Work column by column, left to right. Keep fractions exact. After each step, check that the rows you didn't touch are unchanged. Always verify the final answer in the *original* equations, not the reduced ones.

> **Try It Yourself (8 mins):** Solve by elimination, then check with `np.linalg.solve`:
> $$x + y + z = 6, \qquad 2y + 5z = -4, \qquad 2x + 5y - z = 27.$$

---

### 17. Row Echelon Form, Pivots and Solution Sets

Square systems with one solution are the friendly case. Real problems often have more unknowns than equations, redundant equations, or contradictory ones. **Reduced row echelon form** (RREF) sorts all of those out mechanically.

#### RREF

Keep eliminating, now also *above* each pivot, and scale each pivot to 1. The result is RREF:

- Each nonzero row starts with a 1 (its pivot), further right than the pivot above it.
- Each pivot is the only nonzero entry in its column.
- Any all-zero rows sit at the bottom.

Every matrix has exactly one RREF, so it's a fingerprint you can compare. Columns with pivots correspond to **pivot variables**; columns without are **free variables**, which you can set to anything.

#### Worked Example: Infinitely Many Solutions

$$
\begin{aligned}
x_1 + 2x_2 + x_3 + x_4 &= 4 \\
2x_1 + 4x_2 + 3x_3 + x_4 &= 9 \\
x_1 + 2x_2 + 2x_3 \phantom{{}+x_4} &= 5
\end{aligned}
$$

SymPy does the row reduction exactly:

```python
Ab = sp.Matrix([[1, 2, 1, 1, 4],
                [2, 4, 3, 1, 9],
                [1, 2, 2, 0, 5]])
R, pivots = Ab.rref()
print(R, pivots)
```

```text
Matrix([[1, 2, 0, 2, 3], [0, 0, 1, -1, 1], [0, 0, 0, 0, 0]]) (0, 2)
```

Pivots in columns 0 and 2 (that's $x_1$ and $x_3$; SymPy counts from zero), so $x_2$ and $x_4$ are free. The bottom row is all zeros: one equation was redundant (row 1 minus row 2 plus row 3 is zero). Reading the RREF rows back as equations:

$$
x_1 = 3 - 2x_2 - 2x_4, \qquad x_3 = 1 + x_4.
$$

In vector form, with free parameters $s = x_2$ and $t = x_4$:

$$
\mathbf{x} =
\underbrace{\begin{pmatrix}3\\0\\1\\0\end{pmatrix}}_{\text{particular}}
+ s\begin{pmatrix}-2\\1\\0\\0\end{pmatrix}
+ t\begin{pmatrix}-2\\0\\1\\1\end{pmatrix}.
$$

This shape is universal: **every solution = one particular solution + anything from the null space.** The two direction vectors solve $A\mathbf{x} = \mathbf{0}$; adding them to a solution can't change $A\mathbf{x}$. The solution set is a 2D plane floating in 4D, parallel to the null space and shifted off the origin by the particular solution.

#### Worked Example: No Solution

Change the last right-hand side from 5 to 6 and the RREF gets a row reading $[0\ 0\ 0\ 0 \mid 1]$, which says $0 = 1$. That's the unmistakable signature of an **inconsistent** system: some combination of the equations contradicts the others. In the row picture, the planes miss each other; in the column picture, $\mathbf{b}$ is outside the column space.

```mermaid
flowchart LR
  S["Row reduce [A | b] to RREF"] --> Q1(["A row [0 ... 0 | nonzero]?"])
  Q1 -- "yes" --> N["No solution (inconsistent)"]
  Q1 -- "no" --> Q2(["Any free variables?"])
  Q2 -- "no" --> U["Exactly one solution"]
  Q2 -- "yes" --> I["Infinitely many: particular + null space"]
```

*Figure 9. Reading the answer off the RREF.*

> [!NOTE]
> **RREF is for understanding, not for computing.** It's perfect with exact arithmetic (SymPy, small integer matrices) and fragile in floating point, where "is this entry zero or just $10^{-17}$?" has no clean answer. For numerical work, use `solve`, `lstsq`, `matrix_rank` and the SVD, all of which handle near-zeros with explicit tolerances.

> **Try It Yourself (6 mins):** Find all solutions of $x + 2y + 3z = 4$, $2x + 4y + 7z = 9$. Write the answer as particular solution plus null space, and check it with `sp.linsolve`.

---

### 18. Rank, Nullity and the Four Fundamental Subspaces

#### Rank: The True Size of a Matrix

The **rank** of a matrix is the number of pivots in its echelon form. Equivalently, and more meaningfully, it's:

- the number of independent columns,
- the number of independent rows (always the same number, which is a small miracle),
- the dimension of the space the transformation's outputs fill up.

A $1000\times 1000$ matrix of rank 3 is a fraud: it looks huge but it squashes everything into a 3D subspace, and you could store it with a few thousand numbers instead of a million. That observation powers image compression and recommendation engines (Sections 26 and 38). A square $n\times n$ matrix with rank $n$ is **full rank**, which is yet another way of saying invertible.

#### The Four Fundamental Subspaces

Gilbert Strang, whose free MIT OpenCourseWare lectures have introduced a great many students to this subject, built his teaching around four subspaces that every $m\times n$ matrix $A$ of rank $r$ carries:

| Subspace | What it is | Lives in | Dimension |
| :--- | :--- | :--- | :--- |
| **Column space** $C(A)$ | All outputs $A\mathbf{x}$: the reachable $\mathbf{b}$'s | $\mathbb{R}^m$ | $r$ |
| **Null space** $N(A)$ | All inputs with $A\mathbf{x} = \mathbf{0}$: what gets crushed | $\mathbb{R}^n$ | $n - r$ |
| **Row space** $C(A^\mathsf{T})$ | Span of the rows | $\mathbb{R}^n$ | $r$ |
| **Left null space** $N(A^\mathsf{T})$ | All $\mathbf{y}$ with $\mathbf{y}^\mathsf{T}A = \mathbf{0}$: combinations of rows that vanish | $\mathbb{R}^m$ | $m - r$ |

Two facts tie them together, and they're the "big picture" of this whole part:

1. **The rank–nullity theorem:** $\text{rank} + \text{nullity} = n$, the number of columns. Every input dimension either survives (into the column space) or gets crushed (into the null space). Nothing is lost track of.
2. **Orthogonality:** the row space is perpendicular to the null space, and the column space is perpendicular to the left null space. (If $A\mathbf{x} = \mathbf{0}$, then every row dotted with $\mathbf{x}$ is zero; that's literally what the equation says.)

```mermaid
flowchart LR
  subgraph IN["Inputs R^n"]
    RS["Row space (dim r)"]
    NS["Null space (dim n - r)"]
  end
  subgraph OUT["Outputs R^m"]
    CS["Column space (dim r)"]
    LN["Left null space (dim m - r)"]
  end
  RS -- "A maps one-to-one" --> CS
  NS -- "A sends to zero" --> Z["0"]
```

*Figure 10. What $A$ does with its four subspaces. The row space maps perfectly onto the column space; the null space is crushed; the left null space is the part of the output space $A$ can never reach.*

#### The Example from Section 17, Fully Dissected

For $A = \begin{pmatrix}1&2&1&1\\2&4&3&1\\1&2&2&0\end{pmatrix}$ ($m = 3$, $n = 4$), SymPy reports:

```python
A = Ab[:, :4]
print(A.rank())                              # 2
print([v.T for v in A.nullspace()])          # [-2,1,0,0], [-2,0,1,1]
print([v.T for v in A.T.nullspace()])        # [1,-1,1]
```

- Rank 2, so the column space is a plane in $\mathbb{R}^3$ and the row space is a plane in $\mathbb{R}^4$.
- Nullity $4 - 2 = 2$: the two free-variable directions from Section 17. Rank plus nullity is 4.
- Left null space dimension $3 - 2 = 1$, spanned by $(1, -1, 1)$: row 1 minus row 2 plus row 3 is zero.

That last vector is quietly useful. Since $\mathbf{y}^\mathsf{T}A = \mathbf{0}$, any reachable $\mathbf{b}$ must satisfy $\mathbf{y}^\mathsf{T}\mathbf{b} = 0$, so $b_1 - b_2 + b_3 = 0$. Our original $\mathbf{b} = (4, 9, 5)$ gives $4 - 9 + 5 = 0$: solvable. The modified $(4, 9, 6)$ gives 1: not solvable. **The left null space is the list of consistency checks.** In circuits it encodes Kirchhoff's laws; in sensor networks it flags measurements that can't all be true at once.

> **Try It Yourself (6 mins):** For $A = \begin{pmatrix}1&2\\2&4\\3&6\end{pmatrix}$, find the rank, a basis for each of the four subspaces, and check that the dimensions add up as the table says.

## Part 4: Eigenvalues, Orthogonality and the SVD

### 19. Eigenvalues and Eigenvectors: Directions That Don't Turn

#### The Idea

Apply a matrix to every vector in the plane and watch. Almost every vector gets knocked off its line: it ends up pointing somewhere new. But a few special directions survive. Vectors along them get stretched, shrunk or flipped, but stay on the same line through the origin. Those are the **eigenvectors** ("eigen" is German for "own" or "characteristic"), and the stretch factors are the **eigenvalues**:

$$
A\mathbf{v} = \lambda\mathbf{v}, \qquad \mathbf{v} \neq \mathbf{0}.
$$

Why care? Because along an eigenvector a matrix is just multiplication by a number, and multiplication by a number is the easiest thing in the world. Eigenvectors are the natural axes of a transformation. They tell you the directions in which a structure vibrates, the long-run state of a random process, whether a control system settles or blows up, the main directions of spread in a dataset, and the stable energy states of a quantum system.

#### Finding Them for a 2×2

Take $A = \begin{pmatrix}4&1\\2&3\end{pmatrix}$. We want $A\mathbf{v} = \lambda\mathbf{v}$, i.e. $(A - \lambda I)\mathbf{v} = \mathbf{0}$ with $\mathbf{v}$ nonzero. A nonzero vector getting crushed to zero means $A - \lambda I$ is singular, so its determinant is zero:

$$
\det\begin{pmatrix}4-\lambda & 1 \\ 2 & 3-\lambda\end{pmatrix} = (4-\lambda)(3-\lambda) - 2 = \lambda^2 - 7\lambda + 10 = 0.
$$

That's the **characteristic polynomial**. It factors as $(\lambda - 5)(\lambda - 2)$, so the eigenvalues are $\lambda = 5$ and $\lambda = 2$.

For each eigenvalue, find the null space of $A - \lambda I$:

- $\lambda = 5$: $A - 5I = \begin{pmatrix}-1&1\\2&-2\end{pmatrix}$. The first row says $-v_1 + v_2 = 0$, so $\mathbf{v} = (1, 1)$. Check: $A(1, 1) = (5, 5) = 5(1, 1)$.
- $\lambda = 2$: $A - 2I = \begin{pmatrix}2&1\\2&1\end{pmatrix}$, so $2v_1 + v_2 = 0$ and $\mathbf{v} = (1, -2)$. Check: $A(1, -2) = (2, -4) = 2(1, -2)$.

Two free checks for a $2\times 2$: the eigenvalues add up to the **trace** (sum of the diagonal, $4 + 3 = 7 = 5 + 2$) and multiply to the determinant ($12 - 2 = 10 = 5\cdot 2$). Both facts hold for any size.

![Left: a ring of grey unit vectors around the origin. Right: the same vectors after applying A equals (4, 1; 2, 3), forming a stretched ellipse. Vectors along the eigen-directions (1, 1) and (1, minus 2) are highlighted in red and green and stay on their dashed lines, stretched by 5 and 2.](figures/fig07_eigen.svg)

*Figure 11. Most vectors turn when $A$ acts; the eigenvectors only stretch.*

#### Letting the Computer Do It

```python
A = np.array([[4.0, 1.0], [2.0, 3.0]])
vals, vecs = np.linalg.eig(A)
print(vals)          # [5.+0.j 2.+0.j]
print(vecs.real)     # columns are unit eigenvectors
```

```text
[[ 0.7071 -0.4472]
 [ 0.7071  0.8944]]
```

Since NumPy 2.5, `eig` and `eigvals` always return complex arrays, because a general matrix can have complex eigenvalues (like the rotation example later in this section); earlier 2.x versions returned plain floats when every eigenvalue happened to be real. Here the imaginary parts are exactly zero, so `.real` drops them. The eigenvectors come back as **columns**, scaled to length 1. $(0.7071, 0.7071)$ is our $(1, 1)$ normalized; $(-0.4472, 0.8944)$ is our $(1, -2)$ normalized *and flipped*. Any nonzero multiple of an eigenvector is still an eigenvector, so tools pick a scale and sign by their own conventions. SymPy gives $(-\tfrac12, 1)$ for the same direction. They all agree; this trips up everyone the first time (Section 39).

For exact work, `sp.Matrix([[4, 1], [2, 3]]).eigenvects()` returns eigenvalues, multiplicities and exact vectors.

#### When Things Get Strange

- **Rotations** (other than by 0° or 180°) turn *every* vector, so there are no real eigenvectors. The characteristic polynomial of $R(90°)$ is $\lambda^2 + 1$, with roots $\pm i$. Complex eigenvalues are the algebra's way of saying "rotation is happening here", and in dynamics they mean oscillation (Section 22).
- **Repeated eigenvalues** may come with too few eigenvectors. The shear $\begin{pmatrix}1&1\\0&1\end{pmatrix}$ has $\lambda = 1$ twice, but only one eigenvector direction, $(1, 0)$. Such matrices are called **defective**, and they can't be diagonalized (next section).
- **Big matrices:** nobody finds eigenvalues by factoring polynomials past $4\times 4$ (there's no formula for degree 5 and up, and numerically it's unstable anyway). Libraries use the QR algorithm, an iterative method built on Section 23's QR decomposition.

> **Try It Yourself (6 mins):** Find the eigenvalues and eigenvectors of $\begin{pmatrix}2&0\\0&3\end{pmatrix}$ (no calculation needed: why?) and of $\begin{pmatrix}1&2\\2&1\end{pmatrix}$ (use the characteristic polynomial). Check both with `np.linalg.eig` and explain any sign or scale differences.

---

### 20. Diagonalization and Matrix Powers

#### Rewriting a Matrix in Its Own Axes

If an $n\times n$ matrix has $n$ independent eigenvectors, put them in the columns of $P$ and the eigenvalues on the diagonal of $D$. Then

$$
A = PDP^{-1}.
$$

This is Section 14's change of basis, read in a new light: in the eigenvector basis, $A$ is just the diagonal matrix $D$, an independent stretch along each axis. For our example:

$$
\begin{pmatrix}4&1\\2&3\end{pmatrix} = \begin{pmatrix}1&1\\1&-2\end{pmatrix}\begin{pmatrix}5&0\\0&2\end{pmatrix}\begin{pmatrix}1&1\\1&-2\end{pmatrix}^{-1}.
$$

#### Why It Pays: Powers

Applying $A$ a hundred times is painful. But $A^2 = PDP^{-1}PDP^{-1} = PD^2P^{-1}$, because the inner $P^{-1}P$ cancels, and in general

$$
A^k = PD^kP^{-1},
$$

where $D^k$ just raises each diagonal entry to the $k$th power. Two consequences matter far more than the arithmetic shortcut:

1. **The biggest eigenvalue wins.** After many steps, $5^k$ dwarfs $2^k$, so $A^k\mathbf{x}$ points ever more nearly along the $\lambda = 5$ eigenvector, whatever $\mathbf{x}$ you start with (unless it has no component in that direction at all). That's the **power method**, the simplest eigenvalue algorithm, and it's how PageRank was computed (Section 21).
2. **Long-run behavior is decided by eigenvalue sizes.** If every $|\lambda| < 1$, $A^k\mathbf{x} \to \mathbf{0}$. If any $|\lambda| > 1$, things grow without bound. Section 22 builds on this.

```python
P = np.column_stack([[1.0, 1.0], [1.0, -2.0]])
print(P @ np.diag([5.0**10, 2.0**10]) @ np.linalg.inv(P))
print(np.linalg.matrix_power(A, 10))     # same: [[6510758. 3254867.] [6509734. 3255891.]]
```

#### Worked Example: Fibonacci in Closed Form

Fibonacci numbers ($F_{n+1} = F_n + F_{n-1}$, starting $0, 1, 1, 2, 3, 5, \ldots$) are a linear system in disguise:

$$
\begin{pmatrix}F_{n+1}\\F_n\end{pmatrix} = \begin{pmatrix}1&1\\1&0\end{pmatrix}\begin{pmatrix}F_n\\F_{n-1}\end{pmatrix}.
$$

The characteristic polynomial is $\lambda^2 - \lambda - 1$, with roots $\varphi = \frac{1 + \sqrt5}{2} \approx 1.618$ (the golden ratio) and $\psi = \frac{1 - \sqrt5}{2} \approx -0.618$. Diagonalizing gives **Binet's formula**:

$$
F_n = \frac{\varphi^n - \psi^n}{\sqrt5}.
$$

Since $|\psi| < 1$, its term fades and $F_n$ grows like $\varphi^n/\sqrt5$; the ratio of consecutive Fibonacci numbers approaches $\varphi$. Check: $F_{30} = 832{,}040$, and both the matrix power and Binet's formula agree. Every linear recurrence (loan balances, population models, digital filters) yields to this same move. *The "Pro Enough" Guide to Discrete Math* covers recurrences from the counting side.

```python
F = np.array([[1, 1], [1, 0]], dtype=object)    # object dtype: exact Python ints
print(np.linalg.matrix_power(F, 30))            # [[1346269 832040] [832040 514229]]
```

> [!NOTE]
> **Not every matrix diagonalizes.** Defective matrices like the shear lack a full set of eigenvectors. The fix in theory is the *Jordan form*; the fix in practice is usually the SVD or the Schur decomposition, which always exist and are numerically stable. Symmetric matrices always diagonalize, beautifully (Section 25).

> **Try It Yourself (6 mins):** Diagonalize $A = \begin{pmatrix}2&1\\0&3\end{pmatrix}$ (eigenvalues are on the diagonal of a triangular matrix: why?). Use $PD^5P^{-1}$ to find $A^5$, and check with `matrix_power`.

---

### 21. Markov Chains and PageRank

#### A Weather Toy

Suppose a town's weather follows simple rules: after a sunny day, 90% chance of sun tomorrow; after a rainy day, 50% chance of sun. Put the probabilities in a matrix whose **columns** say "from" and rows say "to":

$$
W = \begin{pmatrix} 0.9 & 0.5 \\ 0.1 & 0.5 \end{pmatrix}
\quad\begin{matrix}\leftarrow \text{to sunny} \\ \leftarrow \text{to rainy}\end{matrix}
$$

Each column sums to 1 (you have to go *somewhere*); this is a **Markov matrix** (or stochastic matrix). If today's probabilities are the vector $\mathbf{x}_0$, tomorrow's are $W\mathbf{x}_0$. Start on a rainy day, $\mathbf{x}_0 = (0, 1)$:

| Day | P(sunny) | P(rainy) |
| :--- | :--- | :--- |
| 0 | 0 | 1 |
| 1 | 0.5 | 0.5 |
| 2 | 0.7 | 0.3 |
| 3 | 0.78 | 0.22 |
| Long run | 0.8333 | 0.1667 |

Where does it settle? At a vector that $W$ leaves unchanged: $W\mathbf{s} = \mathbf{s}$. That's an **eigenvector with eigenvalue 1**. Every Markov matrix has eigenvalue 1, and if all entries are positive, the other eigenvalues are smaller in size, so their contributions die away. Here the other eigenvalue is $0.4$, so the gap to the long run shrinks by a factor of 0.4 each day. Solving $(W - I)\mathbf{s} = \mathbf{0}$ with entries summing to 1 gives $\mathbf{s} = (5/6, 1/6)$: in the long run, five sunny days out of six, regardless of today's weather.

```python
W = np.array([[0.9, 0.5], [0.1, 0.5]])
vals, vecs = np.linalg.eig(W)
s = vecs[:, np.argmin(abs(vals - 1))]
print(vals.real, (s / s.sum()).real)   # [1.  0.4] [0.8333 0.1667]
```

Notice the `s / s.sum()`: the library returns a unit-length eigenvector, and we rescale it so the probabilities add to 1. Same direction, different normalization.

#### PageRank: The Random Surfer

In 1998, Sergey Brin and Larry Page described ranking web pages by imagining a surfer who clicks random links forever. A page is important if the surfer spends a lot of time there, which happens when important pages link to it. That's a Markov chain on the web's link graph, and the ranking is its steady-state eigenvector.

Take a tiny four-page web:

```mermaid
flowchart LR
  A((A)) --> B((B))
  A --> C((C))
  B --> C
  C --> A
  D((D)) --> C
```

*Figure 12. A four-page web. Arrows are links.*

Build the link matrix $L$: column $j$ spreads page $j$'s vote equally among the pages it links to (A links to two pages, so each gets $\tfrac12$). Page D has no incoming links, so a pure random-link surfer would never land there, and some real graphs have dead ends and traps that break the plain chain. The fix in the original paper is a **damping factor** $d$, which they usually set to 0.85: with probability $d$ the surfer follows a link, and otherwise jumps to a page chosen at random. The resulting "Google matrix" is

$$
G = dL + \frac{1 - d}{n}\,\mathbf{1}\mathbf{1}^\mathsf{T},
$$

all positive entries, columns summing to 1, so a unique steady state exists. Start with equal ranks and multiply by $G$ until nothing changes (the power method from Section 20):

```python
pages = "ABCD"
links = {"A": "BC", "B": "C", "C": "A", "D": "C"}
n, d = 4, 0.85
L = np.zeros((n, n))
for src, outs in links.items():
    for dst in outs:
        L[pages.index(dst), pages.index(src)] = 1 / len(outs)
G = d * L + (1 - d) / n * np.ones((n, n))
r = np.ones(n) / n
for _ in range(100):
    r = G @ r
print(dict(zip(pages, r.round(4))))
```

```text
{'A': 0.3725, 'B': 0.1958, 'C': 0.3941, 'D': 0.0375}
```

C wins: three pages link to it. A is a close second with only one incoming link, because that link comes from C, the most important page. D gets only the random-jump share, $0.15/4 = 0.0375$. Same answer as the eigenvector of $G$ for eigenvalue 1. The real web has billions of pages, so nobody stores $G$; they multiply by the sparse $L$ and add the jump term separately. Modern search ranking uses many more signals, but this eigenvector was the original insight.

> **Try It Yourself (6 mins):** Change the weather matrix so a rainy day is followed by sun only 20% of the time. Find the new long-run fraction of sunny days by hand (solve $W\mathbf{s} = \mathbf{s}$ with $s_1 + s_2 = 1$) and check with NumPy. What is the second eigenvalue, and what does it tell you about how fast the weather "forgets" today?

---

### 22. Eigenvalues and Dynamics: Will It Settle or Blow Up?

#### Systems That Evolve

Many systems change at a rate that depends linearly on their current state: a mass on a spring with damping, an RLC circuit, a linearized drone near hover, two competing populations near equilibrium. Write the state as a vector $\mathbf{x}(t)$ and you get

$$
\frac{d\mathbf{x}}{dt} = A\mathbf{x}.
$$

If $\mathbf{x}$ starts along an eigenvector $\mathbf{v}$ with eigenvalue $\lambda$, it stays on that line and simply scales: $\mathbf{x}(t) = e^{\lambda t}\mathbf{v}$. Any starting state is a combination of eigenvectors, so the general solution is a combination of these **modes**, each growing or decaying at its own rate. The eigenvalues are the system's personality:

| Eigenvalues of $A$ | Behavior | Example |
| :--- | :--- | :--- |
| All real parts negative | Settles to equilibrium (**stable**) | A damped spring coming to rest |
| Any real part positive | Grows without bound (**unstable**) | A balanced pencil falling over |
| Complex pair $a \pm bi$ | Oscillates at angular frequency $b$, envelope $e^{at}$ | Ringing in a circuit |
| Purely imaginary | Oscillates forever | An ideal frictionless spring |

#### Worked Example: A Damped Spring

A mass on a spring with light damping obeys $x'' + 0.5x' + 4x = 0$. Make it first order with the state $(x, v)$, where $v = x'$:

$$
\frac{d}{dt}\begin{pmatrix}x\\v\end{pmatrix} = \begin{pmatrix}0&1\\-4&-0.5\end{pmatrix}\begin{pmatrix}x\\v\end{pmatrix}.
$$

```python
print(np.linalg.eigvals(np.array([[0.0, 1.0], [-4.0, -0.5]])))
# [-0.25+1.9843j -0.25-1.9843j]
```

Real part $-0.25$: the oscillation dies away like $e^{-0.25t}$, so it's stable. Imaginary part $\approx 1.98$: it rings at about 1.98 rad/s, slightly below the undamped $\sqrt4 = 2$ rad/s (remove the damping and the eigenvalues become exactly $\pm 2i$). Control engineers design feedback precisely to push eigenvalues into the left half of the complex plane; that's what "placing the poles" means.

#### Discrete Time

For step-by-step systems, $\mathbf{x}_{k+1} = M\mathbf{x}_k$ (games running at fixed timesteps, digital filters, population models, the Markov chains above), the test is the **size** of the eigenvalues: stable if every $|\lambda| < 1$, unstable if any $|\lambda| > 1$. For $M = \begin{pmatrix}0.5&0.4\\0.3&0.6\end{pmatrix}$, the eigenvalues are 0.9 and 0.2, so any starting state decays to zero, eventually at about 10% per step.

This is a teaser. *The "Pro Enough" Guide to Differential Equations* does linear systems properly, including the matrix exponential $e^{At}$ and phase portraits.

> [!TIP]
> **Physics simulations blow up for eigenvalue reasons.** A game's spring simulation that explodes when you raise the stiffness is usually an explicit integrator whose step matrix has acquired an eigenvalue bigger than 1 in size. Smaller timesteps or a more stable integrator (semi-implicit Euler, for example) bring it back inside the circle.

> **Try It Yourself (5 mins):** For $x'' + 3x' + 2x = 0$, write the $2\times 2$ system, find its eigenvalues by hand (the characteristic polynomial is $\lambda^2 + 3\lambda + 2$), and say whether it oscillates. Then check $\begin{pmatrix}1.1&0\\0&0.5\end{pmatrix}$ for discrete-time stability.

---

### 23. Orthogonality, Gram–Schmidt and QR

#### Why Perpendicular Is Precious

A basis of mutually perpendicular unit vectors is called **orthonormal**. It's the best kind of basis there is, for three reasons:

1. **Coordinates are just dot products.** In an orthonormal basis $\mathbf{q}_1, \ldots, \mathbf{q}_n$, the coordinate of $\mathbf{x}$ along $\mathbf{q}_i$ is simply $\mathbf{q}_i\cdot\mathbf{x}$. No system to solve.
2. **Inverses are free.** Put the vectors in the columns of $Q$. Then $Q^\mathsf{T}Q = I$, so $Q^{-1} = Q^\mathsf{T}$. Such a square matrix is called **orthogonal** (a historical misnomer; it really should be "orthonormal").
3. **Nothing gets distorted.** Orthogonal matrices preserve lengths, angles and dot products. They're exactly the rotations and reflections. Numerically, they never amplify rounding errors, which is why stable algorithms are built from them.

#### Gram–Schmidt: Straightening a Basis

Given independent vectors $\mathbf{a}_1, \mathbf{a}_2, \ldots$ that span some space, **Gram–Schmidt** builds an orthonormal basis for the same space, one vector at a time: take the next vector, subtract its projections onto the directions you already have (Section 5's projection), and normalize what's left.

Worked example with $\mathbf{a}_1 = (1, 1, 0)$ and $\mathbf{a}_2 = (1, 0, 1)$:

- $\mathbf{q}_1 = \mathbf{a}_1/\|\mathbf{a}_1\| = (1, 1, 0)/\sqrt2 \approx (0.7071, 0.7071, 0)$.
- Remove the $\mathbf{q}_1$ part from $\mathbf{a}_2$: $\mathbf{a}_2\cdot\mathbf{q}_1 = 1/\sqrt2$, so $\mathbf{u}_2 = \mathbf{a}_2 - \tfrac{1}{\sqrt2}\mathbf{q}_1 = (1, 0, 1) - (0.5, 0.5, 0) = (0.5, -0.5, 1)$.
- Normalize: $\|\mathbf{u}_2\| = \sqrt{1.5} \approx 1.2247$, so $\mathbf{q}_2 \approx (0.4082, -0.4082, 0.8165)$.

Check: $\mathbf{q}_1\cdot\mathbf{q}_2 = 0.2887 - 0.2887 + 0 = 0$.

#### QR: Gram–Schmidt as a Matrix Factorization

Record the bookkeeping and you get $A = QR$: $Q$ has orthonormal columns, and $R$ is upper triangular (each $\mathbf{a}_j$ only uses $\mathbf{q}_1$ through $\mathbf{q}_j$). Libraries compute QR with a more stable method (Householder reflections) rather than textbook Gram–Schmidt, which loses orthogonality in floating point when vectors are nearly parallel.

```python
Q, R = np.linalg.qr(np.column_stack([[1.0, 1, 0], [1.0, 0, 1]]))
print(Q)
print(R)
```

```text
[[-0.7071  0.4082]
 [-0.7071 -0.4082]
 [-0.      0.8165]]
[[-1.4142 -0.7071]
 [ 0.      1.2247]]
```

NumPy's first column is our $\mathbf{q}_1$ times $-1$, and the matching row of $R$ is negated too, so the product $QR$ is the same. Signs in QR, like signs of eigenvectors, are a convention. (Also note `-0.`: negative zero is a legal floating-point value and equals zero.)

Where QR shows up: solving least-squares problems stably (next section), the QR algorithm that computes eigenvalues inside `np.linalg.eig`, and re-orthonormalizing a rotation matrix in a game or robot that has drifted after thousands of small updates.

> **Try It Yourself (6 mins):** Apply Gram–Schmidt by hand to $\mathbf{a}_1 = (3, 4)$ and $\mathbf{a}_2 = (1, 0)$. Check that your $\mathbf{q}_1$, $\mathbf{q}_2$ are perpendicular unit vectors, and compare with `np.linalg.qr`, explaining any sign differences.

---

### 24. Least Squares: The Best Wrong Answer

#### Too Many Equations

Measure something five times and fit a straight line $y = c_0 + c_1 x$:

| $x$ | 0 | 1 | 2 | 3 | 4 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $y$ | 1.1 | 2.9 | 5.2 | 6.8 | 9.1 |

Each data point gives an equation $c_0 + c_1 x_i = y_i$: five equations, two unknowns. In matrix form $X\mathbf{c} = \mathbf{y}$, with $X$ a $5\times 2$ matrix whose first column is all ones (for $c_0$) and whose second column holds the $x$'s. Real data is noisy, so no line passes through all five points: $\mathbf{y}$ is not in the column space of $X$, and the system has no solution.

So we ask for the next best thing: the $\mathbf{c}$ that makes the **residuals** $r_i = y_i - (c_0 + c_1 x_i)$ as small as possible, in the sense of minimizing the sum of their squares, $\|\mathbf{y} - X\mathbf{c}\|^2$. That's **least squares**, invented by Legendre and Gauss around 1800 for orbits and surveys, and still the default way to fit models to data.

#### The Geometry Does All the Work

$X\mathbf{c}$ ranges over the column space of $X$, a plane inside $\mathbb{R}^5$. We want the point in that plane closest to $\mathbf{y}$. Section 5 already told us how to find a closest point: **project**. At the best fit, the residual vector $\mathbf{y} - X\mathbf{c}$ must be perpendicular to the column space, which means perpendicular to every column of $X$:

$$
X^\mathsf{T}(\mathbf{y} - X\hat{\mathbf{c}}) = \mathbf{0}
\quad\Longrightarrow\quad
X^\mathsf{T}X\,\hat{\mathbf{c}} = X^\mathsf{T}\mathbf{y}.
$$

These are the **normal equations** ("normal" as in perpendicular). They turn an unsolvable $5\times 2$ system into a solvable $2\times 2$ one.

![Five data points with a blue fitted line y equals 1.04 plus 1.99 x. Short vertical red segments connect each point to the line, showing the residuals.](figures/fig08_least_squares.svg)

*Figure 13. Least squares picks the line that minimizes the sum of the squared vertical gaps (red).*

#### Worked Example

$$
X^\mathsf{T}X = \begin{pmatrix} 5 & 10 \\ 10 & 30 \end{pmatrix}, \qquad
X^\mathsf{T}\mathbf{y} = \begin{pmatrix} 25.1 \\ 70.1 \end{pmatrix}.
$$

(The entries are $n$, $\sum x_i$, $\sum x_i^2$, $\sum y_i$ and $\sum x_i y_i$.) Solve the $2\times 2$ system: the determinant is $150 - 100 = 50$, and

$$
\hat c_0 = \frac{30(25.1) - 10(70.1)}{50} = 1.04, \qquad
\hat c_1 = \frac{5(70.1) - 10(25.1)}{50} = 1.99.
$$

The best line is $y = 1.04 + 1.99x$. The residuals are $(0.06, -0.13, 0.18, -0.21, 0.10)$, their squares sum to 0.107, and as promised, $X^\mathsf{T}\mathbf{r} = \mathbf{0}$: the residuals add to zero and are uncorrelated with $x$.

```python
xs = np.array([0.0, 1, 2, 3, 4])
ys = np.array([1.1, 2.9, 5.2, 6.8, 9.1])
X = np.column_stack([np.ones_like(xs), xs])
c, ssr, rank, sv = np.linalg.lstsq(X, ys, rcond=None)
print(c, ssr)                      # [1.04 1.99] [0.107]
```

#### Not Just Lines

"Linear" in least squares means linear in the **unknown coefficients**, not in $x$. A parabola $c_0 + c_1x + c_2x^2$ is just a third column of $x^2$ values; a sinusoid with known frequency uses columns of $\cos\omega t$ and $\sin\omega t$; a plane fit uses columns of $x$ and $y$. Same `lstsq` call. (For this data, adding $x^2$ only drops the squared error from 0.107 to 0.101, and the $x^2$ coefficient is a tiny 0.02: a sign the straight line was already the right model.) In Part 5 you'll fit 12 calibration parameters for an accelerometer with exactly this tool.

> [!WARNING]
> **Normal equations: great for understanding, risky for computing.** Forming $X^\mathsf{T}X$ squares the condition number (Section 28), so if $X$ is even mildly ill-conditioned you can lose half your accurate digits. `np.linalg.lstsq` uses the SVD; `scipy.linalg.lstsq` and statistics packages use QR or the SVD. Use them, not `solve(X.T @ X, X.T @ y)`, for real work.

*The "Pro Enough" Guide to Statistics & Probability* takes regression further: R², confidence intervals for the coefficients, and checking whether the assumptions hold.

> **Try It Yourself (6 mins):** Fit $y = c_0 + c_1x$ to the points $(0, 1)$, $(1, 2)$, $(2, 2)$, $(3, 4)$ using the normal equations by hand, then check with `lstsq`. Verify that your residuals sum to zero.

---

### 25. Symmetric Matrices and the Spectral Theorem

#### The Best-Behaved Matrices There Are

A matrix is **symmetric** if $A = A^\mathsf{T}$: the entry in row $i$, column $j$ equals the entry in row $j$, column $i$. They show up constantly because many relationships are mutual: the covariance of $x$ with $y$ equals that of $y$ with $x$; the stiffness coupling between two masses works both ways; $X^\mathsf{T}X$ from least squares is always symmetric; so is every distance and similarity matrix.

#### The Spectral Theorem

Every real symmetric matrix:

1. has only **real** eigenvalues (no rotation hiding inside),
2. has eigenvectors that can be chosen **orthonormal**, even when eigenvalues repeat,
3. therefore factors as

$$
A = Q\Lambda Q^\mathsf{T},
$$

with $Q$ orthogonal and $\Lambda$ (capital lambda) the diagonal matrix of eigenvalues. Geometrically: **every symmetric matrix is a pure stretch along perpendicular axes.** Rotate into those axes ($Q^\mathsf{T}$), stretch each axis by its eigenvalue ($\Lambda$), rotate back ($Q$). No shearing. "Spectral" refers to the set of eigenvalues, called the **spectrum**.

Worked example: $S = \begin{pmatrix}2&1\\1&2\end{pmatrix}$ has characteristic polynomial $\lambda^2 - 4\lambda + 3$, eigenvalues 1 and 3, and eigenvectors $(1, -1)/\sqrt2$ and $(1, 1)/\sqrt2$, which are perpendicular, as promised.

```python
S = np.array([[2.0, 1.0], [1.0, 2.0]])
w, Q = np.linalg.eigh(S)          # eigh: for symmetric (Hermitian) matrices
print(w)                          # [1. 3.]  ascending order
print(Q @ np.diag(w) @ Q.T)       # rebuilds S
```

Use **`eigh`** (and `eigvalsh`) for symmetric matrices: it's faster, guarantees real eigenvalues in ascending order, and returns exactly orthonormal eigenvectors. Plain `eig` doesn't know your matrix is symmetric, returns complex arrays, and doesn't promise any order.

#### Quadratic Forms and Positive Definiteness

A symmetric matrix also defines a **quadratic form**, $\mathbf{x}^\mathsf{T}S\mathbf{x}$, a number for every $\mathbf{x}$. For our $S$, it's $2x^2 + 2xy + 2y^2$. In the eigenvector axes the cross term vanishes and the form becomes $1\cdot u^2 + 3\cdot v^2$, so its level curves are ellipses with axes along the eigenvectors, and the longest axis is along the *smallest* eigenvalue.

A symmetric matrix is **positive definite** if $\mathbf{x}^\mathsf{T}S\mathbf{x} > 0$ for every nonzero $\mathbf{x}$, which is the same as all eigenvalues positive. Geometrically, the form is a bowl with a single lowest point. That's why it matters:

- In optimization, a positive definite Hessian (matrix of second derivatives) means you're at the bottom of a bowl, a true minimum. *The "Pro Enough" Guide to Calculus* covers gradients; this is the next step.
- Covariance matrices are always positive semidefinite (eigenvalues $\geq 0$), which is what makes PCA work (Section 27).
- Energy in a spring network, $\tfrac12\mathbf{x}^\mathsf{T}K\mathbf{x}$, is positive for any real displacement because the stiffness matrix $K$ is positive definite (once the structure is pinned down so it can't drift away rigidly).

By contrast, $\begin{pmatrix}1&2\\2&1\end{pmatrix}$ has eigenvalues 3 and $-1$: a saddle. Take $\mathbf{x} = (1, -1)$ and the form is $-2$.

Positive definite matrices also have a fast "square root" factorization, the **Cholesky decomposition** $S = LL^\mathsf{T}$ with $L$ lower triangular (`np.linalg.cholesky`). It's about twice as fast as LU for solving, and it fails loudly if the matrix isn't positive definite, which makes it a handy test.

> **Try It Yourself (5 mins):** For $S = \begin{pmatrix}5&2\\2&2\end{pmatrix}$, find the eigenvalues by hand, decide whether $S$ is positive definite, and check that its eigenvectors are perpendicular. Confirm with `np.linalg.eigh` and try `np.linalg.cholesky(S)`.

---

### 26. The SVD: Every Matrix Is Rotate, Stretch, Rotate

#### The Theorem Worth Knowing by Heart

Eigen-decomposition needs a square matrix, may involve complex numbers and may not exist at all. The **singular value decomposition** has none of those problems. *Every* real $m\times n$ matrix factors as

$$
A = U\Sigma V^\mathsf{T},
$$

where:

- $V$ ($n\times n$) is orthogonal: a rotation (or reflection) of the input space,
- $\Sigma$ ($m\times n$) is diagonal with nonnegative entries $\sigma_1 \geq \sigma_2 \geq \cdots \geq 0$, the **singular values**: a stretch along the axes,
- $U$ ($m\times m$) is orthogonal: a rotation of the output space.

Read right to left: **rotate, stretch, rotate.** Every linear transformation, however ugly its matrix looks, is that. A unit circle always maps to an ellipse (or in higher dimensions, an ellipsoid), whose semi-axes have lengths $\sigma_1, \sigma_2, \ldots$ and point along the columns of $U$. The columns of $V$ are the input directions that land on those axes.

![Four panels: a unit circle with two marked perpendicular directions; after V transpose the directions are aligned with the axes; after Sigma the circle becomes an axis-aligned ellipse with semi-axes 6.71 and 2.24; after U the ellipse is rotated into its final position, matching A applied to the circle.](figures/fig09_svd.svg)

*Figure 14. The SVD of $A = \begin{pmatrix}3&0\\4&5\end{pmatrix}$ as three simple moves. The first two panels are drawn at a larger scale than the last two.*

#### Worked Example

For $A = \begin{pmatrix}3&0\\4&5\end{pmatrix}$:

```python
A = np.array([[3.0, 0.0], [4.0, 5.0]])
U, s, Vt = np.linalg.svd(A)
print(s)            # [6.7082 2.2361]   = 3*sqrt(5) and sqrt(5)
```

Where do those numbers come from? $A^\mathsf{T}A$ is symmetric with eigenvalues 45 and 5; the singular values are their square roots, $\sqrt{45} = 3\sqrt5 \approx 6.708$ and $\sqrt5 \approx 2.236$. That's the general link: **the singular values of $A$ are the square roots of the eigenvalues of $A^\mathsf{T}A$**, the columns of $V$ are its eigenvectors, and the columns of $U$ are the eigenvectors of $AA^\mathsf{T}$. Their product is $6.708 \times 2.236 = 15 = |\det A|$, the area scaling, as it must be.

The SVD reveals almost everything about a matrix:

| Question | SVD answer |
| :--- | :--- |
| Rank | Number of nonzero singular values |
| Largest stretch (the 2-norm $\lVert A\rVert_2$) | $\sigma_1$ |
| How close to singular? | $\sigma_{\min}$; the condition number is $\sigma_1/\sigma_{\min}$ |
| Column space / null space | First $r$ columns of $U$ / last $n - r$ columns of $V$ |
| Best least-squares solution | The pseudoinverse $A^+ = V\Sigma^+U^\mathsf{T}$ |

#### Low-Rank Approximation: Keeping What Matters

Multiply out the SVD and $A$ becomes a sum of rank-1 pieces, sorted by importance:

$$
A = \sigma_1\mathbf{u}_1\mathbf{v}_1^\mathsf{T} + \sigma_2\mathbf{u}_2\mathbf{v}_2^\mathsf{T} + \cdots + \sigma_r\mathbf{u}_r\mathbf{v}_r^\mathsf{T}.
$$

Keep only the first $k$ terms and you get $A_k$. The **Eckart–Young theorem** (1936) says no rank-$k$ matrix is closer to $A$, and the error in the 2-norm is exactly $\sigma_{k+1}$, the first singular value you threw away. For our $2\times 2$, the rank-1 approximation is $\begin{pmatrix}1.5&1.5\\4.5&4.5\end{pmatrix}$ and its error is $\sigma_2 = \sqrt5$.

That's the principle behind a lot of modern computing. If the singular values drop off fast, a few terms capture almost everything, and you can store $k(m + n + 1)$ numbers instead of $mn$. Images, recommendation data (Section 38), and the weight updates in LoRA fine-tuning of large language models all exploit this. Section 34 compresses an image with it.

> [!TIP]
> **When in doubt, take the SVD.** It's slower than LU or QR (but still fast for matrices up to thousands on a side), it always exists, and it never lies about rank or conditioning. Numerical analysts reach for it first when a problem looks suspicious.

> **Try It Yourself (6 mins):** For $A = \begin{pmatrix}2&0\\0&-3\end{pmatrix}$, write down the singular values without computing anything (careful with the sign). Then compute the SVD of $\begin{pmatrix}1&1\\1&1\end{pmatrix}$ with NumPy: what's its rank, and why does one singular value come out as zero (or something like $10^{-16}$)?

---

### 27. PCA: Finding the Directions That Matter in Data

#### The Question

You have a cloud of data points: sensor readings, measurements of parts coming off a line, features of customers. Each point is a vector. Usually the variables are correlated, so the cloud is a tilted, stretched blob, and most of its spread lies along a few directions. **Principal component analysis (PCA)** finds those directions, in order of importance. It's used to compress data, to visualize high-dimensional data in 2D, to remove noise, and to find structure nobody told you was there.

#### The Recipe

1. **Center** the data: subtract the mean of each variable, so the cloud sits at the origin. Put the centered points in the rows of $X_c$ ($n$ points, $p$ variables).
2. Form the **covariance matrix** $C = \frac{1}{n-1}X_c^\mathsf{T}X_c$ ($p\times p$, symmetric, positive semidefinite).
3. Find its eigenvalues and eigenvectors. The eigenvectors are the **principal components** (directions); each eigenvalue is the variance of the data along its direction.
4. Sort by eigenvalue, biggest first. The fraction $\lambda_i/\sum\lambda$ is the **explained variance** of component $i$.

Or skip step 2 and take the SVD of $X_c$ directly: the right singular vectors are the principal components and $\sigma_i^2/(n-1)$ are the variances. That's numerically better, and it's what libraries such as scikit-learn do.

#### Worked Example

The `code/` folder generates 200 points from two correlated variables (fixed random seed 7, saved to `code/pca_data.csv`):

```python
data = np.loadtxt("code/pca_data.csv", delimiter=",", skiprows=1)
Xc = data - data.mean(axis=0)
C = Xc.T @ Xc / (len(Xc) - 1)
w, V = np.linalg.eigh(C)
w, V = w[::-1], V[:, ::-1]        # eigh sorts ascending; flip to biggest first
print(C)
print(w, w / w.sum())
print(V[:, 0])
```

```text
[[3.4352 1.5146]
 [1.5146 1.0852]]
[4.1771 0.3432] [0.9241 0.0759]
[-0.898  -0.4399]
```

The first principal component points along $\pm(0.898, 0.440)$, and it carries 92% of the variance. In other words, these 2D points are nearly 1D: project each one onto PC1 and you keep 92% of the information with half the numbers. (The sign is arbitrary again: `eigh` gave $(-0.898, -0.440)$, while the SVD route gives $(+0.898, +0.440)$. Same axis.)

![A scatter of 200 points forming a tilted elongated cloud. Two arrows from the mean: a long red arrow along the cloud labeled PC1, 92 percent, and a short green arrow perpendicular to it labeled PC2, 8 percent. Arrow lengths are two standard deviations along each axis.](figures/fig10_pca.svg)

*Figure 15. PCA finds the natural axes of a data cloud. Arrows show two standard deviations along each component.*

#### Cautions

- **Scale matters.** If one variable is in millimeters and another in kilometers, PCA will "discover" that the millimeter one varies most. Standardize (divide each variable by its standard deviation) when units differ.
- **PCA finds directions of variance, not of meaning.** The biggest spread might be noise, or a nuisance like lighting in photos.
- **It's linear.** Curved structure (data on a spiral) needs nonlinear methods (t-SNE, UMAP, autoencoders), which are often initialized with, or compared against, PCA.

Part 5 uses PCA in 3D to find the orientation of a scanned object, and *The "Pro Enough" Guide to Statistics & Probability* covers covariance and correlation in depth.

> **Try It Yourself (6 mins):** Generate 500 points with `rng = np.random.default_rng(0)`, `x = rng.normal(size=500)`, `y = 2*x + rng.normal(scale=0.1, size=500)`. Before computing, predict the direction of PC1 and roughly what fraction of variance it explains. Then run PCA and compare.

---

### 28. Numerical Reality: Floating Point, Conditioning, and Never Invert

Everything so far treated numbers as exact. Computers don't. Most of the time the difference is invisible, and then one day it isn't, and your robot arm jitters, your fit returns coefficients of $10^{12}$, or your simulation diverges. This section is the short version of a whole field.

#### Floating Point in One Paragraph

NumPy's default `float64` stores about 16 significant decimal digits. Its **machine epsilon**, the gap between 1 and the next representable number, is about $2.2\times 10^{-16}$. So `0.1 + 0.2` prints `0.30000000000000004`, and `np.linalg.det(A)` printed `5.000000000000001` in Section 12. Each arithmetic operation can introduce a relative error of about epsilon. Good algorithms keep those errors from piling up; bad ones amplify them.

**Consequence one: never compare floats with `==`.** Use `np.allclose(a, b)` or `np.isclose`, which allow a small tolerance.

#### Conditioning: Is the Problem Itself Touchy?

Some problems are sensitive no matter how carefully you compute. Look at

$$
N = \begin{pmatrix}1 & 1 \\ 1 & 1.0001\end{pmatrix}.
$$

Its two rows are nearly the same equation: in the row picture, two almost-parallel lines whose crossing point is poorly pinned down. Solve $N\mathbf{x} = (2, 2.0001)$ and you get $(1, 1)$. Change the right side by $0.0001$ to $(2, 2.0002)$ and the answer jumps to $(0, 2)$. A one-in-twenty-thousand change in the data moved the answer by 100%.

The **condition number** $\kappa(A) = \sigma_{\max}/\sigma_{\min}$ measures this sensitivity. For $N$ it's about 40,000. Rule of thumb: **you can lose up to $\log_{10}\kappa$ digits of accuracy.** With 16 digits to start, $\kappa = 10^4$ leaves about 12; $\kappa = 10^{16}$ leaves none.

```python
N = np.array([[1.0, 1.0], [1.0, 1.0001]])
print(np.linalg.solve(N, [2, 2.0001]))   # [1. 1.]
print(np.linalg.solve(N, [2, 2.0002]))   # about [0. 2.] (the 0 may print as 2.2e-16)
print(np.linalg.cond(N))                 # 40002.00007...
print(np.linalg.cond(0.1 * np.eye(100))) # 1.0  (perfectly conditioned)
print(np.linalg.det(0.1 * np.eye(100)))  # 1.00000000000033e-100 (tiny!)
```

That last pair is the reason the determinant is a terrible singularity test. $0.1I$ simply shrinks everything by 10; it's as well-behaved as a matrix gets, yet its determinant is $10^{-100}$. The condition number gets it right. (On some NumPy builds, including recent ones on Macs, that `det` line also prints "divide by zero" or "overflow encountered in det" warnings from the underlying LAPACK routine. The answer is still correct; the warnings are one more hint that determinants of large matrices are numerically awkward.)

#### Never Invert to Solve

The **Hilbert matrix**, $H_{ij} = 1/(i + j - 1)$, is a classic torture test: perfectly invertible in exact arithmetic, horribly conditioned in practice. Build $\mathbf{b} = H\mathbf{x}$ with a known answer $\mathbf{x} = (1, 1, \ldots, 1)$, then try to recover $\mathbf{x}$ two ways:

| $n$ | $\kappa(H)$ | `solve` error | `solve` residual | `inv @ b` error | `inv @ b` residual |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 5 | $4.8\times 10^{5}$ | $2.3\times 10^{-11}$ | $0$ | $1.2\times 10^{-10}$ | $7.6\times 10^{-12}$ |
| 10 | $1.6\times 10^{13}$ | $1.0\times 10^{-3}$ | $5.2\times 10^{-16}$ | $1.1\times 10^{-2}$ | $1.5\times 10^{-4}$ |
| 12 | $1.7\times 10^{16}$ | $0.84$ | $2.2\times 10^{-16}$ | $30$ | $0.46$ |

(Error is $\|\hat{\mathbf{x}} - \mathbf{x}\|$; residual is $\|H\hat{\mathbf{x}} - \mathbf{b}\|$. Exact digits vary slightly by machine and library build.)

Two lessons. First, conditioning dominates: at $n = 12$ no method recovers $\mathbf{x}$, because the problem has used up all 16 digits. Second, `solve` is never worse and usually much better: its residual stays at rounding level (it finds an $\hat{\mathbf{x}}$ that genuinely satisfies the equations to machine precision), while the inverse route's residuals grow with $\kappa$. `solve` is also faster, since it skips building the whole inverse. So: **`np.linalg.solve(A, b)`, never `np.linalg.inv(A) @ b`.** For least squares, `lstsq`, never the normal equations. For repeated solves with one matrix, factor once (`scipy.linalg.lu_factor` and `lu_solve`, or `cho_factor` for positive definite matrices).

```mermaid
flowchart LR
  Q(["What kind of system?"]) -- "square, one solution expected" --> SY(["Symmetric positive definite?"])
  SY -- "yes" --> CH["Cholesky: cho_factor / cho_solve"]
  SY -- "no" --> SO["np.linalg.solve (LU with pivoting)"]
  Q -- "more equations than unknowns" --> LS["np.linalg.lstsq (SVD)"]
  Q -- "huge, mostly zeros" --> SP["scipy.sparse.linalg"]
  SO --> K(["np.linalg.cond(A) near 1e16?"])
  K -- "yes" --> W["Singular in practice: rescale, rethink, regularize, lstsq"]
```

*Figure 16. Choosing a solver. Notice that `inv` appears nowhere.*

#### What To Do About Ill-Conditioning

- **Rescale** variables so they're of similar size (meters and micrometers in one matrix is asking for trouble).
- **Rethink the model.** Nearly dependent columns usually mean nearly redundant variables or a basis that's nearly degenerate (like fitting a degree-15 polynomial with plain powers $x^k$).
- **Regularize.** Ridge regression adds $\lambda I$ to $X^\mathsf{T}X$, trading a little bias for a lot of stability.
- **Use a truncated SVD.** Drop the singular values that are just noise.

*Trefethen and Bau's* **Numerical Linear Algebra** (Appendix C) is the classic next step.

> **Try It Yourself (5 mins):** Build `scipy.linalg.hilbert(8)`, print its condition number, and predict how many correct digits you can expect from `solve`. Then run the experiment from the table above with $n = 8$ and see if your prediction holds.

## Part 5: Project Wireframe

### 29. The Plan, and a Model Made of Vectors

#### The Mission

Time to use nearly everything from Parts 1 through 4 on one project. Over the next seven sections you'll:

1. Describe a 3D object as vectors (this section).
2. Move, rotate and scale it with $4\times 4$ matrices in **homogeneous coordinates** (Section 30).
3. Point a virtual camera at it and project it onto a 2D screen with **perspective**, writing the result as an SVG image (Section 31).
4. Animate it and see composition order go right and wrong (Section 32).
5. Switch from graphics to hardware: calibrate a 3-axis **accelerometer** with least squares (Section 33).
6. Compress an image with the **SVD** (Section 34).
7. Take a noisy 3D "scan" of our object in an unknown pose and recover its orientation with **PCA** (Section 35).

No graphics library is involved: just NumPy and string formatting. All the code is in the repo's `code/` folder (`wireframe.py`, `calibrate.py`, `svd_compress.py`, `pca_scan.py`), each runs on its own with `uv run --no-project --with numpy python code/<name>.py` (add `--with matplotlib` for `calibrate.py` and `svd_compress.py`, which draw plots), and the figures in this part were generated by exactly those scripts.

```mermaid
flowchart TD
  M["Model space (vertices)"] -- "model matrix" --> W["World space"]
  W -- "view matrix (camera)" --> C["Camera space"]
  C -- "projection matrix" --> CL["Clip space (x, y, z, w)"]
  CL -- "divide by w" --> N["Normalized device coords"]
  N -- "viewport" --> P["Pixels"]
```

*Figure 17. The graphics pipeline you're about to build. Every arrow is a matrix multiply, except the divide by $w$.*

That diagram is, in simplified form, what every 3D engine and GPU does with every vertex. Real engines add clipping, depth buffers, shading and rasterization, but the linear algebra skeleton is exactly this.

#### The Model: Vertices and Edges

A wireframe model is two arrays. The **vertices** are points in the model's own coordinate system, one per row. The **edges** are pairs of vertex indices to connect with lines. Here's a small house, 3 units long ($x$), 2.3 tall at the ridge ($y$ is up), 1.6 deep ($z$), with a door on the front ($+z$) face:

```python
import numpy as np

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
print(HOUSE_V.shape, HOUSE_E.shape)          # (14, 3) (20, 2)
```

Every row of `HOUSE_V` is a point, a vector from the model's origin (the center of the floor). That "one point per row" layout is the convention in NumPy, in mesh file formats and in data science generally, and it has a consequence you'll meet in a moment: to apply a matrix $M$ to every row at once, you compute `V @ M.T`, not `M @ V`. (Transpose rule from Section 11: $(M\mathbf{v})^\mathsf{T} = \mathbf{v}^\mathsf{T}M^\mathsf{T}$.)

#### The Simplest Possible Render

Drop the $z$ coordinate and you have an **orthographic** front view: just a $2\times 3$ projection matrix $\begin{pmatrix}1&0&0\\0&1&0\end{pmatrix}$ that keeps $x$ and $y$. It works, but the front and back walls land exactly on top of each other: you see a rectangle with a triangle on top and a door, and no depth at all. Architects' elevation drawings look like this on purpose. To see a house the way an eye does, we need two more ideas: moving things around (including *translation*, which is not linear) and perspective (which isn't linear either). Homogeneous coordinates fix both.

> **Try It Yourself (5 mins):** Add a chimney to the model: a vertical rectangle standing on one of the roof slopes. You'll need four new vertices and four new edges. Write them down, append them to the arrays with `np.vstack`, and check the new shapes.

---

### 30. Homogeneous Coordinates and 4×4 Transforms

#### The Problem: Translation Isn't Linear

Moving every point by a fixed offset, $\mathbf{p} \mapsto \mathbf{p} + \mathbf{t}$, is the most basic thing you'd want to do to a model. But it sends the origin somewhere else, and linear maps always fix the origin (Section 9). So no $3\times 3$ matrix can translate. That's annoying: you'd like one kind of object, a matrix, to represent every placement of a model, so you can compose them by multiplication.

#### The Trick: Add a Fourth Coordinate

Write each 3D point as a 4D vector with an extra 1 on the end: $(x, y, z) \to (x, y, z, 1)$. Now translation *is* a matrix multiply:

$$
\begin{pmatrix} 1 & 0 & 0 & t_x \\ 0 & 1 & 0 & t_y \\ 0 & 0 & 1 & t_z \\ 0 & 0 & 0 & 1 \end{pmatrix}
\begin{pmatrix} x \\ y \\ z \\ 1 \end{pmatrix}
=
\begin{pmatrix} x + t_x \\ y + t_y \\ z + t_z \\ 1 \end{pmatrix}.
$$

What happened geometrically is that a translation in 3D became a *shear* in 4D, and shears are linear. These are **homogeneous coordinates**, and the fourth component is called $w$.

The $w$ component also fixes the points-versus-vectors problem from Section 3. **Points get $w = 1$; directions get $w = 0$.** A direction (a velocity, a surface normal, the vector from one vertex to another) shouldn't move when you translate the model, and with $w = 0$ the translation column gets multiplied by zero:

```python
from wireframe import translate      # run from code/, or define it as shown below
p = np.array([1.5, 1.5, 0.8, 1.0])   # a corner of the house: a point
d = np.array([1.5, 1.5, 0.8, 0.0])   # the same numbers as a direction
T = translate(2, 0, -3)
print(T @ p)    # [ 3.5  1.5 -2.2  1. ]   moved
print(T @ d)    # [1.5 1.5 0.8 0. ]       unchanged
```

And the arithmetic rules come out right automatically: point minus point has $w = 1 - 1 = 0$, a direction; point plus direction has $w = 1$, a point; point plus point has $w = 2$, which is a signal that something's off.

#### The Building Blocks

All the $3\times 3$ matrices from Part 2 slot into the top-left corner of a $4\times 4$ with a 1 in the bottom-right. Here are the helpers from `code/wireframe.py`:

```python
def translate(tx, ty, tz):
    T = np.eye(4)
    T[:3, 3] = [tx, ty, tz]
    return T

def scale(sx, sy=None, sz=None):
    sy = sx if sy is None else sy
    sz = sx if sz is None else sz
    return np.diag([sx, sy, sz, 1.0])

def rot_y(deg):                        # turn around the vertical axis
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[ c, 0, s, 0],
                     [ 0, 1, 0, 0],
                     [-s, 0, c, 0],
                     [ 0, 0, 0, 1.0]])
```

A note on `rot_y`: the minus sign sits on the bottom-left $\sin$, not the top-right as in the 2D rotation of Section 10. That's not a typo. Rotating around $y$ by a positive angle (right-hand rule, thumb up the $y$-axis) turns $z$ toward $x$, and working out where $\mathbf{e}_1$ and $\mathbf{e}_3$ go gives that layout. If you ever doubt a rotation matrix, check where it sends the basis vectors.

#### The Model Matrix

To place the house in the world, scaled up 20%, turned 30° and pushed one unit back, compose:

$$
M = T(0, 0, -1)\,R_y(30°)\,S(1.2).
$$

Read right to left (Section 11): scale first, then rotate, then translate. This "scale, rotate, translate" order (often abbreviated TRS for the matrix product) is the standard one in game engines, because scaling and rotating about the model's own origin is predictable, and translating last puts the result where you want it.

```python
model = translate(0, 0, -1) @ rot_y(30) @ scale(1.2)
print(model)
print(model @ p)
```

```text
[[ 1.039  0.     0.6    0.   ]
 [ 0.     1.2    0.     0.   ]
 [-0.6    0.     1.039 -1.   ]
 [ 0.     0.     0.     1.   ]]
[ 2.039  1.8   -1.069  1.   ]
```

Look at the structure: the top-left $3\times 3$ block is rotation times scale ($1.2\cos 30° \approx 1.039$, $1.2\sin 30° = 0.6$); the last column is the translation; the bottom row is $(0, 0, 0, 1)$. Every **affine** transformation (linear part plus a shift) has this shape. Check the corner by hand: scale gives $(1.8, 1.8, 0.96)$; rotating, $x' = 1.8\cos30° + 0.96\sin30° \approx 2.039$ and $z' = -1.8\sin 30° + 0.96\cos30° \approx -0.069$; translating moves $z$ to $-1.069$.

> [!TIP]
> **Rows or columns?** This guide multiplies matrices on the left of column vectors ($M\mathbf{p}$), which is the math convention and OpenGL's. DirectX-era code and some engines use row vectors ($\mathbf{p}M$), which transposes every matrix and reverses every product. Both are correct; mixing them is the bug. When porting a formula, check which convention its source uses.

> **Try It Yourself (6 mins):** (a) Write the $4\times 4$ matrix that scales by 2 and then translates by $(1, 0, 0)$. Apply it to the point $(1, 1, 1)$ and to the direction $(1, 1, 1)$. (b) What happens if you build it in the other order, translating first? Compute both products and compare the last columns.

---

### 31. The Camera: Perspective and Rendering to SVG

#### Placing the Camera (the View Matrix)

A camera is just another coordinate frame. By convention (OpenGL's), the camera sits at its own origin, looking down its own $-z$ axis, with $+y$ up and $+x$ to the right. The **view matrix** converts world coordinates into camera coordinates. Building it is a lovely use of Part 1:

1. **Forward** $\mathbf{f}$: the unit vector from the eye to the target.
2. **Right** $\mathbf{r} = \mathbf{f}\times\mathbf{up}$, normalized (cross product, Section 6, gives a vector perpendicular to both).
3. **True up** $\mathbf{u} = \mathbf{r}\times\mathbf{f}$ (the world's "up" hint may not be perpendicular to $\mathbf{f}$; this one is).
4. These three are orthonormal, so the rotation into camera axes just has them as **rows** (dot products give coordinates, Section 23), with $-\mathbf{f}$ as the third row because the camera looks down $-z$. Then translate the eye to the origin first.

```python
def look_at(eye, target, up=(0.0, 1.0, 0.0)):
    eye, target, up = (np.asarray(a, dtype=float) for a in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)                 # forward
    r = np.cross(f, up)
    r /= np.linalg.norm(r)                 # right
    u = np.cross(r, f)                     # true up
    R = np.eye(4)
    R[0, :3], R[1, :3], R[2, :3] = r, u, -f
    return R @ translate(*(-eye))
```

Put the eye at $(4, 3, 6)$, aimed at $(0, 1, 0)$ (the middle of the house). Two quick sanity checks: the eye must map to the camera origin, and the target must land straight ahead on the $-z$ axis at the right distance, $\|(4, 2, 6)\| = \sqrt{56} \approx 7.483$:

```python
V = look_at([4.0, 3.0, 6.0], (0, 1, 0))
print(V @ [4, 3, 6, 1])      # [ 0. -0.  0.  1.]
print(V @ [0, 1, 0, 1])      # [ 0.    -0.    -7.483  1.   ]
```

One gotcha: if the camera looks straight up or down, $\mathbf{f}$ is parallel to the up hint, the cross product is zero, and normalizing divides by zero. Real engines switch to another up hint in that case.

#### Perspective: Divide by Distance

In a pinhole camera, a point twice as far away looks half as big: screen position is proportional to $x/\text{distance}$. Division isn't linear, but homogeneous coordinates handle it with a sneaky move: the **projection matrix** copies the distance ($-z$ in camera space) into the $w$ slot, and a final **perspective divide** by $w$ does the division for every point at once.

$$
P = \begin{pmatrix}
\frac{f}{a} & 0 & 0 & 0 \\
0 & f & 0 & 0 \\
0 & 0 & \frac{F + N}{N - F} & \frac{2FN}{N - F} \\
0 & 0 & -1 & 0
\end{pmatrix},
\qquad f = \frac{1}{\tan(\text{fov}/2)}.
$$

Here fov is the vertical field of view, $a$ the aspect ratio (width/height), and $N$, $F$ the near and far clipping distances. The bottom row puts $-z$ into $w$; the third row squeezes depth into a range the GPU's depth buffer uses (we don't need it for wireframes, but it's in the matrix so it matches what OpenGL-style code does). After the divide, everything visible lands in the cube $[-1, 1]^3$, the **normalized device coordinates** (NDC), and a last step, the **viewport** transform, stretches that to pixels (flipping $y$, since SVG and most image formats count rows downward).

```python
def perspective(fov_deg, aspect, near=0.1, far=100.0):
    f = 1.0 / np.tan(np.radians(fov_deg) / 2)
    return np.array([[f / aspect, 0, 0, 0],
                     [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
                     [0, 0, -1, 0]])

def project(V, M, width, height):
    clip = to_h(V) @ M.T                   # rows are points: multiply by M transpose
    ndc = clip[:, :3] / clip[:, 3:4]       # perspective divide
    px = (ndc[:, 0] + 1) / 2 * width
    py = (1 - ndc[:, 1]) / 2 * height      # flip y for screen coordinates
    return np.column_stack([px, py])
```

(`to_h` appends a column of ones.) Follow one vertex, the right end of the ridge at $(1.5, 2.3, 0)$, through `P @ V` with a 45° field of view and a 240×200 image. The clip coordinates come out $(2.511, 2.487, 6.147, 6.334)$; $w = 6.334$ is its distance in front of the camera. Dividing by $w$ gives NDC $(0.396, 0.393)$, and the viewport puts it at pixel $\left(\tfrac{1.396}{2}\cdot 240,\ \tfrac{0.607}{2}\cdot 200\right) \approx (167.5, 60.7)$: right of center and above it, as you'd expect for the top-right of the house seen from the upper right.

#### Drawing It

SVG is just text: one `<line>` element per edge. The whole renderer is the pipeline from Figure 17 in a few lines:

```python
def render(V, edges, model, eye, target=(0, 1, 0), size=(240, 200), fov=45):
    W, H = size
    M = perspective(fov, W / H) @ look_at(eye, target) @ model    # one combined matrix
    return project(V, M, W, H)

P2 = render(HOUSE_V, HOUSE_E, np.eye(4), eye=[4.0, 3.0, 6.0])
lines = [f'<line x1="{P2[i,0]:.1f}" y1="{P2[i,1]:.1f}" x2="{P2[j,0]:.1f}" y2="{P2[j,1]:.1f}" '
         f'stroke="#2563eb" stroke-width="2"/>' for i, j in HOUSE_E]
svg = '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="200">' + "".join(lines) + "</svg>"
open("house.svg", "w").write(svg)
```

Open `house.svg` in a browser and there's your house, in perspective, drawn by about forty lines of linear algebra. Notice the combined matrix: projection, view and model are multiplied once (associativity, Section 11), and then every vertex costs a single $4\times 4$ multiply plus a divide.

![Four wireframe renderings of the house seen from the same camera, with the model rotated about the vertical axis by 0, 30, 60 and 90 degrees. The door is visible on the front face and the gable roof's ridge runs along the house's length.](figures/fig11_house_views.svg)

*Figure 18. Output of `code/wireframe.py`: the same camera, with the model matrix set to $R_y(0°)$, $R_y(30°)$, $R_y(60°)$ and $R_y(90°)$.*

> **Try It Yourself (8 mins):** Run `code/wireframe.py`, then change the camera's field of view from 45° to 90° and to 20°, and move the eye to keep the house about the same size on screen. What happens to the perspective (how strongly do parallel edges converge)? That's the "dolly zoom" effect film-makers use.

---

### 32. Animation, Composition Order, and Rotations in 3D

#### A Turntable

Animation is just rendering many frames with a matrix that changes over time. For a turntable, frame $k$ uses `model = rot_y(k * 3)` and the camera stays put: 120 frames is one full turn. Figure 18 is four frames of exactly that. In a real-time engine, this loop runs every 16 milliseconds or so, for every object, and the matrices come from the game state.

#### Order Matters, Visibly

Now try placing a second house 3 units to the right and turning it. Two plausible-looking ways:

- `translate(3, 0, 0) @ rot_y(90)`: rotate the house about its own center, then move it. It **spins in place** at $x = 3$.
- `rot_y(90) @ translate(3, 0, 0)`: move it out to $x = 3$, then rotate about the *world* origin. It **orbits**, swinging around to $z = -3$.

Follow the point $(1.5, 0, 0)$, the middle of the house's right wall:

```python
print(translate(3, 0, 0) @ rot_y(90) @ [1.5, 0, 0, 1])   # [ 3.   0.  -1.5  1. ]
print(rot_y(90) @ translate(3, 0, 0) @ [1.5, 0, 0, 1])   # [ 0.   0.  -4.5  1. ]
```

Neither is wrong; they're different intentions. A planet orbiting a sun is the second; a car turning in its own lane is the first. The bug is getting one when you meant the other, and the symptom ("my object flies off in a circle when I rotate it") is famous enough that most engines store position, rotation and scale separately and build the TRS matrix for you.

The same logic gives **hierarchies**: a wheel's world matrix is the car's matrix times the wheel's matrix relative to the car, $M_\text{wheel,world} = M_\text{car}\,M_\text{wheel,local}$. Move the car and the wheels follow; spin the wheel's local rotation and only it turns. Section 36 uses exactly this chain for robot arms.

#### Rotations in 3D Are Trickier Than in 2D

In 2D, rotations commute. In 3D they don't: tip a book 90° forward then 90° clockwise, and compare with the other order. The book ends up facing different ways. So any description of 3D orientation as three angles ("yaw, pitch, roll", or **Euler angles**) depends on an agreed order, and there are a dozen conventions in use. Euler angles also suffer **gimbal lock**: at certain orientations (pitch of exactly 90° in the yaw-pitch-roll convention), two of the three angles turn the object around the same axis, and you lose a degree of freedom. Spacecraft and phone sensor-fusion code avoid this.

The usual alternative is the **quaternion**, Hamilton's 1843 invention: four numbers $(w, x, y, z)$ of unit length that encode an axis and an angle, compose by a special multiplication, and interpolate smoothly ("slerp") without gimbal lock. Engines store orientations as quaternions and convert to a $3\times 3$ rotation matrix when it's time to render. You don't need the details to use them (every engine has `Quaternion` helpers and SciPy has `scipy.spatial.transform.Rotation`), and *The "Pro Enough" Guide to Trigonometry* touches on where they come from.

One more practical point: multiply thousands of rotation matrices together frame after frame and rounding errors accumulate until the result is no longer quite orthogonal: your object slowly shears and grows. The fix is to **re-orthonormalize** periodically (Gram–Schmidt or QR, Section 23, or an SVD that replaces the singular values with ones), or to keep orientations as quaternions and renormalize those.

> **Try It Yourself (6 mins):** Using `rot_x` and `rot_y` from `code/wireframe.py`, show that `rot_x(90) @ rot_y(90)` and `rot_y(90) @ rot_x(90)` are different matrices. Then apply each to the point $(0, 0, 1, 1)$ and describe where it ends up in words.

---

### 33. Calibrating an Accelerometer with Least Squares

#### The Problem

Switch from pixels to hardware. A 3-axis MEMS accelerometer (the chip in every phone and drone, which *The "Pro Enough" Guide to Embedded Electronics: ESP32, Raspberry Pi & Arduino* wires up) reports three raw integers, "counts", per reading. The datasheet gives a nominal sensitivity, but every individual chip is a little off: each axis has its own **scale error**, the axes aren't perfectly perpendicular or are slightly rotated relative to the board (**cross-axis coupling** and **misalignment**), and each axis reads something nonzero when it should read zero (**bias** or offset). A good model of all that is affine:

$$
\mathbf{r} = M\mathbf{g} + \mathbf{b} + \text{noise},
$$

where $\mathbf{g}$ is the true acceleration (in units of $g$), $\mathbf{r}$ the raw counts, $M$ a $3\times 3$ matrix and $\mathbf{b}$ a bias vector: 12 unknowns. Holding still, the only acceleration a sensor feels is gravity (strictly, the reaction to it: 1 $g$ pointing up). So if you set the sensor in known orientations, say in a 3D-printed cube jig placed on a level table on each face, corner and edge, you know $\mathbf{g}$ for each reading.

`code/calibrate.py` simulates such a sensor (nominal 1000 counts per $g$, a few percent of scale error, some cross-talk, biases of 20 to 50 counts, noise of 3 counts, fixed seed 42) and records 24 orientations. Real chips have different nominal sensitivities; the datasheet lists yours.

#### Setting It Up as Least Squares

Rather than estimate $M$ and $\mathbf{b}$ and then invert, fit the **correction** directly: we want a matrix $K$ and vector $\mathbf{c}$ with

$$
\mathbf{g} \approx K\mathbf{r} + \mathbf{c}.
$$

That's linear in the unknowns. Better yet, it's homogeneous coordinates again: append a 1 to each raw reading, and the 12 unknowns form one $4\times 3$ matrix $C$ (with $K^\mathsf{T}$ on top and $\mathbf{c}$ as the last row) solving

$$
\underbrace{\begin{pmatrix} \mathbf{r}_1^\mathsf{T} & 1 \\ \vdots & \vdots \\ \mathbf{r}_{24}^\mathsf{T} & 1 \end{pmatrix}}_{24\times 4}
C \approx
\underbrace{\begin{pmatrix} \mathbf{g}_1^\mathsf{T} \\ \vdots \\ \mathbf{g}_{24}^\mathsf{T} \end{pmatrix}}_{24\times 3}.
$$

`np.linalg.lstsq` accepts a matrix right-hand side and solves for all three columns at once:

```python
Xh = np.hstack([raw, np.ones((len(raw), 1))])        # 24 x 4
C, ssr, rank, sv = np.linalg.lstsq(Xh, G, rcond=None)
K, c = C[:3].T, C[3]
fixed = raw @ K.T + c                                 # calibrated readings, in g
```

#### Results

```text
design matrix shape: (24, 4)  rank: 4  cond: 613
recovered M = inv(K):
 [[1011.5402    8.1917   -5.186 ]
 [  -5.3156  986.6954   10.2529]
 [   4.7939   -9.3917 1020.9385]]
recovered bias = -inv(K) c: [ 35.2359 -22.3244  48.3182]
naive error: mean 66.2 mg, max 78.8 mg
fitted error: mean 3.65 mg, max 6.31 mg
```

The simulation's hidden truth was a diagonal of 1012, 987 and 1021 with off-diagonals between 4 and 11 in size, and biases of $(35, -22, 48)$; the fit recovers all of them to within about a count. (Inverting the $3\times 3$ $K$ here is fine: it's tiny and well conditioned, and we want the matrix itself, not a solve.) The payoff is in the last two lines. Converting naively with the datasheet's 1000 counts per $g$ leaves errors averaging 66 milli-$g$, about 4° of tilt error if you use the sensor as a level. After calibration the error is about 4 mg, close to the noise floor, which is all you can expect from single readings with 3 counts of noise.

A reading the fit has never seen, sensor lying flat with $z$ up: raw $(27, -10, 1069)$, naive conversion $(0.027, -0.010, 1.069)$, calibrated $(-0.003, 0.003, 1.000)$.

![Two panels of 24 orientations each. Left: the error of each reading in milli-g using the naive datasheet conversion, mostly between 50 and 80 mg. Right: after least-squares calibration, all errors are below about 6 mg.](figures/fig14_calibration.svg)

*Figure 19. Per-reading error before and after calibration (note the different vertical scales).*

#### Things a Real Calibration Must Handle

- **Conditioning.** The design matrix has condition number 613, mostly because the raw counts are around 1000 while the column of ones is 1. That's harmless here (we lose at most 3 of 16 digits), but scaling the raw data to about 1 first is a good habit.
- **Enough, and varied, orientations.** The six face-down positions are the sensible minimum (18 equations for 12 unknowns). Extra corner and edge positions average down the noise and, just as important, reveal whether the affine model is actually right: if the residuals stay large, something the model doesn't include (nonlinearity, a loose jig) is going on.
- **No jig?** If you only know that a stationary reading has magnitude 1 $g$, not its direction, the problem becomes fitting an ellipsoid to the readings. It's still solvable with least squares (an ellipsoid is a quadratic form, Section 25), followed by an eigen-decomposition to extract the correction. Magnetometers are calibrated this way.
- **Temperature.** Bias drifts with temperature; serious systems calibrate at several temperatures and interpolate.

> **Try It Yourself (8 mins):** Edit `code/calibrate.py` to use only the first 6 orientations (the faces). Does the fit still have rank 4? How do the errors on all 24 readings change? Then raise the noise to 15 counts and see how the recovered biases degrade.

---

### 34. Compressing an Image with the SVD

#### An Image Is a Matrix

A grayscale image is a grid of brightness values between 0 (black) and 1 (white), which is to say, a matrix. Our test image is 240 rows by 320 columns, generated by `code/svd_compress.py` (a sky gradient, a sun, wavy hills, a house with a door, a striped field and a little random noise, so no photograph is needed). That's 76,800 numbers.

Section 26 said any matrix is a sum of rank-1 pieces sorted by importance, and that keeping the first $k$ gives the best possible rank-$k$ approximation. A rank-1 piece $\sigma\mathbf{u}\mathbf{v}^\mathsf{T}$ is an image whose every row is a multiple of the same pattern: it can only represent things like gradients and stripes. Adding pieces adds detail.

```python
U, s, Vt = np.linalg.svd(A, full_matrices=False)
k = 20
Ak = U[:, :k] * s[:k] @ Vt[:k]          # sum of the first k rank-1 pieces
```

(`U[:, :k] * s[:k]` scales each of the first $k$ columns of $U$ by its singular value, which is the same as multiplying by the diagonal matrix, without building it.)

#### How Much Do We Keep?

Storing $A_k$ takes $k$ columns of $U$ (240 numbers each), $k$ rows of $V^\mathsf{T}$ (320 each) and $k$ singular values: $k(240 + 320 + 1)$ numbers.

| $k$ | Storage (% of original) | Relative error $\lVert A - A_k\rVert_F / \lVert A\rVert_F$ | 2-norm error ($= \sigma_{k+1}$) |
| :--- | :--- | :--- | :--- |
| 1 | 0.7% | 18.0% | 23.9 |
| 5 | 3.7% | 6.8% | 7.07 |
| 20 | 14.6% | 3.4% | 1.09 |
| 50 | 36.5% | 2.5% | 0.61 |

The first singular value is 183.7 and the next is 23.9; by the 20th they're around 1. At $k = 20$ the picture is clearly recognizable at under 15% of the storage, and the 2-norm error equals the first discarded singular value exactly, as Eckart–Young promised.

![Five grayscale images and a plot. The original synthetic landscape with sun, hills, house and striped field; the rank 1 approximation is only horizontal and vertical bands; rank 5 shows a blurry house; rank 20 and rank 50 look close to the original. The plot shows singular values on a log scale dropping steeply over the first 20 indices, then declining slowly.](figures/fig12_svd_image.svg)

*Figure 20. Rank-$k$ approximations of a 240×320 image, and its singular values on a log scale (dashed lines at $k$ = 5, 20, 50).*

#### Reading the Singular Values

The log-scale plot tells the story. The steep drop at the start is the image's **structure**: big shapes and smooth gradients that a few rank-1 pieces capture. The long, slowly sloping tail is the **noise** we added: random noise has no structure, so its energy spreads evenly across all 240 directions. That's why going from $k = 20$ to $k = 50$ barely changes the error: we're mostly adding back noise. Throwing the tail away is therefore also a **denoiser**. The same reasoning lets scientists separate signal from noise in everything from seismic data to gene expression matrices.

Things the SVD finds easy are features aligned with the rows and columns (the horizon, the field's vertical stripes). Diagonal edges and circles (the roof, the sun) need many more terms. Look closely at the $k = 5$ image and the roof is a smudge.

> [!NOTE]
> **Your photos aren't stored this way.** JPEG uses a fixed transform (the discrete cosine transform) on small 8×8 blocks, plus clever quantization tuned to human vision, and beats a global SVD easily for photographs. The SVD's strength is that it adapts to *whatever* matrix you give it, which is why it wins for data that isn't a photo: rating tables, sensor arrays, word co-occurrence counts, neural-network weight matrices.

> **Try It Yourself (6 mins):** Run `code/svd_compress.py`, then find the smallest $k$ whose relative error is below 5%, and compute its storage percentage. Next, change the noise level in `make_image` from 0.02 to 0 and rerun: what happens to the tail of the singular-value plot?

---

### 35. Finding a Scan's Orientation with PCA

#### The Problem

A 3D scanner (a depth camera, a lidar, a phone's photogrammetry app) gives you a cloud of points, not a neat list of vertices and edges, and the object can be sitting at any angle. Before you can compare a scan to a model, measure it or render it upright, you need its orientation. PCA gives a fast first answer: the principal axes of the point cloud are the object's natural axes, longest first.

`code/pca_scan.py` simulates a scan. It samples about 1,400 points along the edges of our house, adds 3 cm of noise (in model units), then rotates the cloud by a "secret" pose (25° about $x$ after $-40°$ about $y$) and moves it away from the origin. The program then forgets the pose and tries to recover it.

#### The Method

```python
mu = scan.mean(axis=0)
Xc = scan - mu                                   # 1. center
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)  # 2. SVD of the centered cloud
axes = Vt                                        # 3. rows = principal directions
aligned = Xc @ axes.T                            # 4. coordinates in the PCA frame
```

Steps 1 to 3 are Section 27 exactly. Step 4 is a change of basis (Section 14): the rows of `axes` are orthonormal, so dotting each point with them gives its coordinates in the new frame, and the rotation's inverse is its transpose.

Two practical wrinkles, both from earlier sections:

- **Signs are arbitrary** (Sections 19 and 23). Each principal axis could point either way. On this house model, the floor and front door give both height ($y$) and depth ($z$) a consistent negative third moment (skew), so the script flips PC2 and PC3 whenever their skew is positive to match the model's orientation.
- **Handedness.** Because the house is left-right symmetric along its length ($x$), its third moment along PC1 is near zero. The script sets PC1's sign using right-handedness: if the three axes have determinant $-1$ (a reflection, Section 12), flip PC1 to make a proper rotation.

#### Results

```text
variances along PCs: [1.443 0.662 0.447]  explained: [0.565 0.26  0.175]
house x (length): best match PC1, angle error 0.09 deg
house y (height): best match PC2, angle error 6.82 deg
house z (depth): best match PC3, angle error 6.82 deg
```

![Left: a grey point cloud of the house at an odd tilted angle. Right: the same points after PCA alignment, upright, overlaid with the original wireframe model in red; the points and the wireframe nearly coincide, with a slight tilt.](figures/fig13_pca_scan.svg)

*Figure 21. The scan as received (left) and after PCA alignment, with the true model in red (right).*

The long axis is recovered almost perfectly, within a tenth of a degree. Height and depth come out about 7° off, and that's a genuine lesson rather than a bug. PCA answers "in which directions is the *material* spread out?", not "which way is the house meant to stand?". The door adds points low down on the front face only, which correlates height with depth slightly and tilts those two principal axes. Delete the door's edges from the sample and rerun, and the height and depth errors drop to about a quarter of a degree.

When you need better than PCA, the standard next step is to match the scan to the model point-by-point and solve for the best rotation directly. Given matched pairs, the optimal rotation comes from one SVD of a $3\times 3$ matrix (the **Kabsch algorithm**, also known as orthogonal Procrustes); without known matches, **ICP** (iterative closest point) alternates between guessing matches and solving Kabsch. PCA is the usual way to get ICP a good starting pose. So the whole pipeline, from first guess to final alignment, is SVDs.

#### Project Wireframe: What You Used

| Step | Linear algebra |
| :--- | :--- |
| Model | Vectors as points, one per row (Sections 3, 29) |
| Placement | Homogeneous coordinates, composition, TRS order (Sections 11, 30) |
| Camera | Cross products, orthonormal frames, inverse = transpose (Sections 6, 23, 31) |
| Perspective | $4\times 4$ projection, divide by $w$ (Section 31) |
| Animation | Non-commuting rotations, hierarchies (Section 32) |
| Calibration | Affine least squares with a matrix right-hand side (Sections 24, 33) |
| Compression | SVD, Eckart–Young, signal vs noise (Sections 26, 34) |
| Orientation | PCA, sign and handedness fixes, change of basis (Sections 12, 27, 35) |

> **Try It Yourself (8 mins):** In `code/pca_scan.py`, remove the three door edges from the list that gets sampled (use `HOUSE_E[:-3]`), rerun, and compare the angle errors. Then make the house's depth equal to its height and rerun: why does PCA now struggle to tell those two axes apart?

## Part 6: Applications, Troubleshooting and Where to Go Next

### 36. Robot Arms: Kinematics in Outline

#### Forward Kinematics: Where Is the Hand?

A robot arm is a chain of rigid links joined by motors. Given the joint angles, where is the gripper? That's **forward kinematics**, and it's Section 32's hierarchy idea exactly: each joint contributes a rotation, each link a translation, and the gripper's pose is the product of the whole chain.

Take a planar two-link arm (think of a desk lamp moving in one vertical plane, or a SCARA robot seen from above), with link lengths $L_1 = 1.0$ and $L_2 = 0.8$ and joint angles $\theta_1$ (shoulder, from the horizontal) and $\theta_2$ (elbow, relative to the first link). In 2D homogeneous coordinates ($3\times 3$ matrices, the 2D version of Section 30):

$$
T = R(\theta_1)\,T_x(L_1)\,R(\theta_2)\,T_x(L_2),
$$

read right to left as: from the gripper, slide back along link 2, undo the elbow turn, slide back along link 1, undo the shoulder turn. The gripper's position is the last column of $T$. Multiplying out gives the formula you'd get from trigonometry directly:

$$
\begin{aligned}
x &= L_1\cos\theta_1 + L_2\cos(\theta_1 + \theta_2), \\
y &= L_1\sin\theta_1 + L_2\sin(\theta_1 + \theta_2).
\end{aligned}
$$

At $\theta_1 = 30°$, $\theta_2 = 45°$ the tip is at $(1.073, 1.273)$. For a six-joint industrial arm, the chain has six rotations and six link transforms in 3D ($4\times 4$ matrices), usually written with a standard bookkeeping scheme called **Denavit–Hartenberg parameters**, but it's the same product.

#### The Jacobian: Small Moves

Now ask how the tip moves when the joints move a little. For small joint velocities $\dot{\boldsymbol\theta}$, the tip velocity is a *linear* function of them, given by the **Jacobian** matrix of partial derivatives (*The "Pro Enough" Guide to Calculus* covers partial derivatives):

$$
\dot{\mathbf{x}} = J\,\dot{\boldsymbol\theta}, \qquad
J = \begin{pmatrix}
-L_1\sin\theta_1 - L_2\sin(\theta_1 + \theta_2) & -L_2\sin(\theta_1 + \theta_2) \\
L_1\cos\theta_1 + L_2\cos(\theta_1 + \theta_2) & L_2\cos(\theta_1 + \theta_2)
\end{pmatrix}.
$$

Each column says how the tip moves when one joint turns. This is the deep reason linear algebra runs robotics: the arm is nonlinear, but at any instant its small motions are linear, and the Jacobian is that linear map.

```python
J = jac(np.radians(30), np.radians(45))
print(J @ [0.1, 0.2])                     # tip velocity: [-0.2818  0.1487]
print(np.linalg.solve(J, [0.0, 0.1]))     # joint rates to move straight up: [ 0.1366 -0.225 ]
```

The second line is the useful direction, **inverse kinematics** by small steps: to move the tip straight up at 0.1 units per second, turn the shoulder at $+0.137$ rad/s and the elbow at $-0.225$ rad/s. Controllers do this every few milliseconds.

#### Singularities

The determinant of this Jacobian works out to $L_1L_2\sin\theta_2$ (Section 12). When the arm is fully stretched or folded ($\theta_2 = 0°$ or $180°$), it's zero: the Jacobian is singular and there's a direction (straight along the arm) the tip can't move instantly, no matter how fast the motors turn. Near that pose, the solve demands huge joint speeds. The condition number tells you how close you are: about 5.9 at $\theta_2 = 45°$, about 56 at $\theta_2 = 5°$, and infinite at $0°$. Real controllers watch it and slow down or use damped least squares near singularities, which is Section 28's conditioning lesson with motors attached.

> **Try It Yourself (6 mins):** For the same arm, compute the tip position at $\theta_1 = 90°$, $\theta_2 = -90°$ by hand. Then compute the Jacobian's determinant there and say whether the arm can move freely in every direction at that pose.

---

### 37. Circuits and Networks: Kirchhoff as a Linear System

#### Nodal Analysis

Every circuit simulator, from a free online one to the SPICE engines inside professional tools, ends up solving linear systems. Here's how a resistor network becomes $G\mathbf{v} = \mathbf{i}$.

Take three nodes plus ground. A 10 mA current source feeds node 1. Resistors connect: node 1 to ground (1 kΩ), node 1 to node 2 (2 kΩ), node 2 to ground (4 kΩ), node 2 to node 3 (1 kΩ), node 3 to ground (2 kΩ). Unknowns: the three node voltages. **Kirchhoff's current law** says current in equals current out at every node, and **Ohm's law** says the current through a resistor is the voltage across it times its conductance $1/R$. Working in milliamps, volts and millisiemens (conductance of a 1 kΩ resistor is 1 mS), node 1 gives

$$
\frac{v_1}{1} + \frac{v_1 - v_2}{2} = 10,
$$

and likewise for the others. Collected into a matrix:

$$
\begin{pmatrix} 1.5 & -0.5 & 0 \\ -0.5 & 1.75 & -1 \\ 0 & -1 & 1.5 \end{pmatrix}
\begin{pmatrix} v_1 \\ v_2 \\ v_3 \end{pmatrix}
=
\begin{pmatrix} 10 \\ 0 \\ 0 \end{pmatrix}.
$$

The pattern is easy to fill in by eye: each diagonal entry is the total conductance touching that node; each off-diagonal entry is minus the conductance between two nodes. So $G$ is symmetric (Section 25), and for any network connected to ground it's positive definite, which means Cholesky works and the solution is unique.

```python
G = np.array([[1.5, -0.5, 0.0], [-0.5, 1.75, -1.0], [0.0, -1.0, 1.5]])
print(np.linalg.solve(G, [10.0, 0, 0]))     # [7.8788 3.6364 2.4242] volts
```

Sanity check by power: the source delivers $10\ \mathrm{mA}\times 7.879\ \mathrm{V} \approx 78.8\ \mathrm{mW}$, and summing $i^2R$ over the five resistors gives the same 78.8 mW.

#### The Structure Underneath: $A^\mathsf{T}CA$

There's a beautiful factorization hiding here. Write the **incidence matrix** $A$: one row per resistor, one column per node, with $+1$ where the resistor leaves a node and $-1$ where it enters (ground's column dropped). Then:

- $A\mathbf{v}$ is the voltage across each resistor (a difference of node voltages),
- $C$ (diagonal conductances) turns those into currents, $\mathbf{i}_\text{branch} = CA\mathbf{v}$,
- $A^\mathsf{T}$ adds up the currents at each node: Kirchhoff's current law is $A^\mathsf{T}\mathbf{i}_\text{branch} = \mathbf{i}_\text{source}$.

Chain them and $G = A^\mathsf{T}CA$. The code in `code/part6_applications.py` builds $G$ exactly this way and gets the matrix above. The same $A^\mathsf{T}CA$ pattern describes spring networks and trusses (with stiffness in $C$), water and gas pipe networks, heat flow, and the graph Laplacians used in network analysis and machine learning on graphs. It's a recurring theme in Gilbert Strang's applied-mathematics books, and once you've seen it you notice it everywhere.

Capacitors and inductors make the equations differential instead of algebraic, and transistors make them nonlinear, but simulators handle both by linearizing and solving a system like this at every time step and every Newton iteration. *The "Pro Enough" Guide to Electronics Fundamentals* teaches the circuits themselves.

> **Try It Yourself (6 mins):** Remove the 2 kΩ resistor from node 3 to ground. Write the new $3\times 3$ matrix $G$, solve it, and explain in one sentence why $v_3$ now equals $v_2$.

---

### 38. Embeddings, Attention and Recommendations

The biggest consumer of matrix multiplications on Earth today is machine learning, and the three ideas in this section explain a surprising amount of it. *The "Pro Enough" Guide to Building LLMs* takes all of them much further; here's the linear algebra core.

#### Embeddings: Meaning as Direction

An **embedding** maps each item (a word, a token, a product, a user, an image) to a vector of a few hundred to a few thousand numbers, learned so that similar items get similar vectors. "Similar" is measured by the dot product or cosine similarity (Section 5). Semantic search, retrieval for chatbots, duplicate detection and "more like this" features are all a nearest-neighbor search by cosine similarity, at scale.

Here's a hand-made toy with four interpretable dimensions (royalty, maleness, femaleness, fruitiness). Real learned dimensions aren't interpretable like this, which is why this is a toy:

```python
words = ["king", "queen", "man", "woman", "apple"]
E = np.array([[0.9, 0.8, 0.1, 0.0],
              [0.9, 0.1, 0.8, 0.0],
              [0.1, 0.9, 0.1, 0.1],
              [0.1, 0.1, 0.9, 0.1],
              [0.0, 0.1, 0.1, 0.9]])
En = E / np.linalg.norm(E, axis=1, keepdims=True)
target = E[0] - E[2] + E[3]                  # king - man + woman
print(En @ (target / np.linalg.norm(target)))
```

```text
[0.5852 0.9948 0.1543 0.7715 0.0776]
```

"King minus man plus woman" lands closest to "queen" (0.995). Early word-embedding research in the 2010s reported analogies like this emerging from real learned vectors, with the caveat that it works for some relationships and not others. Note also the matrix trick: `En @ En.T` gives every pairwise similarity at once, a "Gram matrix".

#### Attention: Weighted Averages Chosen by Dot Products

The transformer architecture behind modern LLMs (introduced in the 2017 paper "Attention Is All You Need") is built around **attention**. Each token's vector $\mathbf{x}$ is multiplied by three learned matrices to get a **query**, a **key** and a **value**. Stack the tokens as rows of $X$:

$$
Q = XW_Q,\quad K = XW_K,\quad V = XW_V, \qquad
\text{Attention} = \operatorname{softmax}\!\left(\frac{QK^\mathsf{T}}{\sqrt{d}}\right)V.
$$

In words: every token's query is dotted with every token's key ($QK^\mathsf{T}$, a matrix of similarity scores); the scores are scaled by $\sqrt{d}$ (the vector length, to keep the numbers in a sensible range) and turned into weights that sum to 1 along each row by the softmax; and each token's output is the weighted average of all the value vectors. A token "attends" to the tokens whose keys match its query.

```python
X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])     # 3 tokens, d = 2
Wq = Wk = np.eye(2)
Wv = np.array([[1.0, 2.0], [3.0, 4.0]])
Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(2)
w = np.exp(scores - scores.max(axis=1, keepdims=True))   # stable softmax
w /= w.sum(axis=1, keepdims=True)
print(w)            # row 3: [0.2483 0.2483 0.5035]
print(w @ V)
```

Token 3, $(1, 1)$, matches itself best, so it puts about half its weight on its own value and a quarter on each of the others. A real model does this with vectors of thousands of components, dozens of attention "heads" in parallel, and many layers, on thousands of tokens at once: which is why LLM hardware is judged by how fast it multiplies matrices.

#### Recommendations: Low Rank Again

Five users rate four movies (two action films, then two romances):

$$
R = \begin{pmatrix}
5 & 4 & 1 & 1 \\
4 & 5 & 1 & 2 \\
1 & 1 & 5 & 4 \\
2 & 1 & 4 & 5 \\
5 & 5 & 2 & 1
\end{pmatrix}.
$$

Its singular values are $13.4, 7.1, 1.4, 1.1$: two big, two small. So $R$ is nearly rank 2, and the rank-2 SVD approximation reproduces every rating to within about 0.5. The two right singular vectors are "taste axes": the first is roughly "likes movies at all", the second contrasts action against romance (it has positive weights on the first two movies and negative on the last two). Each user is summarized by two numbers saying where they sit on those axes, each movie by two numbers saying how much of each taste it serves, and a predicted rating is a dot product of the two.

Real rating matrices are mostly *missing* entries, so recommenders don't take a plain SVD; they fit a low-rank factorization $R \approx UV^\mathsf{T}$ to the observed entries only, typically by alternating least squares (fix $V$, solve for $U$ by Section 24; fix $U$, solve for $V$; repeat) or by gradient descent. Matrix factorization methods like this were central to the winning entries of the Netflix Prize competition (2006 to 2009) and remain a standard baseline today.

> **Try It Yourself (6 mins):** Add a sixth user who rated movie 1 a 5 and movie 3 a 1, with the other two unknown. Using the taste axes from `code/part6_applications.py`, decide (without fancy code) whether to recommend movie 2 or movie 4 to them, and explain using the action-versus-romance axis.

---

### 39. My Matrices Misbehave, Now What? The Debugging Playbook

Most linear algebra bugs are not deep. They're one of about ten classics, and a calm checklist finds them faster than staring. Work down this list.

```mermaid
flowchart TD
  S["Wrong answer or crash"] --> SH(["Shapes what you expect?"])
  SH -- "no" --> F1["Print .shape everywhere; fix rows vs columns, 1D vs 2D"]
  SH -- "yes" --> OP(["Used @ (not *) and the right order?"])
  OP -- "no" --> F2["Fix the operator or the multiplication order"]
  OP -- "yes" --> CO(["np.linalg.cond reasonable?"])
  CO -- "huge" --> F3["Near-singular: rescale, rethink, lstsq, regularize"]
  CO -- "fine" --> SM["Test on a tiny case you can do by hand"]
```

*Figure 22. Triage order for a misbehaving matrix computation.*

#### 1. Shape Mismatches

**Symptom:** `ValueError: matmul: Input operand 1 has a mismatch in its core dimension 0 ...`, or a result with a surprising shape. **Fix:** print `.shape` for every array in the expression and write them side by side: $(m\times n)(n\times p)$. The inner sizes must match.

#### 2. Row vs Column Vectors (and 1D Arrays)

A NumPy 1D array of shape `(3,)` is neither a row nor a column, and that's usually fine. The trouble comes from shapes `(3, 1)` and `(1, 3)` meeting through **broadcasting**: `a - b` with shapes `(3, 1)` and `(3,)` silently produces a $3\times 3$ matrix, not a 3-vector.

```python
a = np.array([[1.0], [2.0], [3.0]])   # (3, 1)
b = np.array([1.0, 2.0, 3.0])         # (3,)
print((a - b).shape)                  # (3, 3)  surprise!
```

**Fix:** decide on a convention (1D arrays for vectors, or explicit columns everywhere), use `.ravel()` or `.reshape(-1, 1)` at boundaries, and add `assert x.shape == (n,)` in functions that care. Also remember the data convention: points as **rows** means `V @ M.T`, not `M @ V` (Section 29).

#### 3. `*` vs `@`

`A * B` multiplies element by element; `A @ B` is matrix multiplication. With two square matrices of the same size, both run without error and give different answers. **Fix:** use `@` for linear algebra, `*` only when you mean elementwise. (Old code may use `np.dot` or the deprecated `np.matrix` class, where `*` *did* mean matrix multiply; convert it.)

#### 4. Multiplication Order

$AB \neq BA$ (Section 11). Symptoms: an object that orbits instead of spinning, a robot arm bent the wrong way, a camera that rotates around the world origin. **Fix:** read the product right to left in words ("scale, then rotate, then translate") and check the pipeline against one point you can compute by hand.

#### 5. Singular or Nearly Singular Matrices

**Symptoms:** `LinAlgError: Singular matrix`; or worse, no error and coefficients like $10^{12}$ that flip sign when the data changes slightly. **Fix:** check `np.linalg.cond(A)` and `np.linalg.matrix_rank(A)`. A condition number near $10^{16}$ means singular in practice. Then ask why: duplicate or redundant columns (a feature that's the sum of two others), units of wildly different size, too few data points, a robot at a singular pose. Use `lstsq`, rescale, drop redundant variables, or regularize (Section 28). And don't use `det` to test this.

#### 6. Degrees vs Radians

`np.sin`, `np.cos` and friends take **radians**. A rotation by "30" is a rotation by about 1719°. **Fix:** `np.radians(deg)` at the boundary, and name variables `angle_deg` or `angle_rad`.

#### 7. Eigenvectors and SVD Vectors "Disagree" Between Tools

NumPy, SymPy, MATLAB and your textbook may report eigenvectors that differ by a sign or a scale factor, or list eigenvalues in a different order. Singular vectors and principal components flip signs too. **None of this is a bug**: any nonzero multiple of an eigenvector is an eigenvector (Section 19). **Fix:** compare directions, not raw numbers (check that $|\cos\theta| \approx 1$ between them, or that $A\mathbf{v} \approx \lambda\mathbf{v}$), sort eigenvalues yourself, and if you need consistent signs across runs, fix them with a rule (largest component positive, or Section 35's skew rule). Also use `eigh` for symmetric matrices: it returns real eigenvalues in ascending order, while `eig` (from NumPy 2.5 on) always returns a complex array, even when every imaginary part is zero. Code written for older NumPy that compares `eig` output with floats may need a `.real`.

#### 8. Floating-Point Comparisons

`x == 0.3` fails for `x = 0.1 + 0.2`. **Fix:** `np.isclose`, `np.allclose`, and tolerances in rank decisions (`matrix_rank` has one built in).

#### 9. Integer Arrays

`np.array([[1, 2], [3, 4]])` has an integer dtype. Assign a float into it and it's silently truncated: `A[0, 0] = 0.5` stores 0. **Fix:** create matrices with `dtype=float` or write `1.0` in at least one entry. (SymPy is the opposite: integers stay exact fractions, which is what you want for row reduction.)

#### 10. Views vs Copies

`B = A` doesn't copy a NumPy array; both names point to the same data, and modifying `B` modifies `A`. Slices like `A[:, 0]` are also views. **Fix:** `B = A.copy()` when you intend to modify.

#### The Universal Fallback: Shrink It

When stuck, make the smallest version of the problem you can do by hand: a $2\times 2$ instead of a $200\times 200$, the identity matrix as input, a single test point, a rotation of exactly 90°. Run your code on it and compare with paper. Then test with known answers: build $\mathbf{b} = A\mathbf{x}$ from a chosen $\mathbf{x}$ and check you get $\mathbf{x}$ back, as Section 28 did. Nearly every linear algebra bug confesses on a $2\times 2$.

> **Try It Yourself (6 mins):** Each line below has one classic bug. Predict what it prints, then fix it: (a) `R = np.array([[np.cos(90), -np.sin(90)], [np.sin(90), np.cos(90)]]); print(R @ [1, 0])` meant to rotate by 90°. (b) `A = np.eye(2); print(A * np.array([[1, 2], [3, 4]]))` meant to multiply by the identity. (c) `A = np.array([[1, 2], [3, 4]]); A[0, 0] = 0.5; print(A)`.

---

### 40. Where Linear Algebra Goes Next

You now have the working core: vectors and spaces, matrices as transformations, solving systems, eigenvalues, orthogonality, least squares, the SVD, and enough numerical sense to stay out of trouble. Here's where it leads.

- **Abstract vector spaces and proofs.** Functions, polynomials and signals are vectors too, and a proof-based course (Axler's *Linear Algebra Done Right* is the classic, and free) rebuilds the subject from the axioms up, with less computation and more "why". *The "Pro Enough" Guide to Mathematical Proofs* is the bridge.
- **Fourier analysis and signal processing.** The Fourier transform is a change of basis to sines and cosines, which happen to be eigenvectors of every time-invariant linear system. The FFT is a fast way to multiply by that basis matrix.
- **Quantum mechanics.** A quantum state is a unit vector in a complex vector space (a **Hilbert space**, possibly infinite-dimensional), measurements are symmetric (Hermitian) matrices, measurement outcomes are their eigenvalues, and time evolution is a unitary matrix, the complex cousin of a rotation. *The "Pro Enough" Guide to Quantum Mechanics* picks it up from there.
- **Differential equations.** Linear systems $\mathbf{x}' = A\mathbf{x}$, the matrix exponential, and vibration modes are Section 22 done properly in *The "Pro Enough" Guide to Differential Equations*.
- **Numerical linear algebra.** Iterative solvers (conjugate gradient, GMRES), sparse matrices, randomized SVD, and how LAPACK and GPUs actually do it. Trefethen and Bau is the classic text.
- **Optimization and machine learning.** Gradients, Hessians, convexity and the linear algebra of neural networks; *The "Pro Enough" Guide to Building LLMs* and *The "Pro Enough" Guide to Statistics & Probability* continue the thread.
- **Tensors.** Arrays with more than two indices (an RGB video is height × width × color × time). Deep-learning frameworks call every array a tensor; the mathematician's version (multilinear algebra) is a deeper subject.
- **Graphics and geometry.** Projective geometry (the real theory behind homogeneous coordinates), quaternions and geometric algebra, and the linear algebra of shading and physics in game engines.

The most important next step is the same one this guide has pushed all along: when you meet a new problem, ask "what adds and scales here?", write it as vectors and a matrix, draw the $2\times 2$ picture, and then let the computer do the big version.

> **Try It Yourself (10 mins):** Pick one thing you use this week, a photo filter, a game, a fitness tracker, a spreadsheet trend line, and write three sentences: what the vectors are, what matrix acts on them, and which section of this guide covers the operation.

## Appendix A: The "Pro Enough" Linear Algebra Cheat Sheet

### Vectors

| You want | Formula | NumPy |
| :--- | :--- | :--- |
| Add, scale | $\mathbf{v} + \mathbf{w}$, $c\mathbf{v}$ (componentwise) | `v + w`, `c * v` |
| Length (2-norm) | $\lVert\mathbf{v}\rVert = \sqrt{v_1^2 + \cdots + v_n^2}$ | `np.linalg.norm(v)` |
| Unit vector | $\mathbf{v}/\lVert\mathbf{v}\rVert$ | `v / np.linalg.norm(v)` |
| Dot product | $\mathbf{v}\cdot\mathbf{w} = \sum v_iw_i = \lVert\mathbf{v}\rVert\lVert\mathbf{w}\rVert\cos\theta$ | `v @ w` |
| Angle | $\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\lVert\mathbf{v}\rVert\lVert\mathbf{w}\rVert}$ | `np.degrees(np.arccos(...))` |
| Projection of $\mathbf{w}$ on $\mathbf{v}$ | $\frac{\mathbf{w}\cdot\mathbf{v}}{\mathbf{v}\cdot\mathbf{v}}\mathbf{v}$ | `(w @ v) / (v @ v) * v` |
| Cross product (3D) | $\perp$ to both, length = parallelogram area | `np.cross(a, b)` |
| Independent? | rank = number of vectors | `np.linalg.matrix_rank(np.column_stack(...))` |

### Matrices

| You want | Formula or fact | NumPy |
| :--- | :--- | :--- |
| Apply to a vector | $A\mathbf{x}$ = combination of columns | `A @ x` |
| Compose ($B$ first, then $A$) | $AB$; generally $AB \neq BA$ | `A @ B` |
| Shapes | $(m\times n)(n\times p) = (m\times p)$ | `A.shape` |
| Transpose | $(AB)^\mathsf{T} = B^\mathsf{T}A^\mathsf{T}$ | `A.T` |
| Identity | $AI = IA = A$ | `np.eye(n)` |
| 2×2 determinant | $ad - bc$ = signed area scale | `np.linalg.det(A)` |
| Determinant rules | $\det(AB) = \det A\det B$; $\det A = 0 \iff$ singular | |
| 2×2 inverse | $\frac{1}{ad - bc}\begin{pmatrix}d & -b\\-c & a\end{pmatrix}$ | `np.linalg.inv(A)` (rarely) |
| Inverse rules | $(AB)^{-1} = B^{-1}A^{-1}$; orthogonal $Q^{-1} = Q^\mathsf{T}$ | |
| Rotation by $\theta$ (2D) | $\begin{pmatrix}\cos\theta & -\sin\theta\\ \sin\theta & \cos\theta\end{pmatrix}$ | `np.radians` first! |
| Projection onto unit $\mathbf{u}$ | $\mathbf{u}\mathbf{u}^\mathsf{T}$, with $P^2 = P$ | `np.outer(u, u)` |
| Change of basis | $\mathbf{x} = P\mathbf{c}$, $\mathbf{c} = P^{-1}\mathbf{x}$; $B = P^{-1}AP$ | `np.linalg.solve(P, x)` |

### Solving Systems

| Situation | What to use | Note |
| :--- | :--- | :--- |
| Square, nonsingular | `np.linalg.solve(A, b)` | LU with partial pivoting; never `inv(A) @ b` |
| Symmetric positive definite | `scipy.linalg.cho_factor`, `cho_solve` | About twice as fast as LU |
| Same $A$, many $\mathbf{b}$ | `scipy.linalg.lu_factor`, `lu_solve` | Factor once |
| More equations than unknowns | `np.linalg.lstsq(A, b, rcond=None)` | Minimizes $\lVert A\mathbf{x} - \mathbf{b}\rVert$ |
| Exact, small, by hand | `sp.Matrix(...).rref()`, `sp.linsolve` | Pivots, free variables |
| Large and sparse | `scipy.sparse.linalg.spsolve`, `cg`, `gmres` | Skip the zeros |
| Is it near-singular? | `np.linalg.cond(A)` | Lose about $\log_{10}\kappa$ digits |

### Rank and Subspaces ($m\times n$, rank $r$)

| Subspace | Dimension | Meaning |
| :--- | :--- | :--- |
| Column space $C(A)$ | $r$ | Reachable $\mathbf{b}$ |
| Null space $N(A)$ | $n - r$ | Inputs crushed to $\mathbf{0}$ |
| Row space $C(A^\mathsf{T})$ | $r$ | $\perp$ to the null space |
| Left null space $N(A^\mathsf{T})$ | $m - r$ | Consistency checks on $\mathbf{b}$ |

Rank–nullity: $r + (n - r) = n$. Solutions: particular + anything in $N(A)$.

### Decompositions

| Name | Form | Exists when | Used for | NumPy/SciPy |
| :--- | :--- | :--- | :--- | :--- |
| LU | $PA = LU$ | Square (with pivoting) | Solving | `scipy.linalg.lu` |
| Cholesky | $A = LL^\mathsf{T}$ | Symmetric positive definite | Fast solving, PD test | `np.linalg.cholesky` |
| QR | $A = QR$ | Always | Least squares, eigenvalue algorithms | `np.linalg.qr` |
| Eigen | $A = PDP^{-1}$ | $n$ independent eigenvectors | Powers, dynamics, Markov | `np.linalg.eig` |
| Spectral | $A = Q\Lambda Q^\mathsf{T}$ | Symmetric | Quadratic forms, PCA | `np.linalg.eigh` |
| SVD | $A = U\Sigma V^\mathsf{T}$ | Always | Rank, conditioning, low rank, PCA | `np.linalg.svd` |

### Eigenvalues and Friends

| Fact | Formula |
| :--- | :--- |
| Definition | $A\mathbf{v} = \lambda\mathbf{v}$, $\mathbf{v} \neq \mathbf{0}$ |
| Characteristic polynomial | $\det(A - \lambda I) = 0$; 2×2: $\lambda^2 - (\operatorname{tr}A)\lambda + \det A$ |
| Checks | $\sum\lambda_i = \operatorname{tr}A$, $\prod\lambda_i = \det A$ |
| Powers | $A^k = PD^kP^{-1}$ |
| Continuous stability ($\mathbf{x}' = A\mathbf{x}$) | All $\operatorname{Re}\lambda < 0$ |
| Discrete stability ($\mathbf{x}_{k+1} = M\mathbf{x}_k$) | All $\lvert\lambda\rvert < 1$ |
| Markov steady state | Eigenvector for $\lambda = 1$, scaled to sum to 1 |
| Singular values | $\sigma_i = \sqrt{\lambda_i(A^\mathsf{T}A)}$ |
| Best rank-$k$ (Eckart–Young) | $A_k = \sum_{i \le k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\mathsf{T}$, error $\lVert A - A_k\rVert_2 = \sigma_{k+1}$ |
| Condition number | $\kappa = \sigma_{\max}/\sigma_{\min}$ |

### Least Squares and PCA

| Job | Formula | Code |
| :--- | :--- | :--- |
| Normal equations (for understanding) | $X^\mathsf{T}X\hat{\mathbf{c}} = X^\mathsf{T}\mathbf{y}$ | |
| Fit (for real) | minimize $\lVert\mathbf{y} - X\mathbf{c}\rVert^2$ | `np.linalg.lstsq(X, y, rcond=None)` |
| Line fit design matrix | columns $[1, x]$ | `np.column_stack([np.ones_like(x), x])` |
| Affine fit | append a column of ones | `np.hstack([X, np.ones((n, 1))])` |
| PCA | center, then SVD; PCs = rows of $V^\mathsf{T}$, variances $\sigma_i^2/(n-1)$ | `np.linalg.svd(X - X.mean(0), full_matrices=False)` |

### Graphics (Homogeneous Coordinates, Column Vectors)

| Job | Matrix or rule |
| :--- | :--- |
| Point / direction | $(x, y, z, 1)$ / $(x, y, z, 0)$ |
| Translate | identity with $(t_x, t_y, t_z)$ in the last column |
| Model matrix | $M = T\,R\,S$ (scale, then rotate, then translate) |
| Full pipeline | $\text{clip} = P\,V\,M\,\mathbf{p}$, then divide by $w$, then viewport |
| Points stored as rows | `V_h @ M.T` |
| Camera frame | $\mathbf{f}$ = forward, $\mathbf{r} = \mathbf{f}\times\mathbf{up}$, $\mathbf{u} = \mathbf{r}\times\mathbf{f}$ |
| Child in a hierarchy | $M_\text{world} = M_\text{parent}M_\text{local}$ |

### Greek Letters in This Guide

| Letter | Name | Used for |
| :--- | :--- | :--- |
| $\lambda$, $\Lambda$ | lambda | Eigenvalues; diagonal matrix of eigenvalues |
| $\sigma$, $\Sigma$ | sigma | Singular values; their diagonal matrix |
| $\theta$ | theta | Angles |
| $\kappa$ | kappa | Condition number |
| $\varphi$, $\psi$ | phi, psi | Roots in Binet's formula (golden ratio and its partner) |
| $\tau$ | tau | Torque |

---

## Appendix B: The "Pro Enough" Glossary

### A
- **Affine transformation:** A linear transformation followed by a shift (translation); a $4\times 4$ matrix with bottom row $(0, 0, 0, 1)$ in homogeneous coordinates.
- **Alternating least squares (ALS):** Fitting a factorization $R \approx UV^\mathsf{T}$ by solving for $U$ with $V$ fixed, then $V$ with $U$ fixed, repeatedly.
- **Associative:** $(AB)C = A(BC)$; lets you combine a chain of matrices once.
- **Attention:** The transformer operation $\operatorname{softmax}(QK^\mathsf{T}/\sqrt d)V$: weighted averages of value vectors with weights from query–key dot products.
- **Augmented matrix:** $[A \mid \mathbf{b}]$, coefficients with the right-hand side attached, used in elimination.

### B
- **Back substitution:** Solving an upper-triangular system from the last equation upward.
- **Back-face culling:** Skipping triangles that face away from the camera, decided by the sign of a dot product.
- **Basis:** A set of vectors that spans a space and is linearly independent; every vector has exactly one recipe in it.
- **Bias (sensor):** A constant offset a sensor reports when the true value is zero.
- **Binet's formula:** Closed form for Fibonacci numbers, $F_n = (\varphi^n - \psi^n)/\sqrt5$, from diagonalization.
- **BLAS (Basic Linear Algebra Subprograms):** The standard low-level library interface for vector and matrix operations under NumPy, MATLAB and others.
- **Broadcasting:** NumPy's rule for combining arrays of different shapes by stretching size-1 dimensions; useful, and a source of silent shape bugs.

### C
- **Change of basis:** Re-describing vectors (and transformations) in different coordinates, $\mathbf{x} = P\mathbf{c}$ and $B = P^{-1}AP$.
- **Characteristic polynomial:** $\det(A - \lambda I)$; its roots are the eigenvalues.
- **Cholesky decomposition:** $A = LL^\mathsf{T}$ for symmetric positive definite $A$, with $L$ lower triangular.
- **Clip space:** Homogeneous coordinates after the projection matrix, before the divide by $w$.
- **Cofactor expansion:** Computing a determinant by expanding along a row with alternating signs.
- **Column picture:** Reading $A\mathbf{x} = \mathbf{b}$ as "which combination of the columns makes $\mathbf{b}$?".
- **Column space:** All outputs $A\mathbf{x}$; the span of the columns.
- **Components (coordinates):** The numbers in a vector, relative to a basis.
- **Composition:** Doing one transformation after another; matrix multiplication.
- **Condition number ($\kappa$):** $\sigma_{\max}/\sigma_{\min}$; how much a problem amplifies errors in its data.
- **Conjugate gradient (CG):** An iterative solver for large sparse symmetric positive definite systems.
- **Cosine similarity:** The dot product of two vectors divided by their lengths; compares direction only.
- **Covariance matrix:** $\frac{1}{n-1}X_c^\mathsf{T}X_c$ for centered data; symmetric, positive semidefinite.
- **Cross product:** $\mathbf{a}\times\mathbf{b}$ in 3D: perpendicular to both, length equal to the parallelogram area.
- **Cross-axis coupling:** A sensor axis responding partly to motion along another axis.

### D
- **Damped least squares:** Least squares with a small $\lambda I$ added, used to keep robot controllers stable near singular poses.
- **Damping factor:** In PageRank, the probability $d$ (0.85 in the original paper) that the random surfer follows a link rather than jumping.
- **DCT (discrete cosine transform):** The fixed change of basis used by JPEG on 8×8 pixel blocks.
- **Defective matrix:** A square matrix without a full set of independent eigenvectors; not diagonalizable.
- **Denavit–Hartenberg (DH) parameters:** A standard four-number-per-joint convention for robot arm transforms.
- **Desmos:** Free browser graphing calculator, handy for dragging vectors.
- **Determinant:** The signed area (2D) or volume (3D) scaling factor of a square matrix.
- **Diagonal matrix:** Nonzero entries only on the main diagonal; scales each axis independently.
- **Diagonalization:** Writing $A = PDP^{-1}$ with eigenvectors in $P$ and eigenvalues in $D$.
- **Dimension:** The number of vectors in any basis of a space.
- **Direct3D:** Microsoft's graphics API; traditionally uses left-handed coordinates.
- **Dolly zoom:** A film effect that changes field of view while moving the camera to keep the subject the same size.
- **Dot product:** $\sum v_iw_i$; measures alignment, length and angle.

### E
- **Eckart–Young theorem:** The truncated SVD is the best low-rank approximation; the 2-norm error is the first dropped singular value.
- **Eigenvalue / eigenvector:** $A\mathbf{v} = \lambda\mathbf{v}$: a direction the matrix only stretches, and the stretch factor.
- **Elimination (Gaussian elimination):** Using row operations to reach a triangular system; the core of every direct solver.
- **Embedding:** A learned vector representing a word, token, item or user, where similar things get similar vectors.
- **Euclidean norm:** The ordinary length $\sqrt{\sum v_i^2}$; also called the 2-norm.
- **Euler angles:** Describing a 3D orientation as three successive rotations (such as yaw, pitch, roll); order-dependent and prone to gimbal lock.
- **Explained variance:** The fraction of total variance along a principal component, $\lambda_i/\sum\lambda$.

### F
- **FFT (fast Fourier transform):** A fast algorithm for multiplying by the Fourier basis; Fourier analysis is a change of basis to sines and cosines.
- **Floating point:** The computer's approximate number format; `float64` keeps about 16 significant digits.
- **Forward kinematics:** Computing a robot's end position from its joint angles.
- **Free variable:** A variable in a column without a pivot; it can take any value.
- **Frobenius norm:** $\sqrt{\sum a_{ij}^2}$, the matrix treated as one long vector.
- **Full rank:** Rank as large as possible for the shape; for a square matrix, the same as invertible.

### G
- **GeoGebra:** Free interactive geometry and graphing software.
- **Gimbal lock:** Loss of one rotational degree of freedom in Euler angles at certain orientations.
- **GMRES:** An iterative solver for large sparse general (nonsymmetric) systems.
- **GNU Octave:** Free, largely MATLAB-compatible numerical software.
- **Golden ratio ($\varphi$):** $(1 + \sqrt5)/2 \approx 1.618$, the dominant eigenvalue of the Fibonacci matrix.
- **Google matrix:** $G = dL + \frac{1-d}{n}\mathbf{1}\mathbf{1}^\mathsf{T}$, the PageRank Markov matrix.
- **GPU (graphics processing unit):** A processor built for massively parallel arithmetic; essentially a matrix-multiplication engine.
- **Gradient descent:** Minimizing a function by repeatedly stepping against its gradient.
- **Gram matrix:** The matrix of all pairwise dot products, such as $XX^\mathsf{T}$.
- **Gram–Schmidt:** Turning independent vectors into an orthonormal basis by subtracting projections and normalizing.
- **Graph Laplacian:** The $A^\mathsf{T}CA$ matrix of a network graph; used in circuits and machine learning on graphs.

### H
- **Hermitian:** The complex version of symmetric ($A$ equals its conjugate transpose); what `eigh` expects.
- **Hessian:** The symmetric matrix of second partial derivatives; positive definite at a strict minimum.
- **Hilbert matrix:** $H_{ij} = 1/(i + j - 1)$; a classic badly conditioned test matrix.
- **Hilbert space:** A (possibly infinite-dimensional) vector space with an inner product; the setting of quantum mechanics.
- **Homogeneous coordinates:** Adding a fourth coordinate $w$ so translation and perspective become matrix operations; points have $w = 1$, directions $w = 0$.
- **Householder reflection:** A reflection matrix used to compute QR stably.

### I
- **ICP (iterative closest point):** Aligning a point cloud to a model by alternately matching points and solving for the best rotation.
- **Identity matrix ($I$):** Ones on the diagonal; does nothing.
- **Ill-conditioned:** Having a large condition number; tiny data changes cause large answer changes.
- **Incidence matrix:** One row per edge of a network, $+1$ and $-1$ at its two nodes.
- **Inconsistent system:** A system with no solution; RREF shows a row $[0 \cdots 0 \mid c]$ with $c \neq 0$.
- **Inverse ($A^{-1}$):** The matrix that undoes $A$; exists only when $\det A \neq 0$.
- **Inverse kinematics:** Finding joint angles (or joint rates) that put a robot's tip where you want.
- **Invertible (nonsingular):** Having an inverse.

### J
- **Jacobian:** The matrix of partial derivatives; the best linear approximation of a nonlinear map near a point.
- **Jordan form:** The near-diagonal form every square matrix has; the theoretical fix for defective matrices.
- **JPEG:** The common photo compression format, based on the DCT rather than the SVD.
- **Julia:** A modern open-source language for numerical computing.
- **Jupyter:** Browser-based notebooks mixing code, output and text.

### K
- **Kabsch algorithm (orthogonal Procrustes):** The best rotation aligning matched point pairs, from one SVD.
- **Kirchhoff's current law (KCL):** Current into a node equals current out.

### L
- **LAPACK (Linear Algebra PACKage):** The standard library of dense solvers and decompositions used by NumPy, SciPy, MATLAB and R.
- **Least squares:** Choosing coefficients to minimize the sum of squared residuals; a projection onto the column space.
- **Left null space:** All $\mathbf{y}$ with $\mathbf{y}^\mathsf{T}A = \mathbf{0}$; gives the consistency conditions on $\mathbf{b}$.
- **LinAlgError:** NumPy's exception for linear algebra failures such as a singular matrix.
- **Linear:** Respecting addition and scaling: $T(\mathbf{u} + \mathbf{v}) = T\mathbf{u} + T\mathbf{v}$, $T(c\mathbf{u}) = cT\mathbf{u}$.
- **Linear combination:** A sum of scaled vectors, $a\mathbf{v} + b\mathbf{w} + \cdots$.
- **Linearly independent / dependent:** No vector in the set is a combination of the others / at least one is.
- **LLM (large language model):** A transformer neural network trained on text; built almost entirely from matrix multiplications.
- **LoRA (low-rank adaptation):** Fine-tuning a large model by learning low-rank updates to its weight matrices.
- **LU decomposition:** $PA = LU$, elimination recorded as lower and upper triangular factors.

### M
- **Machine epsilon:** The gap between 1 and the next float; about $2.2\times 10^{-16}$ for `float64`.
- **Markov chain:** A random process where the next state depends only on the current one; its probabilities evolve by a Markov matrix.
- **Markov matrix (stochastic matrix):** Nonnegative entries with columns summing to 1; moves probability vectors.
- **MATLAB:** Commercial numerical computing environment built around matrices.
- **matplotlib:** Python's standard plotting library.
- **Matrix:** A rectangular array of numbers; a linear transformation once you fix bases.
- **Matrix exponential ($e^{At}$):** The solution operator of $\mathbf{x}' = A\mathbf{x}$.
- **MEMS (micro-electro-mechanical systems):** Tiny machined sensors such as phone accelerometers and gyroscopes.
- **Model / view / projection matrices:** The graphics transforms from model space to world, world to camera, and camera to clip space.

### N
- **NDC (normalized device coordinates):** Coordinates after the perspective divide; the visible region is the cube $[-1, 1]^3$.
- **Netflix Prize:** A 2006 to 2009 competition to improve movie-rating predictions, won by a blend of models in which matrix factorization played a central role.
- **Nodal analysis:** Writing KCL at every circuit node to get $G\mathbf{v} = \mathbf{i}$.
- **Norm:** A measure of vector length; the 2-norm unless stated otherwise. The matrix 2-norm is $\sigma_1$.
- **Normal equations:** $X^\mathsf{T}X\mathbf{c} = X^\mathsf{T}\mathbf{y}$, the least-squares condition.
- **Normal (surface normal):** A vector perpendicular to a surface, often from a cross product.
- **Normalizing:** Dividing a vector by its length to make a unit vector.
- **Null space:** All $\mathbf{x}$ with $A\mathbf{x} = \mathbf{0}$.
- **Nullity:** The dimension of the null space.
- **NumPy:** Python's array library; `numpy.linalg` holds its linear algebra.

### O
- **Ohm's law:** Current equals voltage times conductance ($I = V/R$).
- **OpenGL:** A cross-platform graphics API whose math conventions (column vectors, right-handed, camera looking down $-z$) this guide follows.
- **Orthogonal matrix:** Square with orthonormal columns; $Q^{-1} = Q^\mathsf{T}$; rotations and reflections.
- **Orthogonal (vectors):** Perpendicular; dot product zero.
- **Orthographic projection:** Projection that drops depth without perspective.
- **Orthonormal:** Mutually perpendicular unit vectors.
- **Outer product:** $\mathbf{u}\mathbf{v}^\mathsf{T}$, a rank-1 matrix.

### P
- **PageRank:** Ranking pages by the steady state of a random-surfer Markov chain.
- **Partial pivoting:** Swapping the largest available entry into the pivot position during elimination for stability.
- **PCA (principal component analysis):** Finding the orthogonal directions of greatest variance in data.
- **Perspective divide:** Dividing $x, y, z$ by $w$ after the projection matrix; makes far things smaller.
- **Pivot:** The leading nonzero entry used to clear a column in elimination.
- **Pole placement:** Designing feedback so a closed-loop system's eigenvalues (poles) land where you want them.
- **Positive definite / semidefinite:** Symmetric with $\mathbf{x}^\mathsf{T}A\mathbf{x} > 0$ (or $\geq 0$) for all nonzero $\mathbf{x}$; all eigenvalues positive (or nonnegative).
- **Power method:** Repeatedly multiplying by $A$ to find the dominant eigenvector.
- **Principal component:** A direction found by PCA.
- **Projection:** The closest point on a line or subspace; a matrix with $P^2 = P$.
- **Pseudoinverse ($A^+$):** $V\Sigma^+U^\mathsf{T}$; gives least-squares solutions for any matrix.
- **Python:** The language used for all code in this guide.

### Q
- **QR algorithm:** The iterative method libraries use to compute eigenvalues.
- **QR decomposition:** $A = QR$ with orthonormal $Q$ and upper-triangular $R$.
- **Quadratic form:** $\mathbf{x}^\mathsf{T}S\mathbf{x}$ for symmetric $S$.
- **Quaternion:** A four-number representation of 3D rotation, invented by Hamilton (1843), free of gimbal lock.

### R
- **R:** A free language and environment for statistics, built on the same LAPACK linear algebra.
- **Rank:** The number of independent columns (equals independent rows); the dimension of the column space.
- **Rank–nullity theorem:** rank + nullity = number of columns.
- **Recurrence (linear):** A sequence where each term is a fixed linear combination of earlier ones, like Fibonacci.
- **Reflection:** A transformation that mirrors space; determinant $-1$.
- **Regularization:** Adding a penalty (such as $\lambda I$ in ridge regression) to stabilize an ill-conditioned fit.
- **Residual:** The difference between data and model, $\mathbf{y} - X\mathbf{c}$ (or $\mathbf{b} - A\hat{\mathbf{x}}$).
- **Ridge regression:** Least squares with a $\lambda I$ penalty added to $X^\mathsf{T}X$; a form of regularization.
- **Right-hand rule:** Fingers along $\mathbf{a}$, curl toward $\mathbf{b}$, thumb gives $\mathbf{a}\times\mathbf{b}$.
- **Rotation matrix:** An orthogonal matrix with determinant 1.
- **Row picture:** Reading each equation as a line, plane or hyperplane and finding their intersection.
- **Row space:** The span of the rows.
- **RREF (reduced row echelon form):** The unique fully reduced form of a matrix, with pivots of 1 alone in their columns.

### S
- **Scalar:** A plain number, as opposed to a vector.
- **Scale error:** A sensor axis whose sensitivity differs from nominal.
- **SCARA robot:** A common industrial arm design whose main joints move in a horizontal plane.
- **Schur decomposition:** $A = QTQ^\mathsf{T}$ with orthogonal $Q$ and triangular $T$; always exists and is numerically stable.
- **scikit-learn:** Python's main classical machine-learning library; its PCA uses the SVD.
- **SciPy:** Scientific computing library on top of NumPy; `scipy.linalg` and `scipy.sparse`.
- **Semi-implicit Euler:** A simple, more stable time-stepping method for physics simulations.
- **Shear:** A transformation that slides layers parallel to an axis; determinant 1.
- **Similar matrices:** $B = P^{-1}AP$; the same transformation in different coordinates.
- **Singular matrix:** Square with determinant zero; squashes space and has no inverse.
- **Singular values:** The stretch factors $\sigma_i$ in the SVD; square roots of the eigenvalues of $A^\mathsf{T}A$.
- **Slerp:** Spherical linear interpolation between quaternions, for smooth rotation animation.
- **Softmax:** Turns a list of scores into positive weights summing to 1 ($e^{s_i}/\sum e^{s_j}$).
- **Span:** All linear combinations of a set of vectors.
- **Sparse matrix:** A matrix that is mostly zeros, stored and solved specially.
- **Spectral theorem:** Every real symmetric matrix is $Q\Lambda Q^\mathsf{T}$ with real eigenvalues and orthonormal eigenvectors.
- **SPICE:** The family of circuit simulators that solve nodal equations at each step.
- **Standard basis:** $\mathbf{e}_1, \ldots, \mathbf{e}_n$, with a single 1 each.
- **Subspace:** A flat set through the origin closed under addition and scaling (line, plane, ...).
- **SVD (singular value decomposition):** $A = U\Sigma V^\mathsf{T}$: rotate, stretch, rotate; exists for every matrix.
- **SVG (Scalable Vector Graphics):** A text-based vector image format; our renderer's output.
- **Symmetric matrix:** $A = A^\mathsf{T}$.
- **SymPy:** Python library for exact symbolic math.

### T
- **Tensor:** In computing, an array with any number of indices; in mathematics, a multilinear object.
- **Trace:** The sum of the diagonal entries; equals the sum of the eigenvalues.
- **Transformer:** The neural-network architecture behind modern LLMs, built on attention.
- **Translation:** Shifting every point by the same vector; not linear in 3D, linear in homogeneous coordinates.
- **Transpose ($A^\mathsf{T}$):** Rows become columns.
- **TRS:** Translate × Rotate × Scale, the standard model-matrix order (scale applied first).
- **t-SNE and UMAP:** Nonlinear methods for drawing high-dimensional data in 2D, often compared with PCA.

### U
- **Unit vector:** A vector of length 1.
- **Unitary matrix:** The complex version of an orthogonal matrix; describes time evolution in quantum mechanics.
- **Unity and Unreal Engine:** Popular game engines; both use left-handed coordinate systems by default.
- **Upper triangular:** All entries below the diagonal are zero.
- **uv:** A fast Python package and project manager; used here to run scripts with their libraries.

### V
- **Vector:** An element of a vector space; an arrow or an ordered list of numbers.
- **Vector space:** A set with addition and scaling obeying the usual rules; the setting for everything in this guide.
- **View matrix:** The world-to-camera transform.
- **Viewport transform:** The final map from NDC to pixel coordinates.

### W
- **$w$ coordinate:** The fourth homogeneous coordinate; 1 for points, 0 for directions, distance-like after projection.
- **Wolfram Alpha:** Free web answer engine, handy for checking a determinant or inverse.

---

## Appendix C: Where to Learn More

### Books

- **Gilbert Strang, *Introduction to Linear Algebra*, 6th ed. (Wellesley-Cambridge Press, 2023).** The applied classic, organized around the four subspaces and pairs perfectly with his MIT lectures.
- **Sheldon Axler, *Linear Algebra Done Right*, 4th ed. (Springer, 2024).** The proof-based, determinant-light approach; the fourth edition is open access, free online at `linear.axler.net`.
- **Stephen Boyd and Lieven Vandenberghe, *Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares* (Cambridge, 2018).** Engineering applications first, with least squares at the center; the authors keep a free PDF on Stanford's site.
- **Lloyd N. Trefethen and David Bau, *Numerical Linear Algebra* (SIAM).** The readable classic on how computers really do it: QR, SVD, conditioning, stability.
- **Jim Hefferon, *Linear Algebra* (free, CC BY-SA).** A complete free textbook with lots of exercises and worked answers at `hefferon.net/linearalgebra`.
- **Dan Margalit and Joseph Rabinoff, *Interactive Linear Algebra* (free online).** Written for Georgia Tech's first-year course, with interactive figures you can drag; `textbooks.math.gatech.edu/ila`.

### Video and Courses

- **3Blue1Brown, "Essence of Linear Algebra" (YouTube, free).** Grant Sanderson's animated series; the best source of geometric intuition, and this guide's "matrix as motion of space" view owes it a lot.
- **MIT OpenCourseWare 18.06 Linear Algebra (Gilbert Strang, free).** Full lecture videos, problem sets and exams; 18.06SC adds recitations.
- **Khan Academy, Linear Algebra (free).** Short, patient videos on the basics, good for filling gaps.

### Official Docs

- **NumPy linear algebra reference (`numpy.org/doc`, `numpy.linalg`).** Exact behavior of `solve`, `lstsq`, `eig`, `svd`; read the release notes when upgrading (Section 19's `eig` change is an example).
- **SciPy `scipy.linalg` and `scipy.sparse.linalg`.** Factorizations, sparse solvers and special matrices.
- **SymPy matrices documentation.** Exact `rref`, `nullspace`, `eigenvects`.

### Tools and Practice

- **Desmos and GeoGebra.** Free browser graphing with matrix support; drag vectors and watch transformations.
- **Wolfram Alpha.** Type "determinant of {{1,2},{3,4}}" to check hand work.
- **Jupyter notebooks** with this guide's `code/` scripts. Change the numbers and predict before you run.
- **Project Euler** and **Kaggle**. Problem sets and datasets where least squares, PCA and the SVD come up naturally.

### Communities

- **Mathematics Stack Exchange** for "why is this true?" questions, and **Stack Overflow** (tags `numpy`, `linear-algebra`) for code.
- **r/learnmath** and **r/LinearAlgebra** on Reddit for friendly help with exercises.

### Within the Series

*The "Pro Enough" Guide to Trigonometry*, *Calculus*, *Differential Equations*, *Discrete Math*, *Mathematical Proofs*, *Physics*, *Quantum Mechanics*, *Statistics & Probability*, *Python*, *Electronics Fundamentals*, *Embedded Electronics* and *Building LLMs*, all at `proenough.com`.

---

## Appendix D: Answers to the Try It Yourself Problems

All numeric answers are checked by `code/answers.py`.

**§1.** $(2, 5) + 4(3, -1) = (14, 1)$.

**§2.** $x = 0.2$, $y = 0.6$ (SymPy: $1/5$, $3/5$). Check: $0.4 + 0.6 = 1$, $0.2 + 1.8 = 2$.

**§3.** `(3,)` is neither (1D); `(1, 3)` is a row; `(3, 1)` is a column.

**§4.** (a) 3. (b) $(2/3, -1/3, 2/3)$. (c) $(5, -4, 5)$.

**§5.** (a) $\cos\theta = 1/2$, $\theta = 60°$. (b) $(2, 0)$ and $(2.5, 2.5)$. (c) Residuals $(0, 3)$ and $(-0.5, 0.5)$; both dot products are 0.

**§6.** $(1, -1, 1)$; dot products with the inputs are $0$ and $0$; area $\sqrt3 \approx 1.732$.

**§7.** (a) $(1, 5) = 3(1, 1) - 2(1, -1)$. (b) No: $a = 2$, $b = 4$ forces the third component to be 6, not 7. The two vectors span a plane through the origin, and the point is off it.

**§8.** Dependent; rank 2. $(7, 8, 9) = 2(4, 5, 6) - (1, 2, 3)$.

**§9.** (a) $(-1, -1)$ both ways: rows give $1 - 2$, $3 - 4$; columns give $(1, 3) - (2, 4)$. (b) $\begin{pmatrix}2&1\\0&1\end{pmatrix}$ (the images are the columns).

**§10.** (a) $\begin{pmatrix}0&-1\\1&0\end{pmatrix}$, giving $(-1, 2)$. (b) $\begin{pmatrix}1&0\\0&-1\end{pmatrix}$. (c) $P^2 = P$.

**§11.** $AB = \begin{pmatrix}2&1\\1&0\end{pmatrix}$, $BA = \begin{pmatrix}0&1\\1&2\end{pmatrix}$. $B$ swaps the two coordinates (reflection across $y = x$); in $AB$ it swaps $A$'s columns, in $BA$ its rows.

**§12.** (a) 10. (b) $1(50 - 48) - 2(40 - 42) + 3(32 - 35) = -3$. (c) $\tfrac12\lvert\det\begin{pmatrix}4&1\\1&3\end{pmatrix}\rvert = 5.5$.

**§13.** (a) $\frac{1}{10}\begin{pmatrix}6&-7\\-2&4\end{pmatrix} = \begin{pmatrix}0.6&-0.7\\-0.2&0.4\end{pmatrix}$. (b) The second (determinant 1); the first has determinant 0 (its columns are parallel).

**§14.** (a) $(3, 2)$. (b) $B = \begin{pmatrix}1&0\\0&0\end{pmatrix}$; $PBP^{-1} = \begin{pmatrix}0.5&0.5\\0.5&0.5\end{pmatrix}$, the same matrix as Section 10.

**§15.** (a) $(2, 1)$. (b) Infinitely many (the same line); none (parallel lines).

**§16.** $(5, 3, -2)$.

**§17.** $\mathbf{x} = (1, 0, 1) + t(-2, 1, 0)$; SymPy: $\{(1 - 2y, y, 1)\}$.

**§18.** Rank 1. Column space: span of $(1, 2, 3)$ (dim 1). Row space: span of $(1, 2)$ (dim 1). Null space: span of $(-2, 1)$ (dim $2 - 1 = 1$). Left null space: span of $(-2, 1, 0)$ and $(-3, 0, 1)$ (dim $3 - 1 = 2$).

**§19.** Diagonal: eigenvalues 2 and 3 with eigenvectors $\mathbf{e}_1$ and $\mathbf{e}_2$ (a diagonal matrix just scales the axes). $\begin{pmatrix}1&2\\2&1\end{pmatrix}$: $\lambda^2 - 2\lambda - 3 = 0$, so $\lambda = 3$ with $(1, 1)$ and $\lambda = -1$ with $(1, -1)$. NumPy returns unit-length versions, possibly with flipped signs.

**§20.** For a triangular matrix, $A - \lambda I$ is triangular, so its determinant is the product of the diagonal. $\lambda = 2$: $(1, 0)$; $\lambda = 3$: $(1, 1)$. $A^5 = \begin{pmatrix}32&211\\0&243\end{pmatrix}$.

**§21.** $W = \begin{pmatrix}0.9&0.2\\0.1&0.8\end{pmatrix}$: $0.1s_1 = 0.2s_2$, so $\mathbf{s} = (2/3, 1/3)$: two sunny days in three. Second eigenvalue 0.7: the memory of today fades by a factor of 0.7 per day (slower than before, when it was 0.4).

**§22.** $\begin{pmatrix}0&1\\-2&-3\end{pmatrix}$, eigenvalues $-1$ and $-2$: real and negative, so it decays without oscillating. The discrete system has an eigenvalue 1.1, bigger than 1: unstable.

**§23.** $\mathbf{q}_1 = (0.6, 0.8)$; $\mathbf{u}_2 = (1, 0) - 0.6(0.6, 0.8) = (0.64, -0.48)$, length 0.8, so $\mathbf{q}_2 = (0.8, -0.6)$. NumPy returns $\mathbf{q}_1$ and $\mathbf{q}_2$ with both signs flipped and $R = \begin{pmatrix}-5&-0.6\\0&-0.8\end{pmatrix}$.

**§24.** $X^\mathsf{T}X = \begin{pmatrix}4&6\\6&14\end{pmatrix}$, $X^\mathsf{T}\mathbf{y} = (9, 18)$; $y = 0.9 + 0.9x$. Residuals $(0.1, 0.2, -0.7, 0.4)$, sum 0.

**§25.** $\lambda^2 - 7\lambda + 6 = 0$: eigenvalues 6 and 1, both positive, so positive definite. Eigenvectors $(2, 1)$ and $(1, -2)$: dot product 0. Cholesky succeeds: $L = \begin{pmatrix}2.2361&0\\0.8944&1.0954\end{pmatrix}$.

**§26.** Singular values 3 and 2 (sizes of the diagonal entries; the sign goes into $U$ or $V$). $\begin{pmatrix}1&1\\1&1\end{pmatrix}$: singular values 2 and 0, rank 1, because the columns are equal. Floating point may report the zero as something like $10^{-16}$.

**§27.** PC1 points along $\pm(1, 2)/\sqrt5 \approx \pm(0.447, 0.894)$; the run gives $(-0.4465, -0.8948)$ and explains 99.97% of the variance (the noise is tiny compared with the spread along the line).

**§28.** $\kappa \approx 1.5\times 10^{10}$, so expect to lose about 10 digits and keep about 6. The run's error is about $1.7\times 10^{-7}$, consistent with that.

**§29.** One possible chimney: vertices $(0.8, 1.9, -0.4)$, $(1.1, 1.9, -0.4)$, $(1.1, 2.5, -0.4)$, $(0.8, 2.5, -0.4)$ (indices 14 to 17), edges $[14, 15]$, $[15, 16]$, $[16, 17]$, $[17, 14]$. New shapes `(18, 3)` and `(24, 2)`. (Any rectangle standing on a roof slope is fine; this one sits on the back slope, where the roof height at $z = -0.4$ is 1.9.)

**§30.** (a) $\begin{pmatrix}2&0&0&1\\0&2&0&0\\0&0&2&0\\0&0&0&1\end{pmatrix}$; point $\to (3, 2, 2)$, direction $\to (2, 2, 2)$ (not translated). (b) Translating first gives last column $(2, 0, 0)$: the translation got scaled too, and the point lands at $(4, 2, 2)$.

**§31.** A wider field of view needs the eye closer to keep the size, and edges converge more strongly (more dramatic perspective); a narrow field of view from farther away flattens the perspective toward orthographic.

**§32.** `rot_x(90) @ rot_y(90)` sends $(0, 0, 1)$ to $(1, 0, 0)$: the $y$-turn swings it onto the $x$-axis and the $x$-turn leaves it there. `rot_y(90) @ rot_x(90)` sends it to $(0, -1, 0)$: the $x$-turn tips it down onto $-y$ and the $y$-turn leaves it there.

**§33.** Six faces still give rank 4 (18 equations, 12 unknowns). Mean error over all 24 readings rises slightly, from 3.7 to about 4.4 mg (max about 9 mg). With 15 counts of noise and all 24 orientations, mean error is about 18 mg and the recovered biases drift by 1 to 2 counts (for example $(36.2, -23.6, 49.6)$).

**§34.** $k = 8$ gives 4.8% error at 5.8% storage. Without noise the singular values fall to essentially zero after the 80th: the clean image has rank 80, and the long noise tail disappears.

**§35.** Without the door, height and depth errors drop to about 0.25°. With depth equal to height, the variances along those two axes nearly match, so any rotation mixing them explains almost the same variance and PCA can't single out the axes (equal eigenvalues mean the eigenvectors aren't unique).

**§36.** $(0.8, 1.0)$: the upper arm points straight up, the forearm horizontal. $\det J = L_1L_2\sin(-90°) = -0.8 \neq 0$, so the tip can move in every direction.

**§37.** $G = \begin{pmatrix}1.5&-0.5&0\\-0.5&1.75&-1\\0&-1&1\end{pmatrix}$, $\mathbf{v} = (8.571, 5.714, 5.714)$ V. With no path to ground, no current flows through the 1 kΩ resistor to node 3, so there's no voltage drop across it.

**§38.** The new user loves movie 1 (action) and dislikes movie 3 (romance), so they sit at the action end of the second taste axis. Movie 2 is the other action film: recommend it, not movie 4.

**§39.** (a) `np.cos(90)` is cosine of 90 *radians*; it prints about `[-0.448, 0.894]`. Use `np.radians(90)`. (b) `*` is elementwise: prints `[[1, 0], [0, 4]]`; use `@`. (c) The integer array truncates 0.5 to 0: `[[0, 2], [3, 4]]`; create it with `dtype=float`.

**§40.** Open-ended. For example, a spreadsheet trend line treats your measurements as vectors $\mathbf{x}$ and $\mathbf{y}$, builds the two-column design matrix $X = [\mathbf{1},\, \mathbf{x}]$, and solves the least-squares problem in Section 24; a photo color filter multiplies each pixel's RGB vector by a $3\times 3$ matrix (Section 9).
