# Singularly Perturbed BVP Solver

A Python finite-difference toolkit for studying linear singularly perturbed two-point boundary value problems on **uniform**, **Shishkin** and **adaptive** meshes. It offers a desktop GUI, a Streamlit web app and a small Python API.

## Screenshots

### Desktop GUI
![Desktop GUI showing a Shishkin mesh solution](spbvp-solver/SPBVP_solver_app.png)

*Right boundary layer, eps = 0.01, N = 64, Shishkin mesh, upwind scheme.*

### Web app
![Streamlit web app showing a Shishkin mesh solution](spbvp-solver/GUI_Singularly_perturbed_BVP_problems.jpg)

*Right boundary layer, eps = 0.03, N = 256, Shishkin mesh, upwind scheme.*

## Contents
- [Screenshots](#screenshots)
- [Mathematical problem](#mathematical-problem)
- [Installation](#installation)
- [Desktop GUI](#desktop-gui)
- [Web app](#web-app)
- [Python API](#python-api)
- [Numerical methods](#numerical-methods)
- [Benchmarks](#benchmarks)
- [Practical guidance](#practical-guidance)
- [Limitations](#limitations)
- [References](#references)

## Mathematical problem

```math
-\varepsilon u''(x) + a(x)\,u'(x) + b(x)\,u(x) = f(x), \qquad x \in (x_0, x_1), \quad 0 < \varepsilon \le 1
```

```math
p_0 u(x_0) - q_0 u'(x_0) = g_0, \qquad p_1 u(x_1) + q_1 u'(x_1) = g_1
```

Take `b(x) >= 0` and nonnegative `p`, `q` for the usual maximum-principle setting. The code does not check this.

| Condition type | Setting |
|---|---|
| Dirichlet | `p = 1`, `q = 0` |
| Neumann | `p = 0`, `q = 1` |
| Robin | `p` and `q` both nonzero |

Where layers appear:

| Coefficients | Problem type | Layer |
|---|---|---|
| `a > 0` | convection-diffusion | right end, width O(eps) |
| `a < 0` | convection-diffusion | left end, width O(eps) |
| `a = 0`, `b > 0` | reaction-diffusion | both ends, width O(sqrt(eps)) |

## Installation

Requires Python 3.9 or newer.

```bash
git clone https://github.com/arjunyadaw/BVProblem_solver.git
cd BVProblem_solver/spbvp-solver
python -m venv .venv
```
Activate with `.venv\Scripts\Activate.ps1` (Windows PowerShell) or `source .venv/bin/activate` (macOS, Linux), then:
```bash
python -m pip install -r requirements.txt
python -m pytest
```
The expected result is `4 passed`. On Linux the GUI may also need `python3-tk`.

```
spbvp-solver/
├── spbvp_core.py        solver, meshes, examples, plotting
├── gui.py               Tkinter desktop GUI
├── app.py               Streamlit web app
├── requirements.txt
└── tests/test_solver.py
```

## Desktop GUI

```bash
python gui.py
```

1. Choose an **Example**. This fills `a`, `b`, `f`, the exact solution, `g0` and `g1`. Other fields keep their values.
2. Edit the problem and set `epsilon`.
3. Choose **Mesh**, **Solver scheme** and **N** (8 to 20000).
4. Click **Solve** to plot the solution and local mesh width and to report the maximum error.
5. Click **Convergence table** for N = 32, 64, ..., 1024. This ignores the N field.

The plot toolbar zooms into layers and saves figures.

| Field | Meaning |
|---|---|
| `a(x)`, `b(x)`, `f(x)` | Coefficients and source |
| Exact u | Optional. Leave empty for a double-mesh estimate |
| Shishkin layer | `auto`, `left`, `right`, `both` |
| Shishkin constant C | Scales the transition width (default 2) |
| Adaptive monitor | `arc-length` or `curvature` |

### Writing formulas
Use `x` and `eps`, the operators `+ - * / ^ **`, the constants `pi` and `e`, and `sin cos tan exp log sqrt sinh cosh tanh arctan abs`. Example: `1 + x^2`, `exp(-x)*sin(pi*x)`.

Clear or update **Exact u** when you change the problem or boundary conditions. Otherwise the error is measured against the wrong function.

## Web app

```bash
streamlit run app.py
```

Open `http://localhost:8501`. Set the problem in the sidebar; results update automatically. Domain and boundary conditions are in the expander.

- `epsilon` ranges from 1e-10 to 1, and `N` from 16 to 2048.
- **Download solution (CSV)** exports `x`, `u` and, if available, the exact solution.
- **Build convergence table** runs N = 32 to 1024.

To deploy on [Streamlit Community Cloud](https://share.streamlit.io), select this repository and set the main file to `spbvp-solver/app.py`.

## Python API

Use it from scripts or Jupyter, run from the `spbvp-solver` folder.

```python
import numpy as np
import spbvp_core as core

P = core.make_problem(a="1 + x", b="1", f="exp(x)", eps=1e-4, g0=1, g1=0)
r = core.solve(P, N=128, mesh="shishkin", scheme="central")
print(r["note"])
np.savetxt("solution.csv", np.c_[r["x"], r["u"]], delimiter=",")

for row in core.convergence(P, mesh="shishkin", scheme="upwind"):
    print(row)
```

| Function | Returns |
|---|---|
| `make_problem(a, b, f, eps, ...)` | Problem dictionary |
| `solve(P, N, mesh, scheme, layer, C, monitor)` | `x`, `u`, `exact`, `error`, `note` |
| `solve_on(P, x, scheme)` | Solution on your own mesh `x` |
| `shishkin_mesh(P, N, layer, C)` | Mesh points |
| `adaptive_mesh(P, N, scheme, monitor, max_iter, tol)` | Mesh, iterations, converged flag |
| `convergence(P, Ns, ...)` | Errors and observed orders |

## Numerical methods

### Discretisation
With `h_i = x_i - x_{i-1}` and `hbar_i = (h_i + h_{i+1})/2`, diffusion uses

```math
-\varepsilon u''(x_i) \approx -\frac{\varepsilon}{\bar h_i}\left(\frac{U_{i+1}-U_i}{h_{i+1}} - \frac{U_i-U_{i-1}}{h_i}\right)
```

| Scheme | Convection term | Behaviour |
|---|---|---|
| upwind | one-sided, against the flow | Stable, about first order |
| central | `(U[i+1] - U[i-1]) / (h[i] + h[i+1])` | More accurate when layers are resolved; can oscillate |
| hybrid | central where `abs(a)*h <= 2*eps` (h on the upwind side), else upwind | Keeps off-diagonal signs monotone |

Boundary derivatives use first-order one-sided differences. The sparse system is solved directly.

### Shishkin mesh
Transition widths, with `L = x1 - x0`:

```math
\sigma_{cd} = \min\left(\tfrac{L}{2}, \tfrac{C\varepsilon}{\alpha}\ln N\right), \quad \alpha = \min|a|
```

```math
\sigma_{rd} = \min\left(\tfrac{L}{4}, C\sqrt{\tfrac{\varepsilon}{\beta}}\ln N\right), \quad \beta = \min b
```

- One layer: N/2 intervals in the layer and N/2 outside.
- Two layers: N/4, N/2, N/4.
- N must be divisible by 4. Minima are sampled at 1001 points.

### Adaptive mesh
A de Boor iteration equidistributes a monitor function `M`, starting from a uniform mesh:

- **arc-length:** `M = sqrt(1 + (U')^2)`
- **curvature:** `M = sqrt(|U''|)` averaged per interval, plus a floor

It stops when `max(M_i h_i) <= 1.2 * mean(M_i h_i)`, or after 60 iterations. **"Converged" refers to the mesh iteration only, not to solution accuracy.** The convergence table does not show this flag.

### Error estimation
With an exact solution, `E_N = max |U_i - u(x_i)|`. Without one, every interval is bisected and `E_N = max |U^N_i - U^2N_{2i}|`. The observed order is `log2(E_N / E_2N)`.

Both measure errors at mesh points only.

## Benchmarks

Maximum nodal errors, convection-diffusion right-layer example, `eps = 1e-4`:

| Mesh, scheme | N=64 | N=256 | N=1024 | Order at 1024 |
|---|---|---|---|---|
| uniform, upwind | 6.36e-03 | 2.50e-02 | 9.28e-02 | -0.93 |
| uniform, central | 1.45e+00 | 9.03e-01 | 6.60e-01 | 0.30 |
| Shishkin, upwind | 4.37e-02 | 1.54e-02 | 4.93e-03 | 0.84 |
| Shishkin, central | 2.19e-03 | 2.30e-04 | 2.25e-05 | 1.70 |
| Shishkin, hybrid | 1.89e-03 | 2.20e-04 | 2.19e-05 | 1.68 |
| adaptive (arc-length), upwind | 6.22e-02 | 2.20e-02 | 6.82e-03 | 0.90 |

On the Shishkin mesh the upwind orders match the expected `N^-1 ln N` behaviour, and central is close to `(N^-1 ln N)^2`. The uniform upwind error grows as the mesh begins to reach the layer.

## Practical guidance

- Start with **Shishkin + upwind** as a robust reference, then compare central or hybrid.
- Test several values of `eps` and `N`. One run does not show parameter-uniform convergence.
- A small nodal error on a uniform mesh can be misleading if no point lies in the layer.
- Avoid central differences on uniform meshes when `eps << h`.
- Check adaptive results with central or hybrid schemes carefully; some runs at small `eps` give erratic or large errors.
- For turning points (`a` changes sign), choose the layer side by hand or use an adaptive mesh, and verify the result.

## Limitations

- Linear, scalar, steady, second-order problems only.
- No systems, delay, nonlinear, time-dependent or PDE problems.
- The Shishkin mesh resolves boundary layers only, not interior layers.
- No fitted-operator or higher-order compact schemes.

## Troubleshooting

| Problem | Fix |
|---|---|
| "N divisible by 4" | Use 32, 64, 128, ... |
| "a(x) changes sign or vanishes" | Select the layer side |
| "Singular system" | Check boundary conditions; for example, Neumann at both ends with `b = 0` has no unique solution |
| "NOT converged" | Try the upwind scheme, another monitor or a different N |

## References

1. J.J.H. Miller, E. O'Riordan, G.I. Shishkin, *Fitted Numerical Methods for Singular Perturbation Problems*, World Scientific.
2. P.A. Farrell, A.F. Hegarty, J.J.H. Miller, E. O'Riordan, G.I. Shishkin, *Robust Computational Techniques for Boundary Layers*, Chapman & Hall/CRC, 2000.
3. H.-G. Roos, M. Stynes, L. Tobiska, *Robust Numerical Methods for Singularly Perturbed Differential Equations*, 2nd ed., Springer, 2008.
4. T. Linß, *Layer-Adapted Meshes for Reaction-Convection-Diffusion Problems*, Springer, 2010.
5. N. Kopteva, M. Stynes, A robust adaptive method for a quasi-linear one-dimensional convection-diffusion problem, *SIAM J. Numer. Anal.* 39 (2001), 1446-1467.

## Citation

```bibtex
@software{yadaw_spbvp_solver,
  author = {Yadaw, Arjun S.},
  title  = {Singularly Perturbed BVP Solver},
  year   = {2026},
  url    = {https://github.com/arjunyadaw/BVProblem_solver}
}
```

Contributions and issue reports are welcome through GitHub.
