# Singularly perturbed BVP solver

Finite-difference solver, desktop GUI and web app for

    -eps*u'' + a(x)u' + b(x)u = f(x),   x in [x0, x1]
    p0*u - q0*u' = g0 at x0,   p1*u + q1*u' = g1 at x1

`q = 0` gives Dirichlet conditions; nonzero `q` gives Robin (`p = 0`: Neumann).

## Install and run
Requires Python 3.9+.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python gui.py                    # desktop GUI
    streamlit run app.py             # web app
    python -m pytest                 # tests

On Linux, the desktop GUI may need `sudo apt install python3-tk`.

## Using it
Pick an example or type your own `a`, `b`, `f` (in `x` and `eps`, e.g. `1 + x^2`,
`exp(-x)*sin(pi*x)`). Choose epsilon, N, mesh and scheme, then solve.

| Mesh | Description |
|---|---|
| uniform | Equal spacing. Poor in layers when eps is much smaller than 1/N. |
| shishkin | Piecewise uniform, fine in layers. N must be divisible by 4. |
| adaptive | Equidistributes an arc-length or curvature monitor. |

| Scheme | Description |
|---|---|
| upwind | Monotone, about first order. |
| central | Second order, can oscillate on coarse cells. |
| hybrid | Central where monotone, upwind elsewhere. |

Error is measured against the exact solution if given. Otherwise it is estimated
by halving every mesh interval (double-mesh principle). The convergence table
shows errors for N = 32 to 1024 and the observed order.

## Limits
- Linear, scalar, steady, second-order problems only.
- Robin conditions use first-order one-sided differences.
- Turning-point problems need the Shishkin layer side set by hand, and only
  boundary layers are resolved by the Shishkin mesh, not interior layers.

## Deploy the web app
Push this folder to GitHub, then create an app on Streamlit Community Cloud
pointing at `app.py`.

## Publish to GitHub
Create an empty repository on GitHub, then:

    git init && git add . && git commit -m "Initial version"
    git branch -M main
    git remote add origin https://github.com/<your-user>/<repo>.git
    git push -u origin main
