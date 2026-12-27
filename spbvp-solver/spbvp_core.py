"""Solve  -eps*u'' + a(x)u' + b(x)u = f(x)  on [x0, x1]
with   p0*u - q0*u' = g0 at x0,   p1*u + q1*u' = g1 at x1."""
import ast
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

FUNCS = {n: getattr(np, n) for n in
         "sin cos tan exp log sqrt sinh cosh tanh arctan abs".split()}
CONSTS = {"pi": np.pi, "e": np.e}
MESHES = ["uniform", "shishkin", "adaptive"]
SCHEMES = ["upwind", "central", "hybrid"]
LAYERS = ["auto", "left", "right", "both"]
MONITORS = ["arc-length", "curvature"]

EXAMPLES = {
    "Convection-diffusion, right layer": dict(
        a="1", b="0", f="1", g0=0.0, g1=0.0,
        exact="x - (exp(-(1-x)/eps) - exp(-1/eps))/(1 - exp(-1/eps))"),
    "Convection-diffusion, left layer": dict(
        a="-1", b="0", f="1", g0=0.0, g1=0.0,
        exact="1 - x - (exp(-x/eps) - exp(-1/eps))/(1 - exp(-1/eps))"),
    "Reaction-diffusion, two layers": dict(
        a="0", b="1", f="1", g0=0.0, g1=0.0,
        exact="1 - (exp(-x/sqrt(eps)) + exp(-(1-x)/sqrt(eps)))/(1 + exp(-1/sqrt(eps)))"),
    "Variable coefficients (no exact solution)": dict(
        a="1 + x", b="1", f="exp(x)", g0=1.0, g1=0.0, exact=""),
}

_OK = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name, ast.Load,
       ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow,
       ast.USub, ast.UAdd)


def expression(text):
    """Turn a formula in x and eps into a function, allowing only arithmetic."""
    tree = ast.parse(text.strip().replace("^", "**"), mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _OK):
            raise ValueError(f"Not allowed in formula: {text}")
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError(f"Only numbers are allowed: {text}")
            node.value = float(node.value)
        if isinstance(node, ast.Name) and node.id not in {*FUNCS, *CONSTS, "x", "eps"}:
            raise ValueError(f"Unknown name '{node.id}' in: {text}")
    code = compile(tree, "<formula>", "eval")

    def fn(x, eps):
        val = eval(code, {"__builtins__": {}}, {**FUNCS, **CONSTS, "x": x, "eps": eps})
        return np.broadcast_to(np.asarray(val, float), x.shape)
    return fn


def make_problem(a, b, f, eps, g0=0.0, g1=0.0, exact="", x0=0.0, x1=1.0,
                 p0=1.0, q0=0.0, p1=1.0, q1=0.0):
    if eps <= 0 or x1 <= x0:
        raise ValueError("Need eps > 0 and x1 > x0.")
    return dict(a=expression(a), b=expression(b), f=expression(f),
                exact=expression(exact) if exact.strip() else None,
                eps=eps, x0=x0, x1=x1, g0=g0, g1=g1, p0=p0, q0=q0, p1=p1, q1=q1)


def solve_on(P, x, scheme="upwind"):
    eps, n = P["eps"], len(x) - 1
    a, b, f = (P[k](x, eps) for k in "abf")
    h = np.diff(x)
    h1, h2, ai = h[:-1], h[1:], a[1:-1]
    hb = (h1 + h2) / 2
    lo, up = -eps / (h1 * hb), -eps / (h2 * hb)
    di = -(lo + up) + b[1:-1]
    # upwind convection
    ap, am = np.maximum(ai, 0), np.minimum(ai, 0)
    U = (lo - ap / h1, di + ap / h1 - am / h2, up + am / h2)
    C = (lo - ai / (h1 + h2), di, up + ai / (h1 + h2))
    if scheme == "upwind":
        L, D, R = U
    elif scheme == "central":
        L, D, R = C
    else:  # hybrid: central only where it stays monotone
        fine = np.where(ai > 0, ai * h1, -ai * h2) <= 2 * eps
        L, D, R = (np.where(fine, c, u) for c, u in zip(C, U))
    main = np.r_[P["p0"] + P["q0"] / h[0], D, P["p1"] + P["q1"] / h[-1]]
    lower = np.r_[L, -P["q1"] / h[-1]]
    upper = np.r_[-P["q0"] / h[0], R]
    rhs = np.r_[P["g0"], f[1:-1], P["g1"]]
    A = diags([lower, main, upper], [-1, 0, 1], shape=(n + 1, n + 1), format="csc")
    u = spsolve(A, rhs)
    if not np.all(np.isfinite(u)):
        raise ValueError("Singular system: check coefficients and boundary conditions.")
    return u


def shishkin_mesh(P, N, layer="auto", C=2.0):
    if N % 4:
        raise ValueError("Shishkin mesh needs N divisible by 4.")
    eps, x0, x1 = P["eps"], P["x0"], P["x1"]
    s = np.linspace(x0, x1, 1001)
    a, b = P["a"](s, eps), P["b"](s, eps)
    reaction = np.all(a == 0)
    if layer == "auto":
        if reaction:
            layer = "both"
        elif np.all(a > 0):
            layer = "right"
        elif np.all(a < 0):
            layer = "left"
        else:
            raise ValueError("a(x) changes sign or vanishes: choose the layer side.")
    if reaction:
        if b.min() <= 0:
            raise ValueError("Reaction-diffusion Shishkin mesh needs b(x) > 0.")
        width = C * np.sqrt(eps / b.min()) * np.log(N)
    else:
        alpha = np.abs(a).min()
        if alpha == 0:
            raise ValueError("Shishkin width needs a(x) away from zero.")
        width = C * eps / alpha * np.log(N)
    L = x1 - x0
    if layer == "both":
        t = min(L / 4, width)
        parts = [(x0, x0 + t, N // 4), (x0 + t, x1 - t, N // 2), (x1 - t, x1, N // 4)]
    else:
        t = min(L / 2, width)
        cut = x0 + t if layer == "left" else x1 - t
        parts = [(x0, cut, N // 2), (cut, x1, N // 2)]
    return np.r_[x0, np.concatenate([np.linspace(l, r, m + 1)[1:] for l, r, m in parts])]


def adaptive_mesh(P, N, scheme="upwind", monitor="arc-length", max_iter=60, tol=1.2):
    """Equidistribute a monitor function (de Boor iteration)."""
    x = np.linspace(P["x0"], P["x1"], N + 1)
    for it in range(1, max_iter + 1):
        u = solve_on(P, x, scheme)
        h = np.diff(x)
        slope = np.diff(u) / h
        if monitor == "arc-length":
            M = np.sqrt(1 + slope**2)
        else:
            d2 = np.diff(slope) / ((h[:-1] + h[1:]) / 2)
            d2 = np.abs(np.r_[d2[0], d2, d2[-1]])
            M = np.sqrt((d2[:-1] + d2[1:]) / 2)
            M += max(np.sum(M * h) / (x[-1] - x[0]), 1e-12)  # floor
        w = M * h
        if w.max() <= tol * w.mean():
            return x, it, True
        W = np.r_[0, np.cumsum(w)]
        x = np.interp(np.linspace(0, W[-1], N + 1), W, x)
    return x, max_iter, False


def solve(P, N=64, mesh="shishkin", scheme="upwind", layer="auto",
          C=2.0, monitor="arc-length"):
    if not 8 <= N <= 20000:
        raise ValueError("N must be between 8 and 20000.")
    note = ""
    if mesh == "uniform":
        x = np.linspace(P["x0"], P["x1"], N + 1)
    elif mesh == "shishkin":
        x = shishkin_mesh(P, N, layer, C)
    else:
        x, it, ok = adaptive_mesh(P, N, scheme, monitor)
        note = f"Adaptive mesh: {'converged' if ok else 'NOT converged'} after {it} iterations. "
    u = solve_on(P, x, scheme)
    if P["exact"]:
        ue = P["exact"](x, P["eps"])
        err = np.max(np.abs(u - ue))
        note += f"Max error (exact): {err:.3e}"
    else:  # double-mesh: bisect every interval and compare
        fine = np.empty(2 * N + 1)
        fine[::2], fine[1::2] = x, (x[1:] + x[:-1]) / 2
        ue = None
        err = np.max(np.abs(u - solve_on(P, fine, scheme)[::2]))
        note += f"Max error (double-mesh estimate): {err:.3e}"
    return dict(x=x, u=u, exact=ue, error=float(err), note=note)


def convergence(P, Ns=(32, 64, 128, 256, 512, 1024), **kw):
    rows, prev = [], None
    for N in Ns:
        err = solve(P, N, **kw)["error"]
        rate = np.log2(prev / err) if prev and err > 0 else None
        rows.append({"N": N, "max error": f"{err:.3e}",
                     "order": "-" if rate is None else f"{rate:.2f}"})
        prev = err
    return rows


def plot(fig, r):
    """Draw the solution and the local mesh width on a matplotlib figure."""
    fig.clear()
    top, bot = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])
    top.plot(r["x"], r["u"], ".-", label="numerical")
    if r["exact"] is not None:
        top.plot(r["x"], r["exact"], "--", label="exact")
    top.set_ylabel("u(x)")
    top.legend()
    bot.semilogy((r["x"][1:] + r["x"][:-1]) / 2, np.diff(r["x"]), ".")
    bot.set_ylabel("mesh width h")
    bot.set_xlabel("x")
    fig.tight_layout()
