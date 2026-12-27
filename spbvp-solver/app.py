"""Web app:  streamlit run app.py"""
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure
import spbvp_core as core

st.set_page_config(page_title="SPBVP solver", layout="wide")
st.title("Singularly perturbed BVP solver")
st.latex(r"-\varepsilon u'' + a(x)u' + b(x)u = f(x),\quad x\in[x_0,x_1]")
st.latex(r"p_0u - q_0u' = g_0 \text{ at } x_0,\qquad p_1u + q_1u' = g_1 \text{ at } x_1")

with st.sidebar:
    name = st.selectbox("Example", list(core.EXAMPLES))
    ex = core.EXAMPLES[name]
    k = lambda key: f"{name}-{key}"  # fields reset when the example changes
    a = st.text_input("a(x)", ex["a"], key=k("a"))
    b = st.text_input("b(x)", ex["b"], key=k("b"))
    f = st.text_input("f(x)", ex["f"], key=k("f"))
    exact = st.text_input("Exact u (optional)", ex["exact"], key=k("exact"))
    eps = st.number_input("epsilon", 1e-10, 1.0, 0.01, format="%.1e")
    N = st.select_slider("N (intervals)", [16, 32, 64, 128, 256, 512, 1024, 2048], 64)
    mesh = st.selectbox("Mesh", core.MESHES, index=1)
    scheme = st.selectbox("Solver scheme", core.SCHEMES)
    layer, C, monitor = "auto", 2.0, "arc-length"
    if mesh == "shishkin":
        layer = st.selectbox("Layer location", core.LAYERS)
        C = st.number_input("Shishkin constant C", 0.5, 10.0, 2.0)
    if mesh == "adaptive":
        monitor = st.selectbox("Monitor function", core.MONITORS)
    with st.expander("Domain and boundary conditions"):
        x0 = st.number_input("x0", value=0.0)
        x1 = st.number_input("x1", value=1.0)
        bc = {}
        for key, default in [("p0", 1.0), ("q0", 0.0), ("g0", ex["g0"]),
                             ("p1", 1.0), ("q1", 0.0), ("g1", ex["g1"])]:
            bc[key] = st.number_input(key, value=default, key=k(key))

try:
    P = core.make_problem(a, b, f, eps, exact=exact, x0=x0, x1=x1, **bc)
    opts = dict(mesh=mesh, scheme=scheme, layer=layer, C=C, monitor=monitor)
    r = core.solve(P, N, **opts)
    st.info(r["note"])
    fig = Figure(figsize=(9, 5.5))
    core.plot(fig, r)
    st.pyplot(fig)
    data = {"x": r["x"], "u": r["u"]}
    if r["exact"] is not None:
        data["exact"] = r["exact"]
    st.download_button("Download solution (CSV)",
                       pd.DataFrame(data).to_csv(index=False), "solution.csv", "text/csv")
    if st.button("Build convergence table"):
        st.table(pd.DataFrame(core.convergence(P, **opts)))
except Exception as exc:
    st.error(f"Could not solve: {exc}")
