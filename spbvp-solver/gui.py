"""Desktop GUI:  python gui.py"""
import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import spbvp_core as core

root = tk.Tk()
root.title("Singularly perturbed BVP solver")
root.geometry("1100x720")
side = ttk.Frame(root, padding=10)
side.pack(side="left", fill="y")
main = ttk.Frame(root)
main.pack(side="right", fill="both", expand=True)
v = {}


def field(key, label, default, choices=None):
    row = len(v)
    ttk.Label(side, text=label).grid(row=row, column=0, sticky="w", pady=2)
    v[key] = tk.StringVar(value=default)
    w = (ttk.Combobox(side, textvariable=v[key], values=choices, state="readonly", width=24)
         if choices else ttk.Entry(side, textvariable=v[key], width=27))
    w.grid(row=row, column=1, pady=2)
    return w


names = list(core.EXAMPLES)
example = field("example", "Example", names[0], names)
for key, label, default in [
        ("a", "a(x)", "1"), ("b", "b(x)", "0"), ("f", "f(x)", "1"),
        ("exact", "Exact u (optional)", ""), ("eps", "epsilon", "0.01"),
        ("x0", "x0", "0"), ("x1", "x1", "1"),
        ("p0", "p0 (left)", "1"), ("q0", "q0 (left)", "0"), ("g0", "g0 (left)", "0"),
        ("p1", "p1 (right)", "1"), ("q1", "q1 (right)", "0"), ("g1", "g1 (right)", "0")]:
    field(key, label, default)
field("mesh", "Mesh", "shishkin", core.MESHES)
field("scheme", "Solver scheme", "upwind", core.SCHEMES)
field("N", "N (intervals)", "64")
field("layer", "Shishkin layer", "auto", core.LAYERS)
field("C", "Shishkin constant C", "2")
field("monitor", "Adaptive monitor", "arc-length", core.MONITORS)

fig = Figure(figsize=(7, 5))
canvas = FigureCanvasTkAgg(fig, main)
NavigationToolbar2Tk(canvas, main)
canvas.get_tk_widget().pack(fill="both", expand=True)
out = tk.Text(main, height=9, font="TkFixedFont")
out.pack(fill="x")


def load_example(_=None):
    for key, val in core.EXAMPLES[v["example"].get()].items():
        v[key].set(str(val))


def inputs():
    s = {k: var.get() for k, var in v.items()}
    nums = {k: float(s[k]) for k in "eps x0 x1 p0 q0 g0 p1 q1 g1".split()}
    P = core.make_problem(s["a"], s["b"], s["f"], exact=s["exact"], **nums)
    opts = dict(mesh=s["mesh"], scheme=s["scheme"], layer=s["layer"],
                C=float(s["C"]), monitor=s["monitor"])
    return P, int(s["N"]), opts


def show(text):
    out.delete("1.0", "end")
    out.insert("end", text)


def run(table=False):
    try:
        P, N, opts = inputs()
        r = core.solve(P, N, **opts)
        core.plot(fig, r)
        canvas.draw()
        text = r["note"]
        if table:
            rows = core.convergence(P, **opts)
            text = f"{'N':>6}{'max error':>14}{'order':>8}\n" + "\n".join(
                f"{x['N']:>6}{x['max error']:>14}{x['order']:>8}" for x in rows)
        show(text)
    except Exception as exc:
        messagebox.showerror("Could not solve", str(exc))


n = len(v)
ttk.Button(side, text="Solve", command=run).grid(row=n, column=0, columnspan=2, sticky="ew", pady=(10, 2))
ttk.Button(side, text="Convergence table", command=lambda: run(True)).grid(
    row=n + 1, column=0, columnspan=2, sticky="ew")
example.bind("<<ComboboxSelected>>", load_example)
load_example()
root.mainloop()
