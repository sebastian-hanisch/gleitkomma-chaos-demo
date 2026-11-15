"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import math

import numpy as np
import plotly.graph_objects as go

import gkc_constants as C


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=360):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=-0.25), plot_bgcolor="rgba(0,0,0,0)")
    return lock_axes(fig)


def build_orbit(d, steps=60):
    """Rechnerbahn und exakte Bahn der ersten Schritte."""
    k = list(range(min(steps, len(d["float"]) - 1) + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=k, y=[d["exact"][i] for i in k], mode="lines+markers", name="exakt (120 Stellen)", line=dict(color=C.COLOR_EXACT, width=3), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=k, y=[d["float"][i] for i in k], mode="lines+markers", name="Rechner", line=dict(color=C.COLOR_FLOAT, width=2, dash="dot"), marker=dict(size=5)))
    fig.update_xaxes(title_text="Schritt n")
    fig.update_yaxes(title_text="x_n", range=[-0.05, 1.05])
    return _base(fig)


def build_distance(d):
    """Abstand Rechner gegen exakt (logarithmisch) mit der Linie 0,1 und dem Horizont."""
    k = list(range(len(d["dist"])))
    y = [max(v, 1e-300) for v in d["dist"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=k, y=y, mode="lines", name="Abstand", line=dict(color=C.COLOR_LINE, width=3), hovertemplate="n = %{x}: %{y:.2e}<extra></extra>"))
    fig.add_hline(y=C.HORIZON_THRESHOLD, line=dict(color="grey", dash="dash"), annotation_text="0,1", annotation_position="top left")
    if d["horizon"] is not None:
        fig.add_vline(x=d["horizon"], line=dict(color=C.COLOR_EXACT, dash="dot"), annotation_text=f"Schritt {d['horizon']}", annotation_position="top right")
    fig.update_xaxes(title_text="Schritt n")
    fig.update_yaxes(title_text="|Rechner − exakt|", type="log", range=[-18, 0.5])
    return _base(fig, 320)


def build_stat(s):
    """Histogramm der Bahn gegen die Arkussinus-Dichte 1/(pi sqrt(x(1-x)))."""
    edges, hist = s["edges"], s["hist"]
    mid = 0.5 * (edges[:-1] + edges[1:])
    xs = np.linspace(0.004, 0.996, 400)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=mid, y=hist, width=edges[1] - edges[0], name="Float64-Bahn", marker_color=C.COLOR_GREY, hovertemplate="x = %{x:.3f}: %{y:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=1 / (math.pi * np.sqrt(xs * (1 - xs))), mode="lines", name="Arkussinus-Dichte", line=dict(color=C.COLOR_EXACT, width=3)))
    fig.update_xaxes(title_text="x")
    fig.update_yaxes(title_text="Dichte", range=[0, 4])
    return _base(fig)


def build_doubling(many, cap=C.DOUBLING_CAP):
    """Verteilung der Schritte bis 0 (Starts, die nicht zusammenbrechen, stehen in einem eigenen Balken)."""
    steps = many["steps"]
    done = steps[steps >= 0]
    fig = go.Figure()
    if len(done):
        vals, counts = np.unique(done, return_counts=True)
        fig.add_trace(go.Bar(x=vals, y=counts, name="Schritte bis 0", marker_color=C.COLOR_FLOAT, hovertemplate="%{x} Schritte: %{y} Starts<extra></extra>"))
    rest = int(np.sum(steps < 0))
    if rest:
        fig.add_trace(go.Bar(x=[cap + 5], y=[rest], name=f"nicht innerhalb von {cap} Schritten", marker_color=C.COLOR_EXACT))
    fig.update_xaxes(title_text="Schritte bis x = 0", range=[0, (cap + 15) if rest else max(60, int(done.max()) + 5 if len(done) else 60)])
    fig.update_yaxes(title_text="Zahl der Startwerte")
    return _base(fig, 300)


def build_end_states(es):
    """Zahl der Starts je Endzustand: Nullpunkt, fester Punkt 3/4, Zyklen nach Länge."""
    labels, values, colors = [], [], []
    if es["zero"]:
        labels.append("Nullpunkt")
        values.append(es["zero"])
        colors.append(C.COLOR_ZERO)
    if es["fix34"]:
        labels.append("fester Punkt 3/4")
        values.append(es["fix34"])
        colors.append(C.COLOR_OUT)
    for c in es["cycles"][:10]:
        labels.append(f"Zyklus {c['lam']:,}".replace(",", "."))
        values.append(c["starts"])
        colors.append(C.COLOR_ALIVE)
    if es["over_cap"]:
        labels.append("kein Zyklus erkannt")
        values.append(es["over_cap"])
        colors.append(C.COLOR_GREY)
    fig = go.Figure(go.Bar(x=labels, y=values, marker_color=colors, hovertemplate="%{x}: %{y} Starts<extra></extra>"))
    fig.update_xaxes(type="category")
    fig.update_yaxes(title_text="Zahl der Starts")
    return _base(fig, 320)


def build_root_law(law, f64_gmean=None):
    """Zykluslänge gegen Zahl der Mantissenbits (logarithmisch) mit der Geraden des geometrischen Mittels und dem vorgerechneten Float64-Punkt."""
    ps = law["ps"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ps, y=law["longest"], mode="markers", name="längster gefundener Zyklus", marker=dict(color=C.COLOR_GREY, size=8, symbol="triangle-up")))
    fig.add_trace(go.Scatter(x=ps, y=law["common"], mode="markers", name="häufigster Zyklus", marker=dict(color=C.COLOR_OUT, size=8, symbol="square")))
    fig.add_trace(go.Scatter(x=ps, y=law["gmean"], mode="markers", name="geometrisches Mittel", marker=dict(color=C.COLOR_FLOAT, size=9)))
    g = law["gmean_fit"]
    xs = [min(ps), 53]
    fig.add_trace(go.Scatter(x=xs, y=[2.0 ** (g["slope"] * x + g["intercept"]) for x in xs], mode="lines", name=f"Gerade (Steigung {g['slope']:.2f}".replace(".", ",") + ")",
                             line=dict(color=C.COLOR_LINE, dash="dash")))
    if f64_gmean:
        fig.add_trace(go.Scatter(x=[53], y=[f64_gmean], mode="markers", name="Float64, vorgerechnet", marker=dict(color=C.COLOR_EXACT, size=12, symbol="diamond")))
    fig.update_xaxes(title_text="Mantissenbits p")
    fig.update_yaxes(title_text="Zykluslänge (Schritte)", type="log")
    return _base(fig, 400)


def build_sr(rn, sr):
    """Anteile gegen die Zeit: Nullpunkt, außerhalb von [0, 1] und übrige Bahnen, Rundung zum Nächsten gegen stochastisches Runden."""
    n = rn["lanes"]
    fig = go.Figure()

    def line(run, key, name, color, dash):
        fig.add_trace(go.Scatter(x=[r["t"] for r in run["rows"]], y=[100.0 * r[key] / n for r in run["rows"]], mode="lines+markers", name=name,
                                 line=dict(color=color, width=2, dash=dash), marker=dict(size=5), hovertemplate="t = %{x}: %{y:.1f} %<extra></extra>"))

    line(rn, "zero", "Nullpunkt, zum Nächsten", C.COLOR_ZERO, "solid")
    line(sr, "zero", "Nullpunkt, stochastisch", C.COLOR_ZERO, "dot")
    line(sr, "outside", "außerhalb [0, 1], stochastisch", C.COLOR_OUT, "dot")
    line(rn, "alive", "übrig, zum Nächsten", C.COLOR_ALIVE, "solid")
    line(sr, "alive", "übrig, stochastisch", C.COLOR_ALIVE, "dot")
    fig.update_xaxes(title_text="Schritt t", type="log")
    fig.update_yaxes(title_text="Anteil der Bahnen (%)", range=[-2, 102])
    return _base(fig, 380)
