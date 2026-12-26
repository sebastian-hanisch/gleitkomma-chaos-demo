"""Rechner-Chaos: Jede Gleitkomma-Bahn endet in einem Zyklus oder auf 0 - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Stück 3b der Linie „Dynamische Systeme“ (Kante: kontrast zu Stück 3). Aufbau nach DEMO-PLAYBOOK §2: Schnellstart und Zufalls-Seed in der Seitenleiste, die Regler
der Experimente stehen im Hauptbereich beim Experiment, Kernfrage mit Verdikt vor dem Expander.

Lauffähig mit: streamlit run app.py
"""

import pandas as pd
import streamlit as st

import gkc_algorithm as A
import gkc_constants as C
import gkc_evaluation as ev
import gkc_frozen as FZ
from gkc_layout import dunkles_design, kopf_css
from gkc_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from gkc_visualization import build_distance, build_doubling, build_end_states, build_orbit, build_root_law, build_sr, build_stat

st.set_page_config(page_title="Rechner-Chaos – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _orbit(x0, p):
    return A.orbit_against_exact(x0, p)


@st.cache_data(show_spinner=False)
def _stat(x0, n):
    return A.orbit_statistics(x0, n)


@st.cache_data(show_spinner=False)
def _doubling_many(art, n, seed, factor):
    return A.doubling_many(art, n, seed, factor)


@st.cache_data(show_spinner=False)
def _doubling_long(factor):
    return A.doubling_long(factor)


@st.cache_data(show_spinner=False)
def _lab(p, n, seed):
    return A.format_lab(p, n, seed)


@st.cache_data(show_spinner=False)
def _root(n, seed):
    rows = A.format_table(n, seed)
    return rows, A.root_law(rows), A.zero_share(rows)


@st.cache_data(show_spinner=False)
def _dreibit():
    return A.dreibit_table()


def _fmt_p(p):
    return ev.format_name(p)


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in gkc_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🔢 Rechner-Chaos: Jede Gleitkomma-Bahn endet in einem Zyklus oder auf 0")
st.markdown(
    """
Die **logistische Abbildung** x → 4x(1 − x) ist im Chaos-Lehrbuch das Standardbeispiel; im Rechner hat sie nur **endlich viele Zustände**. Also wiederholt jede Bahn irgendwann einen Zustand und läuft
**ewig im Kreis**, oder sie fällt in die **Null**, die sich nicht mehr verlassen lässt. Diese Demo misst, **wann** sich die Rechnerbahn von der exakten Bahn mit demselben Startwert trennt, ob ihre
Statistik trotzdem passt, **wo** sie endet und wie lang die Zyklen werden. Sie ist der Kontrast zu [Stück 3 (Chaos messen)](https://github.com/sebastian-hanisch/lyapunov-chaos-demo), das den
Lyapunov-Exponenten aus einer solchen Rechnerbahn schätzt.

Weiter unten: sechs Experimente (**🔬**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/chaos-im-rechner-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Eine einfache Rechenregel macht aus einer Zahl die nächste, immer wieder. In exakter Rechnung wachsen dabei winzige Unterschiede rasch, das nennt man **Chaos**. Ein Rechner kennt aber nur begrenzt viele Stellen und rundet. Deshalb passt seine Folge nach einer Weile nicht mehr zum Startwert. Und weil er nur endlich viele Zahlen speichern kann, wiederholt sich die Folge irgendwann, oder sie bleibt bei null stehen.

Trotzdem passen die Häufigkeiten, mit denen Bereiche besucht werden, in den geprüften Fällen zur Theorie. Die Demo misst, wann die Folge abweicht, wo sie endet und was sich ändert, wenn man beim Runden würfelt. Es ist eine einzige kleine Regel, keine große Simulation.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/chaos-im-rechner-erklaert.html)
        """
    )
# erklaerseite:einfach:end

with st.expander("So funktioniert Rechner-Chaos", expanded=True):
    st.markdown(
        """
1. **Ein Format mit p Mantissenbits.** Float16 hat p = 11, Float32 p = 24, Float64 p = 53. Nach jeder Rechenoperation (1 − x und 4·x·y einzeln) wird auf p Binärstellen gerundet; der Exponent ist unbegrenzt.
   Trotzdem erreicht eine Bahn nur endlich viele Werte: Jeder Wert ungleich 0 ist mindestens so groß wie der Startwert oder 2^(1−p), je nachdem, was kleiner ist.
2. **Endlicher Zustandsraum.** Eine Abbildung auf endlich vielen Werten wiederholt irgendwann einen Zustand. Ab dann läuft die Bahn **periodisch**. Die Zeit bis dahin heißt **Einschwingzeit**, die Länge des Kreises **Zykluslänge**.
3. **Die Null als Falle.** Liegt x innerhalb eines Fensters um 1/2, rundet 4x(1 − x) auf genau 1; danach ergibt 1 − 1 die Null, und 4·1·0 bleibt 0. Die Breite des Fensters ist rund 2·2^(−(p+3)/2).
4. **Zyklen finden.** Das Brent-Verfahren folgt einer Bahn und vergleicht sie mit einem Zeigepunkt, der nach 1, 2, 4, 8 … Schritten nachgesetzt wird; es liefert die kleinste Periode und die Einschwingzeit ohne die Bahn zu speichern.
5. **Die exakte Bahn** rechnet dieselbe Abbildung mit 120 Dezimalstellen (Python-`decimal`); der erste Schritt, in dem die Rechnerbahn mehr als 0,1 abweicht, ist der **Vorhersagehorizont**.
        """
    )

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("⚙️ Einstellungen")
    st.markdown("**Zufall**")
    seed = st.number_input(
        "Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1,
        help="Legt die Zufallsstartwerte der Experimente 3 bis 5 fest (eigener Zufallsgenerator SplitMix64: gleicher Zufalls-Seed, gleiche Zahlen auf jeder Plattform).",
    )
    st.button("🎲 Neuen Zufalls-Seed würfeln", width="stretch", on_click=randomize_seed)
    st.caption("Die Regler der Experimente stehen im Hauptbereich beim jeweiligen Experiment.")

# --- Experiment 1: Bahn gegen exakt -------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis: Rechnerbahn gegen exakte Bahn")
c1, c2 = st.columns(2)
e1_p = c1.select_slider("Format (Mantissenbits p)", options=C.E1_PS, key="e1_p", format_func=_fmt_p, help="p = 11 ist Float16, p = 24 Float32, p = 53 Float64; kleinere p sind erfundene Formate (Nachbildung bis p = 26).")
e1_start = c2.number_input("Startwert x₀", min_value=0.001, max_value=0.999, step=0.0001, format="%.4f", key="e1_start", help="Der Startwert wird zuerst auf das Format gerundet; beide Bahnen starten dort.")
orbit = _orbit(float(e1_start), int(e1_p))
m1, m2, m3 = st.columns(3)
m1.metric("Format", _fmt_p(int(e1_p)))
m2.metric("Erster Schritt mit Abstand über 0,1", "–" if orbit["horizon"] is None else str(orbit["horizon"]))
m3.metric("Erwartung log₂(0,1/ε)", ev.de(orbit["expected"], 1), delta="ε = 2⁻ᵖ", delta_color="off")
g1, g2 = st.columns(2)
g1.plotly_chart(build_orbit(orbit), width="stretch", key="orbit_chart")
g2.plotly_chart(build_distance(orbit), width="stretch", key="distance_chart")
st.caption("Links: die ersten 60 Schritte. Rechts: der Abstand beider Bahnen (logarithmisch) über 120 Schritte; er wächst im Mittel um den Faktor 2 je Schritt (Lyapunov-Exponent ln 2).")
if int(e1_p) == C.P_DREIBIT:
    ends = _dreibit()
    st.markdown(
        "**Handbeispiel von Hand:** Im Dreibit-Format gibt es in [½, 1) nur die Zahlen ½, ⅝, ¾, ⅞. Von den 31 Startwerten k/32 (auf 3 Bit gerundet) enden "
        + ", ".join(f"{v} im Endzustand „{k}“" for k, v in ends.items())
        + ". Bahn von 5/8: 5/8 → 1 → 0. Bahn von 7/8: 7/8 → 7/16 → 7/8 (Zweierzyklus)."
    )
if int(e1_p) <= C.P_EMULATION_MAX:
    st.dataframe(
        pd.DataFrame({"Schritt n": list(range(0, 9)), "Rechner": [f"{v:.12g}".replace(".", ",") for v in orbit["float"][:9]], "exakt": [f"{v:.12g}".replace(".", ",") for v in orbit["exact"][:9]]}),
        hide_index=True, width="stretch",
    )

st.markdown("## ❓ Kernfrage: Folgt die Rechnerbahn der exakten Bahn, und wo endet sie?")
kind, text = ev.verdict_horizon(orbit)
getattr(st, kind)(text)
st.markdown(
    "Die einzelne Float64-Bahn entfernt sich nach rund 50 Schritten von der exakten Bahn mit demselben Startwert (**Experiment 1**), ihre **Statistik** passt trotzdem (**Experiment 2**), und im Modell **endet** jede Rechnerbahn "
    "nach endlicher Zeit in einem Zyklus oder auf der Null (**Experimente 3 bis 6**)."
)

st.markdown("---")

# --- Experiment 2: Statistik ---------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 2: Die Statistik stimmt trotzdem")
e2_n = st.select_slider("Länge der Float64-Bahn (Schritte)", options=C.STAT_STEPS, key="e2_n", format_func=ev.groups, help=f"Startwert {C.X0_STATISTIK}; die Bahn wird mit einer exakten Stichprobe der Arkussinus-Verteilung gleicher Größe verglichen.")
stat = _stat(C.X0_STATISTIK, int(e2_n))
st.plotly_chart(build_stat(stat), width="stretch", key="stat_chart")
st.caption(f"Histogramm der Float64-Bahn ab x₀ = {C.X0_STATISTIK} (Mittel {ev.de(stat['mean'], 3)}; die Arkussinus-Verteilung hat das Mittel 0,5).")
kind, text = ev.verdict_stat(stat)
getattr(st, kind)(text)

st.markdown("---")

# --- Experiment 3: Verdopplungsabbildung ---------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 3: Verdopplungsabbildung x → 2x mod 1 bricht immer auf 0 zusammen")
a1, a2, a3, a4 = st.columns(4)
e3_factor = a1.selectbox("Faktor", options=C.DOUBLING_FACTORS, key="e3_factor", format_func=lambda f: "2 (Verdopplung)" if f == 2.0 else str(f).replace(".", ","),
                         help="Der Faktor 2 ist eine Zweierpotenz: jedes Ergebnis ist exakt darstellbar. Die anderen Faktoren sind nicht-dyadisch.")
e3_start = a2.number_input("Einzelner Startwert", min_value=0.0001, max_value=0.9999, step=0.0001, format="%.4f", key="e3_start",
                           help="13/16 = 0,8125 braucht 4 Schritte, 0,1 braucht 55: so viele Schritte, wie die letzte Binärstelle unter dem Komma liegt.")
e3_art = a3.radio("Zufallsstartwerte", options=list(range(len(C.DOUBLING_ARTS))), key="e3_art", format_func=lambda i: C.DOUBLING_ARTS[i])
e3_n = a4.select_slider("Zahl der Zufallsstartwerte", options=C.E3_N_OPTIONS, key="e3_n")
many = _doubling_many(int(e3_art), int(e3_n), int(seed), float(e3_factor))
single = A.doubling_single(float(e3_start), float(e3_factor))
long_runs = [_doubling_long(f) for f in C.DOUBLING_FACTORS[1:]]
st.plotly_chart(build_doubling(many), width="stretch", key="doubling_chart")
st.caption(
    "Einzelner Startwert: "
    + ("bricht nach " + str(single["steps"]) + " Schritten auf 0 zusammen" if single["steps"] is not None else f"bricht innerhalb von {C.DOUBLING_CAP} Schritten nicht auf 0 zusammen")
    + (f" (die Zahl hat {single['binary_digits']} Binärstellen unter dem Komma)." if single["binary_digits"] is not None else ".")
)
kind, text = ev.verdict_doubling(many, float(e3_factor), single, long_runs)
getattr(st, kind)(text)
st.caption("Das ist die Gleitkomma-Erklärung des Zweierpotenz-Artefakts der Rückkopplungs-Messungen: Bei einer Zweierpotenz als Parameter rechnet der Rechner exakt in Binärbrüchen, und exakte Binärbrüche enden.")

st.markdown("---")

# --- Experiment 4: Format-Labor ----------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 4: Format-Labor – wo enden die Bahnen?")
b1, b2 = st.columns(2)
e4_p = b1.select_slider("Format (Mantissenbits p)", options=C.E4_PS, key="e4_p", format_func=_fmt_p, help="Nachbildung mit p Bit; p = 11 stimmt bitgleich mit Float16, p = 24 mit Float32.")
e4_n = b2.select_slider("Zahl der Startwerte", options=C.E4_N_OPTIONS, key="e4_n", help="Gleichverteilt in (0,02; 0,98), auf das Format gerundet (Zufalls-Seed der Seitenleiste).")
with st.spinner("Zyklen suchen (Brent-Verfahren, alle Bahnen im Gleichschritt) …"):
    lab = _lab(int(e4_p), int(e4_n), int(seed))
st.plotly_chart(build_end_states(lab), width="stretch", key="lab_chart")
kind, text = ev.verdict_lab(lab)
getattr(st, kind)(text)
cyc = pd.DataFrame(
    [{"Zykluslänge": ev.groups(c["lam"]), "kleinster Punkt": f"{c['low']:.6e}".replace(".", ","), "Starts": c["starts"], "Einschwingzeit (Median)": ev.groups(int(c["mu_median"]))} for c in lab["cycles"]]
)
if len(cyc):
    st.dataframe(cyc, hide_index=True, width="stretch")

f64 = FZ.load_float64()
st.markdown("**Float64 (p = 53), vorgerechnet** – diese Messreihe dauert zu lang für die App (`tools/vorrechnen.py float64`):")
if f64 is None:
    st.info("Die vorgerechnete Float64-Messreihe (gkc_vorgerechnet_float64.json) liegt nicht vor.")
    f64s = None
else:
    f64s = FZ.float64_summary(f64)
    n64 = f64s["n"]
    st.info(
        f"{n64} Startwerte, Zyklensuche nach Brent: **{ev.percent(f64s['zero'], n64)}** enden auf 0, {ev.percent(f64s['n_cycle'], n64)} in Zyklen der Längen {ev.describe_cycles(f64s['cycles'], 5)}; "
        f"Einschwingzeit der Zyklen-Starts im Median {ev.sci(f64s['mu_median_cycle'], 1)} Schritte, bis zum Nullpunkt im Median {ev.sci(f64s['mu_median_zero'], 1)}."
    )
    st.dataframe(
        pd.DataFrame([{"Zykluslänge": ev.groups(c["lam"]), "kleinster Punkt": f"{c['low']:.6e}".replace(".", ","), "Starts": c["starts"], "Einschwingzeit (Median)": ev.groups(int(c["mu_median"]))} for c in f64s["cycles"]]),
        hide_index=True, width="stretch",
    )
    win = f64["fenster"]
    st.caption(f"Fenster um 1/2, das auf 0 führt (exakt gezählt): {ev.groups(win['oberhalb'])} Float64-Zahlen oberhalb und {ev.groups(win['unterhalb'])} unterhalb von 1/2, Gesamtbreite {ev.sci(win['breite'], 2)}, "
               f"Wahrscheinlichkeit je Schritt bei Arkussinus-Dichte {ev.sci(win['wahrscheinlichkeit_je_schritt'], 2)}.")

st.markdown("---")

# --- Experiment 5: Wurzelgesetz ----------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 5: Wurzelgesetz – wie wächst die Zykluslänge mit den Mantissenbits?")
e5_n = st.select_slider("Startwerte je Format (19 Formate, p = 8 bis 26)", options=C.E5_N_OPTIONS, key="e5_n", help="Je mehr Startwerte, desto verlässlicher die Gerade; 2000 braucht einige Sekunden.")
with st.spinner("19 Formate messen …"):
    rows, law, share = _root(int(e5_n), int(seed))
st.plotly_chart(build_root_law(law, None if f64s is None else f64s["gmean_len"]), width="stretch", key="root_chart")
kind, text = ev.verdict_root(law, share, f64s)
getattr(st, kind)(text)
st.caption("Eigene Messung über die 19 Formate. Die Erwartung 0,5 je Bit stammt aus den zufälligen Abbildungen: Auf N Zuständen sind Zykluslänge und Einschwingzeit im Mittel je etwa √(πN/8) (Flajolet und Sedgewick, Analytic Combinatorics, Abschnitt VII.3); Corless nennt die Wurzel-Skalierung für die Gauß-Abbildung.")

st.markdown("---")

# --- Experiment 6: stochastisches Runden -------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 6: Rundung zum Nächsten gegen stochastisches Runden")
e6_p = st.select_slider("Format (Mantissenbits p)", options=C.SR_P_OPTIONS, key="e6_p", format_func=_fmt_p, help="Die drei Formate sind vorgerechnet (4000 Bahnen, bis 10⁵ Schritte): `tools/vorrechnen.py stochastisch`.")
sr_data = FZ.load_sr()
if sr_data is None:
    st.info("Die vorgerechnete Messreihe (gkc_vorgerechnet_stochastisch.json) liegt nicht vor.")
else:
    runs = {(r["p"], r["mode"]): r for r in sr_data["laeufe"]}
    rn, sr = runs[(int(e6_p), "RN")], runs[(int(e6_p), "SR")]
    st.plotly_chart(build_sr(rn, sr), width="stretch", key="sr_chart")
    kind, text = ev.verdict_sr(rn, sr)
    getattr(st, kind)(text)
    st.caption("Vorgerechnet; eigene Nachbildung der beiden Rundungen, keine Quelle. Solange eine stochastisch gerundete Bahn lebt, hat sie die richtige Verteilung; am Ende läuft sie auf 0, aus [0, 1] hinaus oder (in Float16 bei 9 von 4000 Bahnen) in den festen Punkt 3/4.")

sync_query_params({k: st.session_state[k] for k in ("seed_input", "e1_p", "e1_start", "e2_n", "e3_factor", "e3_start", "e3_art", "e3_n", "e4_p", "e4_n", "e5_n", "e6_p")})

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Parameter r = 4** | Für r < 4 gilt in exakter Rechnung f ≤ r/4 < 1; bei r = 3,9 rundet das Produkt in den geprüften 10⁶ Schritten nicht auf 1 (gerechnet, ein Test prüft das), bei r = 3,9999999999999996 aber doch, und die Null ist erreichbar. Zyklen gibt es dort weiter. | [Stück 2: logistische Abbildung](https://github.com/sebastian-hanisch/logistische-abbildung-demo) |
| **Nachbildung mit p ≤ 26 Bit, Exponent unbegrenzt** | Keine Subnormalen, kein Überlauf: Bahnen, die in echtem Float16 unterlaufen würden, tun es hier nicht. Für p > 26 ist das Produkt in Float64 nicht mehr exakt; die Nachbildung lehnt solche Formate ab. Float64 steht nur vorgerechnet da. | – |
| **Startwerte in (0,02; 0,98), gleichverteilt** | Der Anteil auf 0 und die Zyklen hängen an der Verteilung der Startwerte; nahe 0 dauert es viele Schritte, bis die Bahn wächst. | – |
| **Wenige Float64-Starts** | 240 Startwerte reichen für den häufigsten Zyklus, die seltenen sind unscharf (ein Anteil von 164 aus 240 hat einen Standardfehler von rund 3 Punkten). | – |
| **Stochastisches Runden nur nachgebaut** | Die Messung zeigt, was in diesem Modell mit dieser Operationsfolge geschieht, nicht, ob stochastisches Runden anderswo Perioden verhindert. | – |
| **Beschattung** | Dass jede Rechnerbahn von einer wahren Bahn beschattet wird (Corless, für die Gauß-Abbildung bewiesen), ist hier nicht gemessen. | – |
| **Lyapunov-Exponent** | Ein Exponent aus einer Rechnerbahn ist ein Statistikwert, keine Eigenschaft einer einzelnen Bahn der Abbildung. | [Stück 3](https://github.com/sebastian-hanisch/lyapunov-chaos-demo), [Stück 10](https://github.com/sebastian-hanisch/exponent-aus-daten-demo) |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/chaos-im-rechner-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind die logistische Abbildung bei $r = 4$, ein Zahlenformat mit $p$ Mantissenbits und ein Startwert; gesucht ist, wie lange die gerundete Bahn der exakten folgt, in welchem Kreislauf sie endet und wie oft sie auf null fällt.

| Symbol | Bedeutung |
|---|---|
| $p$ | Zahl der Mantissenbits des Formats (Float16: 11, Float32: 24, Float64: 53) |
| $\mathrm{fl}_p(v)$ | Wert $v$, auf $p$ signifikante Binärstellen gerundet |
| $x_k$ | Zahl nach $k$ Schritten, zwischen 0 und 1 |
| $\mu$ | Einschwingzeit: Schritte bis zum Beginn des Kreislaufs |
| $\lambda$ | Zykluslänge: Schritte je Umlauf |
| $d$ | Abweichung eines Werts von 1/2 (Wert minus 1/2) |
| $g(x)$ | Verdopplungsabbildung: verdoppeln und den ganzzahligen Teil streichen |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/chaos-im-rechner-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        r"""
**Abbildung.** Logistische Abbildung bei $r = 4$: $f(x) = 4x(1 - x)$ auf $[0, 1]$. Der Lyapunov-Exponent ist $\ln 2$; die Dichte der Bahnen ist die Arkussinus-Dichte $\rho(x) = 1 / (\pi \sqrt{x(1-x)})$ mit der Verteilungsfunktion $F(x) = \tfrac{2}{\pi} \arcsin \sqrt{x}$.

**Rechnerformat.** $\mathrm{fl}_p(v)$ rundet $v$ auf $p$ signifikante Binärstellen (zum Nächsten, Gleichstand auf gerade Mantisse). Ein Rechenschritt ist $x_{k+1} = \mathrm{fl}_p\bigl(4\,x_k\,\mathrm{fl}_p(1 - x_k)\bigr)$.

**Horizont.** Der Rundungsfehler je Schritt hat die Größenordnung $\varepsilon = 2^{-p}$ und wächst im Mittel wie $2^k$; der Abstand $0{,}1$ wäre nach rund $\log_2(0{,}1/\varepsilon)$ Schritten erreicht (Erwartung, die gemessene Zahl liegt für Float64 darüber, siehe README).

**Die Null.** Für $x = \tfrac12 + d$ ist $4x(1-x) = 1 - 4d^2$. Der Rechner liefert genau $1$, wenn $4d^2$ höchstens die Hälfte des Abstands $2^{-p}$ unter der $1$ ist, also für $|d| \le 2^{-(p+3)/2}$; danach ist $1 - 1 = 0$ und $4 \cdot 1 \cdot 0 = 0$. Bei Arkussinus-Dichte ist die Wahrscheinlichkeit je Schritt rund $2 \cdot \tfrac{2}{\pi} \cdot 2^{-(p+3)/2}$.

**Endlicher Zustandsraum.** Bei unbegrenztem Exponenten gibt es in $[0,1]$ unendlich viele Zahlen des Formats, eine Bahn erreicht aber nur endlich viele: Jeder Bahnwert ungleich 0 ist mindestens $\min(x_0, 2^{1-p})$ (unterhalb von $\tfrac12$ wächst der Wert, oberhalb ist $1-x$ mindestens $2^{-p}$), und oberhalb dieser Schranke liegen nur endlich viele Formatzahlen. Jede Bahn wiederholt daher einen Zustand, $x_{\mu + \lambda} = x_{\mu}$ mit der Einschwingzeit $\mu$ und der kleinsten Periode $\lambda$; für eine zufällige Abbildung auf $N$ Zuständen sind $\lambda$ und $\mu$ im Mittel je etwa $\sqrt{\pi N/8}$. Wächst $N$ mit $2^{p}$, ist die Steigung $0{,}5$ von $\log_2 \lambda$ gegen $p$ zu erwarten (Erwartung, Experiment 5 misst sie).

**Verdopplungsabbildung.** $g(x) = 2x \bmod 1$ schiebt die Binärstellen um eine Stelle nach links. Eine Float64-Zahl mit der letzten Binärstelle an der Stelle $s$ unter dem Komma ist nach genau $s$ Schritten $0$.

**Literatur.** R. M. Corless, *Numerical Methods for Chaotic ODE*, [arXiv 2501.06123](https://arxiv.org/abs/2501.06123): Jede berechnete Bahn ist periodisch, die Zykluslänge wächst im Beispiel der Gauß-Abbildung wie die Wurzel der Zahl der Gleitkommazahlen; für die logistische Abbildung und die Bernoulli-Abbildung gelte dasselbe. M. Klöwer u. a., [Sci. Rep. 13 (2023) 11410](https://pmc.ncbi.nlm.nih.gov/articles/PMC10349059/): „periodisch“ heißt bitweise gleicher Zustand; stochastisches Runden verhindert nach ihren Angaben das Einlaufen in periodische Orbits. P. Flajolet, R. Sedgewick, *Analytic Combinatorics*, Abschnitt VII.3: Kennzahlen zufälliger Abbildungen. Die Messungen dieser Demo sind eigene.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zur Reihe: [Dynamische Systeme: Ruhepunkt, Kreislauf, Chaos](https://sebastianhanisch.net/konzepte-dynamische-systeme.html)."
)
