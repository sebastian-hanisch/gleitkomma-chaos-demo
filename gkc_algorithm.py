"""Messroutinen der Experimente (alle rein: gleiche Eingabe, gleiche Ausgabe; Zufall nur über SplitMix64).

Die Rechenkerne (Rundung, Brent, exakte Bahn) stehen in gkc_core.py; hier stehen die Messungen darüber: Bahn gegen exakt, Statistik der Bahn, Verdopplungsabbildung,
Format-Labor, Wurzelgesetz, Rundung zum Nächsten gegen stochastisches Runden."""

import math

import numpy as np

import gkc_constants as C
import gkc_core as K
from gkc_rng import SplitMix64


# ----------------------------------------------------------------------------------------------------------------------------- Experiment 1
def orbit_against_exact(x0: float, p: int, n: int = C.HORIZON_STEPS) -> dict:
    """Rechnerbahn im p-Bit-Format und exakte Bahn (Decimal) ab demselben Startwert; Abstand je Schritt und erster Schritt mit Abstand über 0,1."""
    fl = K.float_orbit(x0, n, p)
    ex = K.exact_orbit(fl[0], n, C.DECIMAL_DIGITS)
    dist = [float(abs(__import__("decimal").Decimal(f) - e)) for f, e in zip(fl, ex)]
    first = next((k for k in range(1, n + 1) if dist[k] > C.HORIZON_THRESHOLD), None)
    eps = 2.0 ** (-p)
    return {"p": p, "x0": fl[0], "float": fl, "exact": [float(e) for e in ex], "dist": dist, "horizon": first,
            "expected": math.log2(C.HORIZON_THRESHOLD / eps)}


def horizon_sample(p: int, n_starts: int, seed: int, max_steps: int = 120) -> list:
    """Horizont (erster Schritt mit Abstand über 0,1) für n_starts Zufallsstartwerte; None, wenn er innerhalb von max_steps nicht eintritt."""
    rng = SplitMix64(seed)
    out = []
    for _ in range(n_starts):
        x0 = C.START_LO + (C.START_HI - C.START_LO) * rng.random()
        out.append(K.horizon(x0, p, C.HORIZON_THRESHOLD, max_steps, C.DECIMAL_DIGITS))
    return out


# ----------------------------------------------------------------------------------------------------------------------------- Experiment 2
def float64_orbit(x0: float, n: int) -> np.ndarray:
    """n Schritte der logistischen Abbildung in Float64; die Folge endet vorzeitig als Nullen, wenn die Bahn auf 0 fällt (das Feld hat immer die Länge n + 1)."""
    out = np.empty(n + 1)
    x = float(x0)
    out[0] = x
    for i in range(1, n + 1):
        x = 4.0 * x * (1.0 - x)
        out[i] = x
    return out


def ks_arcsine(xs: np.ndarray) -> float:
    """Kolmogorov-Abstand der Stichprobe zur Arkussinus-Verteilung F(x) = (2/pi) arcsin(sqrt x)."""
    xs = np.sort(np.asarray(xs, dtype=np.float64))
    n = len(xs)
    cdf = (2 / math.pi) * np.arcsin(np.sqrt(np.clip(xs, 0.0, 1.0)))
    upper = np.arange(1, n + 1) / n
    lower = np.arange(0, n) / n
    return float(max(np.max(upper - cdf), np.max(cdf - lower)))


def exact_arcsine_sample(n: int, seed: int) -> np.ndarray:
    """Unabhängige Stichprobe der Arkussinus-Verteilung: sin^2(pi u / 2) mit u gleichverteilt (Inversion)."""
    u = SplitMix64(seed).uniform_array(n)
    return np.sin(0.5 * math.pi * u) ** 2


def orbit_statistics(x0: float, n: int, seed: int = C.STAT_SAMPLE_SEED) -> dict:
    """Statistik einer Float64-Bahn gegen die Arkussinus-Verteilung und gegen eine exakte Stichprobe gleicher Größe."""
    orbit = float64_orbit(x0, n)[1:]
    sample = exact_arcsine_sample(n, seed)
    hist, edges = np.histogram(orbit, bins=40, range=(0.0, 1.0), density=True)
    return {"n": n, "ks_orbit": ks_arcsine(orbit), "ks_sample": ks_arcsine(sample), "scale": 1 / math.sqrt(n), "hist": hist, "edges": edges,
            "zero_steps": int(np.sum(orbit == 0.0)), "mean": float(orbit.mean())}


# ----------------------------------------------------------------------------------------------------------------------------- Experiment 3
def doubling_many(art: int, n: int, seed: int, factor: float = 2.0, cap: int = C.DOUBLING_CAP) -> dict:
    """Schritte bis 0 der Abbildung x -> (factor x) mod 1 für n Zufallsstartwerte (art 0: Vielfache von 2^-53 wie random(); art 1: 0,02 + 0,96 u, also beliebige Float64-Zahlen)."""
    u = SplitMix64(seed).uniform_array(n)
    x0 = u if art == 0 else C.START_LO + (C.START_HI - C.START_LO) * u
    steps = K.doubling_steps_vec(x0, factor, cap)
    done = steps[steps >= 0]
    return {"n": n, "steps": steps, "collapsed": int(len(done)), "max": int(done.max()) if len(done) else None,
            "mean": float(done.mean()) if len(done) else None, "x0": x0}


def doubling_single(x0: float, factor: float = 2.0, cap: int = C.DOUBLING_CAP, show: int = 8) -> dict:
    """Ein Startwert: Schritte bis 0, die ersten Werte der Bahn und (für den Faktor 2) die Zahl der Binärstellen unter dem Komma, die den Schritten gleich sein muss."""
    steps = K.doubling_steps(x0, factor, cap)
    orbit = [float(x0)]
    for _ in range(show):
        orbit.append((factor * orbit[-1]) % 1.0)
    return {"x0": float(x0), "factor": factor, "steps": steps, "orbit": orbit, "binary_digits": K.binary_digits_below_point(float(x0)) if factor == 2.0 else None}


def doubling_long(factor: float, starts=C.DOUBLING_LONG_STARTS, n_steps: int = C.DOUBLING_LONG_STEPS) -> dict:
    """Gegenprobe: lange Bahnen mit dem Faktor `factor`; Zahl der Schritte mit x = 0 je Startwert (n_steps Schritte)."""
    zeros = []
    for x0 in starts:
        x, z = float(x0), 0
        for _ in range(n_steps):
            x = (factor * x) % 1.0
            if x == 0.0:
                z += 1
                break
        zeros.append(z)
    return {"factor": factor, "starts": list(starts), "n_steps": n_steps, "zero_hits": zeros}


# ----------------------------------------------------------------------------------------------------------------------------- Experiment 4 und 5
def lab_seed(seed: int, p: int) -> int:
    return seed * 100 + p


def format_lab(p: int, n_starts: int, seed: int, cap: int = C.CYCLE_CAP) -> dict:
    """Endzustände von n_starts Startwerten im p-Bit-Format (r = 4): Nullpunkt, fester Punkt 3/4, Zyklen (Länge, kleinster Punkt) mit Zahl der Starts, Einschwingzeit."""
    x0 = K.random_starts(n_starts, p, SplitMix64(lab_seed(seed, p)), C.START_LO, C.START_HI)
    es = K.end_states(K.brent_lanes(x0, p, cap))
    es["p"] = p
    es["seed"] = seed
    return es


def format_table(n_starts: int, seed: int, ps=C.FORMAT_PS) -> list:
    return [format_lab(p, n_starts, seed) for p in ps]


def _slope(ps, values):
    """Steigung von log2(values) gegen p mit Standardfehler und Achsenabschnitt (kleinste Quadrate)."""
    ps = np.asarray(ps, dtype=float)
    y = np.log2(np.asarray(values, dtype=float))
    coef, cov = np.polyfit(ps, y, 1, cov=True)
    return float(coef[0]), float(math.sqrt(cov[0, 0])), float(coef[1])


def root_law(rows: list) -> dict:
    """Wurzelgesetz: Steigung von log2(Zykluslänge) gegen p für vier Größen (längster gefundener Zyklus; geometrisches Mittel der Länge über die Starts in Zyklen; Länge des
    häufigsten Zyklus; Median der Einschwingzeit) mit Standardfehler und der Fortsetzung der Geraden nach p = 53. Nur Formate mit mindestens einem Zyklus gehen ein."""
    ps, longest, gmean, common, mu = [], [], [], [], []
    for r in rows:
        if not r["cycles"]:
            continue
        ps.append(r["p"])
        longest.append(max(c["lam"] for c in r["cycles"]))
        weights = [(c["lam"], c["starts"]) for c in r["cycles"]]
        total = sum(w for _, w in weights)
        gmean.append(math.exp(sum(w * math.log(L) for L, w in weights) / total))
        common.append(max(r["cycles"], key=lambda c: (c["starts"], -c["lam"]))["lam"])
        mu.append(r["mu_median_cycle"])
    out = {"ps": ps, "longest": longest, "gmean": gmean, "common": common, "mu_median": mu}
    for name, values in (("longest", longest), ("gmean", gmean), ("common", common), ("mu_median", mu)):
        s, se, b = _slope(ps, values)
        out[name + "_fit"] = {"slope": s, "se": se, "intercept": b, "at53": 2.0 ** (s * K.P_FLOAT64 + b)}
    return out


def zero_share(rows: list) -> dict:
    """Anteil der Starts im Nullpunkt je Format; kleinster, größter, Mittel, Zahl der Formate mit Anteil 0 und mit mindestens 0,05."""
    shares = [r["zero"] / r["n"] for r in rows]
    return {"shares": shares, "min": min(shares), "max": max(shares), "mean": float(np.mean(shares)),
            "n_zero": sum(1 for s in shares if s == 0), "n_ge_005": sum(1 for s in shares if s >= 0.05), "n_formats": len(shares)}


# ----------------------------------------------------------------------------------------------------------------------------- Dreibit-Handbeispiel
def dreibit_orbit(x0: float, n: int = 8) -> list:
    return K.float_orbit(x0, n, C.P_DREIBIT)


def dreibit_table() -> dict:
    """Die 31 Startwerte k/32 (auf 3 Bit gerundet) im Dreibit-Format: Endzustand je Start (Nullpunkt, fester Punkt 3/4, Zweierzyklus)."""
    ends = {"Nullpunkt": 0, "fester Punkt 3/4": 0, "Zweierzyklus (7/8, 7/16)": 0}
    for k in range(1, 32):
        r = K.brent(C.P_DREIBIT, K.round_p(k / 32, C.P_DREIBIT), 10_000)
        lam, _, low = r
        if lam == 1 and low == 0.0:
            ends["Nullpunkt"] += 1
        elif lam == 1 and low == 0.75:
            ends["fester Punkt 3/4"] += 1
        else:
            ends["Zweierzyklus (7/8, 7/16)"] += 1
    return ends


# ----------------------------------------------------------------------------------------------------------------------------- Experiment 6
def sr_vec(v: np.ndarray, p: int, rng: SplitMix64) -> np.ndarray:
    """Stochastisches Runden auf p Bit: aufwärts mit der Wahrscheinlichkeit gleich dem Bruchteil über dem unteren Nachbarn (erwartungstreu)."""
    m, e = np.frexp(v)
    s = np.ldexp(m, p)
    low = np.floor(s)
    up = rng.uniform_array(len(v)) < (s - low)
    return np.ldexp(low + up, e - p)


def checkpoints(T: int, k: int = C.SR_CHECKPOINTS) -> list:
    pts = {int(round(t)) for t in np.logspace(1, math.log10(T), k)}
    pts.add(T)
    return sorted(pts)


def rounding_run(p: int, mode: str, lanes: int, T: int, seed: int, marks=None) -> dict:
    """Logistische Abbildung r = 4 im p-Bit-Format, jede Operation (1 - x und 4 x y) einzeln gerundet: mode "RN" zum Nächsten, "SR" stochastisch.
    Zu den Zeiten `checkpoints(T)`: Zahl der Bahnen im Nullpunkt, im festen Punkt 3/4, außerhalb von [0, 1] (läuft nach minus Unendlich) und die übrigen mit
    ihrem Kolmogorov-Abstand zur Arkussinus-Verteilung (nur bei mindestens 100 übrigen Bahnen)."""
    if mode not in ("RN", "SR"):
        raise ValueError("mode muss RN oder SR sein")
    K.check_p(p)
    rng = SplitMix64(seed)
    x = K.round_vec(C.START_LO + (C.START_HI - C.START_LO) * rng.uniform_array(lanes), p)
    marks = set(checkpoints(T)) if marks is None else set(marks)   # eigene Messzeiten: dieselbe Zufallsfolge, nur andere Auswahl der Zeilen
    rows = []
    if mode == "RN":
        def rnd(v):
            return K.round_vec(v, p)
    else:
        def rnd(v):
            return sr_vec(v, p, rng)
    for t in range(1, T + 1):
        y = rnd(1.0 - x)
        x = rnd(4.0 * x * y)
        if t in marks:
            out = ~((x >= 0.0) & (x <= 1.0))
            alive = x[(x != 0.0) & (x != 0.75) & ~out]
            rows.append({"t": t, "zero": int(np.sum(x == 0.0)), "fix34": int(np.sum(x == 0.75)), "outside": int(np.sum(out)), "alive": int(len(alive)),
                         "ks": ks_arcsine(alive) if len(alive) > 100 else None})
    return {"p": p, "mode": mode, "lanes": lanes, "T": T, "seed": seed, "rows": rows}
