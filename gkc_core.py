"""Kern: die logistische Abbildung x -> 4 x (1 - x) in einem Gleitkommaformat mit p Mantissenbits nachgebildet, Zyklensuche nach Brent, exakte Bahn mit Decimal.

Das Format hat p signifikante Binärstellen, Rundung zum Nächsten (Gleichstand auf gerade Mantisse) nach jeder Operation (1 - x und 4 x y einzeln), unbegrenzten
Exponenten, keine Subnormalen. Für p <= 26 ist das Produkt zweier p-Bit-Zahlen in Float64 exakt (2 p <= 52 Bit), so dass `1 - x` und `4 x y` in Float64 berechnet und
danach auf p Bit gerundet werden dürfen. p = 11 stimmt mit numpy Float16 und p = 24 mit numpy Float32 überein (tests/test_oracle_rundung.py), p = 53 ist Float64 selbst.

Zwei Umsetzungen derselben Rundung (sie prüfen sich gegenseitig): `round_p` rechnet mit frexp/ldexp, `round_vec` mit den Bits des Float64 (ganzzahlig, schnell für viele
Bahnen zugleich). Der Zufall steht in gkc_rng.py (SplitMix64)."""

import math
from decimal import Decimal, localcontext

import numpy as np

P_MIN = 2
P_MAX_EMULATION = 26   # größtes p, bei dem das Produkt zweier p-Bit-Zahlen in Float64 exakt bleibt
P_FLOAT64 = 53

np.seterr(all="ignore")


# ----------------------------------------------------------------------------------------------------------------------------------- Rundung
def check_p(p: int) -> int:
    """p muss in 2..26 (Nachbildung) oder 53 (Float64) liegen; sonst ValueError."""
    if p == P_FLOAT64:
        return p
    if not (P_MIN <= p <= P_MAX_EMULATION):
        raise ValueError(f"Nachbildung nur für p = {P_MIN} bis {P_MAX_EMULATION} (und Float64, p = {P_FLOAT64}); gewünscht: p = {p}")
    return p


def round_p(v: float, p: int) -> float:
    """Auf p signifikante Binärstellen runden (Gleichstand auf gerade Mantisse), Exponent unbegrenzt. Skalar, über frexp/ldexp."""
    if v == 0.0 or p >= P_FLOAT64 or not math.isfinite(v):
        return v
    m, e = math.frexp(v)                      # v = m 2^e mit 0,5 <= |m| < 1
    return math.ldexp(float(round(math.ldexp(m, p))), e - p)   # round: Gleichstand auf gerade (Python rundet halbe Werte zur geraden Ganzzahl)


def step_p(x: float, p: int) -> float:
    """Ein Schritt der logistischen Abbildung bei r = 4 im p-Bit-Format (Skalar)."""
    if p >= P_FLOAT64:
        return 4.0 * x * (1.0 - x)
    y = round_p(1.0 - x, p)
    return round_p(4.0 * x * y, p)


def round_vec(v: np.ndarray, p: int) -> np.ndarray:
    """Wie `round_p`, aber für ein Feld von Float64 und über deren Bits: Mantisse um 53 - p Stellen kürzen, Gleichstand auf gerade, der Übertrag läuft in den Exponenten."""
    if p >= P_FLOAT64:
        return v
    s = P_FLOAT64 - p
    bits = np.ascontiguousarray(v, dtype=np.float64).view(np.uint64)
    lsb = (bits >> np.uint64(s)) & np.uint64(1)
    out = (bits + np.uint64((1 << (s - 1)) - 1) + lsb) & ~np.uint64((1 << s) - 1)
    return out.view(np.float64)


def step_vec(x: np.ndarray, p: int) -> np.ndarray:
    """Ein Schritt für viele Bahnen zugleich."""
    if p >= P_FLOAT64:
        return 4.0 * x * (1.0 - x)
    y = round_vec(1.0 - x, p)
    return round_vec(4.0 * x * y, p)


def window_half_width(p: int) -> float:
    """Halbbreite 2^(-(p+3)/2) des Fensters um x = 1/2, in dem 4 x (1 - x) auf genau 1 rundet (danach 1 - 1 = 0, absorbierend); Formel, keine Messung."""
    return 2.0 ** (-(p + 3) / 2)


# ----------------------------------------------------------------------------------------------------------------------------------- Zyklen
def brent(p: int, x0: float, cap: int):
    """Zyklensuche nach Brent. Rückgabe (Länge lam, Einschwingzeit mu, kleinster Punkt des Zyklus) oder None, wenn nach `cap` Schritten kein Zyklus erkannt ist.

    lam ist die kleinste Periode (Brent liefert die kleinste), mu die Zahl der Schritte bis zum ersten Zyklenpunkt."""
    check_p(p)
    power = lam = 1
    tort = x0
    hare = step_p(x0, p)
    count = 1
    while tort != hare:
        if power == lam:
            tort = hare
            power *= 2
            lam = 0
        hare = step_p(hare, p)
        lam += 1
        count += 1
        if count > cap:
            return None
    tort = hare = x0
    for _ in range(lam):
        hare = step_p(hare, p)
    mu = 0
    while tort != hare:
        tort = step_p(tort, p)
        hare = step_p(hare, p)
        mu += 1
    low = tort
    y = tort
    for _ in range(lam):
        y = step_p(y, p)
        if y < low:
            low = y
    return lam, mu, float(low)


def _advance_each(x: np.ndarray, ks: np.ndarray, p: int, track_min: bool = False):
    """Jede Bahn i um ks[i] Schritte weiterrechnen (Bahnen mit kleinem ks scheiden früh aus, damit nichts verschwendet wird). Optional mitgeführtes Minimum aller Zwischenwerte."""
    n = len(x)
    if n == 0:
        return x.copy(), x.copy()
    order = np.argsort(-ks, kind="stable")
    xs = x[order].copy()
    kk = ks[order]
    mn = xs.copy()
    count = n
    for i in range(int(kk[0])):
        while count > 0 and kk[count - 1] <= i:
            count -= 1
        xs[:count] = step_vec(xs[:count], p)
        if track_min:
            mn[:count] = np.minimum(mn[:count], xs[:count])
    out = np.empty_like(xs)
    out[order] = xs
    low = np.empty_like(mn)
    low[order] = mn
    return out, low


def brent_lanes(x0: np.ndarray, p: int, cap: int) -> dict:
    """Brent für viele Startwerte zugleich (alle Bahnen laufen im Gleichschritt, fertige scheiden aus).

    Rückgabe: Felder lam, mu, low (kleinster Zyklenpunkt) und ok (False: kein Zyklus innerhalb von `cap` Schritten; dann lam = mu = 0, low = nan).
    Dasselbe Ergebnis wie `brent` je Startwert (tests/test_oracle_zyklen.py)."""
    check_p(p)
    x0 = np.asarray(x0, dtype=np.float64)
    n = len(x0)
    lam = np.zeros(n, dtype=np.int64)
    ok = np.zeros(n, dtype=bool)
    idx = np.arange(n)
    tort = x0.copy()
    hare = step_vec(x0, p)
    power = np.ones(n, dtype=np.int64)
    run = np.ones(n, dtype=np.int64)
    t = 1
    while len(idx) and t <= cap:
        eq = tort == hare
        if eq.any():
            lam[idx[eq]] = run[eq]
            ok[idx[eq]] = True
            keep = ~eq
            idx, tort, hare, power, run = idx[keep], tort[keep], hare[keep], power[keep], run[keep]
            if not len(idx):
                break
        reset = power == run
        tort = np.where(reset, hare, tort)
        power = np.where(reset, power * 2, power)
        run = np.where(reset, 0, run)
        hare = step_vec(hare, p)
        run += 1
        t += 1
    mu = np.zeros(n, dtype=np.int64)
    low = np.full(n, np.nan)
    sel = np.nonzero(ok)[0]
    if len(sel):
        start = x0[sel]
        ahead, _ = _advance_each(start, lam[sel], p)           # Hase: lam Schritte voraus
        tort2 = start.copy()
        m = np.zeros(len(sel), dtype=np.int64)
        live = np.nonzero(tort2 != ahead)[0]
        while len(live):
            tort2[live] = step_vec(tort2[live], p)
            ahead[live] = step_vec(ahead[live], p)
            m[live] += 1
            live = live[tort2[live] != ahead[live]]
        mu[sel] = m
        _, mins = _advance_each(tort2, lam[sel], p, track_min=True)
        low[sel] = mins
    return {"lam": lam, "mu": mu, "low": low, "ok": ok}


def end_states(lanes: dict) -> dict:
    """Fasst die Ergebnisse von `brent_lanes` zusammen: Nullpunkt, fester Punkt 3/4, Zyklen (Länge, kleinster Punkt) mit Zahl der Starts."""
    ok, lam, low = lanes["ok"], lanes["lam"], lanes["low"]
    n = len(ok)
    zero = int(np.sum(ok & (lam == 1) & (low == 0.0)))
    fix34 = int(np.sum(ok & (lam == 1) & (low == 0.75)))
    in_cycle = ok & (lam > 1)
    groups: dict = {}
    for L, m, mu in zip(lam[in_cycle], low[in_cycle], lanes["mu"][in_cycle]):
        groups.setdefault((int(L), float(m)), []).append(int(mu))
    cycles = sorted(
        ({"lam": L, "low": m, "starts": len(mus), "mu_median": float(np.median(mus))} for (L, m), mus in groups.items()),
        key=lambda c: (-c["starts"], c["lam"]),
    )
    other_fixed = int(np.sum(ok & (lam == 1))) - zero - fix34
    return {"n": n, "zero": zero, "fix34": fix34, "other_fixed": other_fixed, "cycles": cycles, "n_cycle": int(in_cycle.sum()),
            "over_cap": int(np.sum(~ok)), "mu_median_cycle": float(np.median(lanes["mu"][in_cycle])) if in_cycle.any() else float("nan"),
            "mu_median_zero": float(np.median(lanes["mu"][ok & (lam == 1) & (low == 0.0)])) if zero else float("nan")}


# ----------------------------------------------------------------------------------------------------------------------------------- Startwerte
def random_starts(n: int, p: int, rng, lo: float = 0.02, hi: float = 0.98) -> np.ndarray:
    """n Startwerte gleichverteilt in (lo, hi), auf das p-Bit-Format gerundet; `rng` ist ein SplitMix64."""
    return round_vec(lo + (hi - lo) * rng.uniform_array(n), p)


# ----------------------------------------------------------------------------------------------------------------------------------- exakte Bahn
def float_orbit(x0: float, n: int, p: int) -> list[float]:
    """x_0 ... x_n der Rechnerbahn im p-Bit-Format; x_0 wird zuerst auf das Format gerundet."""
    x = round_p(float(x0), p)
    out = [x]
    for _ in range(n):
        x = step_p(x, p)
        out.append(x)
    return out


def exact_orbit(x0: float, n: int, digits: int = 120) -> list[Decimal]:
    """x_0 ... x_n der Abbildung mit `digits` Dezimalstellen, Startwert exakt der Float64-Wert x0. Fehler je Schritt 10^-digits, er wächst wie 2^k:
    bis k = 3,3 (digits - 17) Schritte bleiben mindestens 17 Stellen sicher."""
    with localcontext() as ctx:
        ctx.prec = digits
        x = Decimal(float(x0))
        out = [x]
        for _ in range(n):
            x = 4 * x * (1 - x)
            out.append(x)
    return out


def horizon(x0: float, p: int, threshold: float = 0.1, max_steps: int = 300, digits: int = 120):
    """Erster Schritt n >= 1, in dem |Rechnerbahn - exakte Bahn| > threshold ist (beide ab demselben, auf das Format gerundeten Startwert); None, wenn das innerhalb
    von max_steps nicht eintritt. Gültig, solange max_steps höchstens 3,3 (digits - 17) ist."""
    if max_steps > 3.3 * (digits - 17):
        raise ValueError("zu wenige Stellen für diese Schrittzahl")
    xs = float_orbit(x0, max_steps, p)
    ex = exact_orbit(xs[0], max_steps, digits)
    lim = Decimal(threshold)
    for k in range(1, max_steps + 1):
        if abs(Decimal(xs[k]) - ex[k]) > lim:
            return k
    return None


# ----------------------------------------------------------------------------------------------------------------------------------- Verdopplungsabbildung
def doubling_steps(x0: float, factor: float = 2.0, cap: int = 1000) -> int | None:
    """Schritte bis zum ersten x = 0 der Abbildung x -> (factor x) mod 1 in Float64 oder None, wenn das innerhalb von cap Schritten nicht eintritt."""
    x = float(x0)
    for k in range(cap + 1):
        if x == 0.0:
            return k
        x = (factor * x) % 1.0
    return None


def doubling_steps_vec(x0: np.ndarray, factor: float = 2.0, cap: int = 1000) -> np.ndarray:
    """Wie `doubling_steps` für viele Startwerte; -1 bedeutet: nicht innerhalb von cap Schritten."""
    x = np.asarray(x0, dtype=np.float64).copy()
    steps = np.full(len(x), -1, dtype=np.int64)
    for k in range(cap + 1):
        hit = (x == 0.0) & (steps < 0)
        steps[hit] = k
        x = np.mod(factor * x, 1.0)
    return steps


def binary_digits_below_point(x: float) -> int:
    """Zahl der Binärstellen unter dem Komma einer Float64-Zahl x in [0, 1): so viele Schritte braucht die Verdopplungsabbildung bis 0."""
    if x == 0.0:
        return 0
    m, e = math.frexp(x)
    mant = int(m * (1 << 53))                      # x = mant 2^(e - 53)
    trailing = (mant & -mant).bit_length() - 1
    return -(e - 53 + trailing)


# ----------------------------------------------------------------------------------------------------------------------------------- Fenster um 1/2
def window_counts(dtype, p: int) -> dict:
    """Zahl der Gleitkommazahlen oberhalb (x >= 1/2, also mit 1/2 selbst) und streng unterhalb (x < 1/2) von 1/2, für die 4 x (1 - x) im Format `dtype` auf genau 1 rundet, und die Gesamtbreite.
    Gezählt wird bis zum Doppelten der Formel-Halbbreite (unterhalb von 1/2 ist 1 - x nur für gerade Vielfache des Abstands darstellbar, die Treffer liegen nicht lückenlos)."""
    four, one = dtype(4.0), dtype(1.0)
    half = np.float64(0.5)
    sp_up = float(dtype(2.0) ** dtype(-p))     # Abstand der Zahlen in [1/2, 1)
    sp_dn = sp_up / 2.0                        # Abstand der Zahlen in [1/4, 1/2)
    w = window_half_width(p)
    out = []
    for spacing, sign in ((sp_up, 1.0), (sp_dn, -1.0)):
        kmax = int(math.ceil(2.0 * w / spacing))
        cnt = 0
        for k0 in range(0, kmax, 1 << 22):
            ks = np.arange(max(k0, 0 if sign > 0 else 1), min(k0 + (1 << 22), kmax), dtype=np.float64)   # 1/2 selbst zählt nur oberhalb
            x = (half + sign * ks * spacing).astype(dtype)
            cnt += int(np.count_nonzero(four * x * (one - x) == one))
        out.append(cnt)
    width = out[0] * sp_up + out[1] * sp_dn
    return {"above": out[0], "below": out[1], "width": width, "prob_per_step": (2 / math.pi) * width, "formula_width": 2 * w,
            "formula_prob": 2 * (2 / math.pi) * w}
