"""Rechnet die schweren Messreihen der Demo vor und friert sie als JSON ein (in der App und in der README als „vorgerechnet“ gekennzeichnet).

    python tools/vorrechnen.py float64 [--prozesse 2]     Float64: Zyklen und Nullpunkt-Anteil von 240 Startwerten, Fenster um 1/2 (rund 10 bis 30 Minuten)
    python tools/vorrechnen.py formate                    Format-Labor p = 8 bis 26, je 2000 Startwerte (rund 15 Sekunden)
    python tools/vorrechnen.py stochastisch               stochastisches Runden gegen Rundung zum Nächsten, p = 11, 16, 24 (rund 1 bis 2 Minuten)

Die Ergebnisse liegen neben den Modulen: gkc_vorgerechnet_float64.json, gkc_vorgerechnet_formate.json, gkc_vorgerechnet_stochastisch.json. Jede Datei nennt ihre
Zufalls-Seeds, Parameter und Laufzeit. Die Tests (tests/test_claims.py, tests/test_vorgerechnet.py) prüfen, dass kleine Teile sich bitgleich neu rechnen lassen
und dass jede Zahl der README aus diesen Dateien stammt. Rechenlast: nur Python-Skalare bzw. numpy, kein weiteres Paket."""

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gkc_constants as C  # noqa: E402
import gkc_core as K  # noqa: E402
from gkc_rng import SplitMix64  # noqa: E402


# ----------------------------------------------------------------------------------------------------------------------------- Float64
def brent64(x0: float, cap: int):
    """Brent (Phasenlängen 1, 2, 4, ...) mit Float64-Schritt in einer engen Schleife; (Länge, Schritte bis zur Erkennung) oder None."""
    x = x0
    power = 1
    n = 0
    while n < cap:
        tort = x
        for i in range(power):
            x = 4.0 * x * (1.0 - x)
            if x == tort:
                return i + 1, n + i + 1
        n += power
        power *= 2
    return None


def float64_chunk(args):
    seed, n_starts, cap = args
    rng = SplitMix64(seed)
    rows = []
    for _ in range(n_starts):
        x0 = 0.02 + 0.96 * rng.random()
        t0 = time.time()
        r = brent64(x0, cap)
        if r is None:
            rows.append({"x0": x0, "ok": False})
            continue
        lam, steps = r
        hare = x0
        for _ in range(lam):
            hare = 4.0 * hare * (1.0 - hare)
        tort = x0
        mu = 0
        while tort != hare:
            tort = 4.0 * tort * (1.0 - tort)
            hare = 4.0 * hare * (1.0 - hare)
            mu += 1
        low = tort
        y = tort
        for _ in range(lam):
            y = 4.0 * y * (1.0 - y)
            if y < low:
                low = y
        rows.append({"x0": x0, "ok": True, "lam": lam, "mu": mu, "low": low, "returns": bool(y == tort), "seconds": round(time.time() - t0, 1)})
    return rows


def vorrechnen_float64(processes: int):
    t0 = time.time()
    chunks = [(C.FLOAT64_SEEDS[i], C.FLOAT64_STARTS_PER_SEED, C.FLOAT64_CAP) for i in range(len(C.FLOAT64_SEEDS))]
    with ProcessPoolExecutor(processes) as pool:
        parts = list(pool.map(float64_chunk, chunks))
    rows = [r for part in parts for r in part]
    win = K.window_counts(np.float64, 53)
    out = {
        "beschreibung": "Float64, r = 4: Endzustand von Startwerten gleichverteilt in (0,02; 0,98), Zyklensuche nach Brent; Fenster um 1/2, das auf 0 führt",
        "seeds": list(C.FLOAT64_SEEDS), "starts_je_seed": C.FLOAT64_STARTS_PER_SEED, "obergrenze_schritte": C.FLOAT64_CAP,
        "rechenzeit_sekunden": round(time.time() - t0), "prozesse": processes, "starts": rows,
        "fenster": {"oberhalb": win["above"], "unterhalb": win["below"], "breite": win["width"], "wahrscheinlichkeit_je_schritt": win["prob_per_step"]},
    }
    (ROOT / "gkc_vorgerechnet_float64.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Float64: {len(rows)} Starts in {out['rechenzeit_sekunden']} s -> gkc_vorgerechnet_float64.json")


# ----------------------------------------------------------------------------------------------------------------------------- Formate
def vorrechnen_formate():
    t0 = time.time()
    rows = []
    for p in C.FORMAT_PS:
        rng = SplitMix64(C.FORMAT_SEED_BASE + p)
        x0 = K.random_starts(C.FORMAT_STARTS, p, rng)
        es = K.end_states(K.brent_lanes(x0, p, C.FORMAT_CAP))
        rows.append({"p": p, **es})
    out = {"beschreibung": "Endzustände je Format p, r = 4, Startwerte gleichverteilt in (0,02; 0,98), auf p Bit gerundet, Brent mit Obergrenze",
           "starts": C.FORMAT_STARTS, "seed_basis": C.FORMAT_SEED_BASE, "obergrenze_schritte": C.FORMAT_CAP, "rechenzeit_sekunden": round(time.time() - t0), "formate": rows}
    (ROOT / "gkc_vorgerechnet_formate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Formate: {len(rows)} Formate in {out['rechenzeit_sekunden']} s -> gkc_vorgerechnet_formate.json")


# ----------------------------------------------------------------------------------------------------------------------------- stochastisch
def vorrechnen_stochastisch():
    import gkc_algorithm as A
    t0 = time.time()
    rows = []
    for p, T in C.SR_RUNS:
        for mode in ("RN", "SR"):
            rows.append(A.rounding_run(p, mode, C.SR_LANES, T, C.SR_SEED_BASE + p))
    out = {"beschreibung": "Rundung zum Nächsten (RN) gegen stochastisches Runden (SR), jede Operation 1 - x und 4 x y einzeln gerundet",
           "bahnen": C.SR_LANES, "seed_basis": C.SR_SEED_BASE, "rechenzeit_sekunden": round(time.time() - t0), "laeufe": rows}
    (ROOT / "gkc_vorgerechnet_stochastisch.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"Stochastisch: {len(rows)} Läufe in {out['rechenzeit_sekunden']} s -> gkc_vorgerechnet_stochastisch.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("was", choices=["float64", "formate", "stochastisch"])
    ap.add_argument("--prozesse", type=int, default=2)
    a = ap.parse_args()
    if a.was == "float64":
        vorrechnen_float64(a.prozesse)
    elif a.was == "formate":
        vorrechnen_formate()
    else:
        vorrechnen_stochastisch()
