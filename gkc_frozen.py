"""Vorgerechnete Messreihen (tools/vorrechnen.py): laden und zusammenfassen. In der App und in der README sind diese Zahlen als „vorgerechnet“ gekennzeichnet."""

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

import gkc_core as K

ROOT = Path(__file__).resolve().parent
FLOAT64_FILE = ROOT / "gkc_vorgerechnet_float64.json"
SR_FILE = ROOT / "gkc_vorgerechnet_stochastisch.json"


@lru_cache(maxsize=None)
def load_float64() -> dict | None:
    """Float64-Messreihe oder None, wenn die Datei fehlt (dann zeigt die App einen Hinweis statt eines Fehlers)."""
    try:
        return json.loads(FLOAT64_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@lru_cache(maxsize=None)
def load_sr() -> dict | None:
    try:
        return json.loads(SR_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def float64_summary(data: dict) -> dict:
    """Endzustände der Float64-Starts wie `gkc_core.end_states` (Nullpunkt, Zyklen mit Länge, kleinstem Punkt, Zahl der Starts, Einschwingzeit) plus Zeit bis zum Nullpunkt."""
    rows = data["starts"]
    lanes = {
        "ok": np.array([r["ok"] for r in rows]),
        "lam": np.array([r.get("lam", 0) for r in rows], dtype=np.int64),
        "mu": np.array([r.get("mu", 0) for r in rows], dtype=np.int64),
        "low": np.array([r.get("low", float("nan")) for r in rows]),
    }
    es = K.end_states(lanes)
    lens = np.array([c["lam"] for c in es["cycles"] for _ in range(c["starts"])], dtype=float)
    es["lens"] = lens
    es["gmean_len"] = float(np.exp(np.mean(np.log(lens)))) if len(lens) else float("nan")
    es["mu_max_cycle"] = float(lanes["mu"][lanes["ok"] & (lanes["lam"] > 1)].max()) if es["n_cycle"] else float("nan")
    zero = lanes["ok"] & (lanes["lam"] == 1) & (lanes["low"] == 0.0)
    es["zero_steps_min"] = float(lanes["mu"][zero].min()) if zero.any() else float("nan")
    es["zero_steps_max"] = float(lanes["mu"][zero].max()) if zero.any() else float("nan")
    es["returns_all"] = all(r.get("returns", True) for r in rows if r["ok"] and r["lam"] > 1)
    return es
