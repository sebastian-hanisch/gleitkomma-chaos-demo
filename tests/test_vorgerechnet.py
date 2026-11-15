"""Die vorgerechneten Messreihen (tools/vorrechnen.py) sind keine eingefrorenen Behauptungen: Struktur, Startwerte aus den Zufalls-Seeds, Stichproben der Zyklen und der
Nullpunkt-Starts werden neu gerechnet (nur die Teile, die in Sekunden gehen), die stochastische Reihe bitgleich im Anfang. Der Vollauf (rund 30 Minuten) steht nicht im Test."""

import numpy as np
import pytest

import gkc_algorithm as A
import gkc_constants as C
import gkc_frozen as FZ
from gkc_rng import SplitMix64

f64 = FZ.load_float64()
sr = FZ.load_sr()


@pytest.mark.skipif(f64 is None, reason="gkc_vorgerechnet_float64.json fehlt")
def test_float64_starts_are_the_seeded_draws_and_every_start_has_a_result():
    rows = f64["starts"]
    assert len(rows) == len(C.FLOAT64_SEEDS) * C.FLOAT64_STARTS_PER_SEED == 240
    assert f64["seeds"] == list(C.FLOAT64_SEEDS) and f64["obergrenze_schritte"] == C.FLOAT64_CAP
    expected = []
    for seed in C.FLOAT64_SEEDS:
        rng = SplitMix64(seed)
        expected += [0.02 + 0.96 * rng.random() for _ in range(C.FLOAT64_STARTS_PER_SEED)]
    assert [r["x0"] for r in rows] == expected
    assert all(r["ok"] for r in rows)


@pytest.mark.skipif(f64 is None, reason="gkc_vorgerechnet_float64.json fehlt")
def test_float64_cycles_return_after_lam_steps_and_are_not_shorter():
    """Je Zyklus der Messreihe: nach lam Schritten ist der kleinste Punkt wieder da, und kein Schritt davor (ein Punkt, der früher zurückkehrt, hätte eine kürzere Periode;
    lam ist hier für die längsten Zyklen eine Primzahl oder wurde durch den kleinsten Rückkehrschritt gefunden: die Bahn kehrt vor lam nicht zurück)."""
    es = FZ.float64_summary(f64)
    assert es["returns_all"]
    for c in es["cycles"]:
        x = c["low"]
        for i in range(1, c["lam"] + 1):
            x = 4.0 * x * (1.0 - x)
            if x == c["low"]:
                assert i == c["lam"], (c, i)
                break
        else:
            pytest.fail(f"Zyklus {c} kehrt nicht zurück")


@pytest.mark.skipif(f64 is None, reason="gkc_vorgerechnet_float64.json fehlt")
def test_float64_zero_starts_reach_zero_after_the_recorded_number_of_steps():
    es = FZ.float64_summary(f64)
    rows = [r for r in f64["starts"] if r["lam"] == 1 and r["low"] == 0.0]
    assert len(rows) == es["zero"] > 0
    quick = sorted(rows, key=lambda r: r["mu"])[:3]
    for r in quick:
        x = r["x0"]
        for _ in range(r["mu"] - 1):
            x = 4.0 * x * (1.0 - x)
        assert x != 0.0
        x = 4.0 * x * (1.0 - x)
        assert x == 0.0, r


@pytest.mark.skipif(f64 is None, reason="gkc_vorgerechnet_float64.json fehlt")
def test_float64_window_counts():
    win = f64["fenster"]
    assert win["oberhalb"] == (1 << 25) + 1                       # k = 0 .. 2^25 (Handrechnung in tests/test_algorithm.py)
    assert win["breite"] == pytest.approx(win["oberhalb"] * 2.0 ** -53 + win["unterhalb"] * 2.0 ** -54)
    assert win["breite"] == pytest.approx(7.2e-9, rel=0.01)


@pytest.mark.skipif(sr is None, reason="gkc_vorgerechnet_stochastisch.json fehlt")
def test_stochastic_series_reproduces_bitwise_at_the_early_times():
    """Dieselbe Zufallsfolge: ein kurzer Lauf mit denselben Messzeiten (bis 300 Schritte) gibt die Zeilen der Vorrechnung wieder."""
    for run in sr["laeufe"]:
        early = [r for r in run["rows"] if r["t"] <= 300]
        if not early:
            continue
        again = A.rounding_run(run["p"], run["mode"], run["lanes"], 300, run["seed"], marks=[r["t"] for r in early])
        assert len(again["rows"]) == len(early), (run["p"], run["mode"])
        for new, old in zip(again["rows"], early):
            # Zählungen und Zeiten bitgleich; die KS-Größe summiert je nach Plattform (Windows/Linux) in der letzten Stelle anders.
            assert {k: v for k, v in new.items() if k != "ks"} == {k: v for k, v in old.items() if k != "ks"}, (run["p"], run["mode"])
            if old["ks"] is None:
                assert new["ks"] is None
            else:
                assert new["ks"] == pytest.approx(old["ks"], rel=1e-12), (run["p"], run["mode"])


@pytest.mark.skipif(sr is None, reason="gkc_vorgerechnet_stochastisch.json fehlt")
def test_stochastic_series_structure():
    assert {(r["p"], r["mode"]) for r in sr["laeufe"]} == {(p, m) for p, _ in C.SR_RUNS for m in ("RN", "SR")}
    for run in sr["laeufe"]:
        assert run["rows"][-1]["t"] == dict(C.SR_RUNS)[run["p"]] and run["lanes"] == C.SR_LANES
        for row in run["rows"]:
            assert row["zero"] + row["fix34"] + row["outside"] + row["alive"] == run["lanes"]
        zeros = [row["zero"] for row in run["rows"]]
        assert zeros == sorted(zeros)
