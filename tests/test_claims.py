"""Jede Zahl der README (Abschnitt „Befunde“) wird hier nachgerechnet, mit den Zufalls-Seeds, die dort stehen (Zufalls-Seed der App 2025; Horizont: Zufalls-Seed 11).

Die Rechnung ist ganzzahlig bzw. IEEE-Arithmetik und deshalb auf jeder Plattform dieselbe; Zählungen stehen exakt, Kennzahlen aus Bibliotheksfunktionen (sin, polyfit) als Band.
Nicht in diesem Test (Messung der README, Laufzeit 15 Minuten): die Float64-Reihe selbst. Hier wird ihre eingefrorene Datei gelesen und stichprobenweise neu gerechnet
(tests/test_vorgerechnet.py)."""

import numpy as np
import pytest

import gkc_algorithm as A
import gkc_constants as C
import gkc_core as K
import gkc_evaluation as ev
import gkc_frozen as FZ

SEED = C.DEFAULT_SEED


def test_horizon_float64_mean_53_1_over_40_starts():
    """Zufalls-Seed 11, 40 Startwerte in (0,02; 0,98): erster Schritt mit Abstand über 0,1 im Mittel 53,1, kleinster 49, größter 58; die Erwartung 49,7 liegt darunter."""
    h = A.horizon_sample(53, 40, 11)
    assert None not in h and len(h) == 40
    assert round(float(np.mean(h)), 1) == 53.1 and min(h) == 49 and max(h) == 58
    assert float(np.mean(h)) > np.log2(0.1 * 2 ** 53)


@pytest.mark.parametrize("n, lo_o, hi_o, lo_s, hi_s", [(10_000, 3e-3, 4.5e-3, 6e-3, 9e-3), (1_000_000, 8e-4, 9.5e-4, 1.0e-3, 1.4e-3)])
def test_statistics_of_the_float64_orbit_kolmogorov_distance(n, lo_o, hi_o, lo_s, hi_s):
    """x0 = 0,2997, Kolmogorov-Abstand der Bahn: 3,7·10⁻³ (10⁴ Schritte) und 8,8·10⁻⁴ (10⁶); exakte Stichprobe gleicher Größe 7,3·10⁻³ bzw. 1,2·10⁻³; beide unter 2/√N."""
    s = A.orbit_statistics(C.X0_STATISTIK, n)
    assert lo_o <= s["ks_orbit"] <= hi_o and lo_s <= s["ks_sample"] <= hi_s
    assert s["zero_steps"] == 0 and s["ks_orbit"] <= 2 * s["scale"] and s["ks_sample"] <= 2 * s["scale"]


def test_doubling_random_starts_2000():
    """Zufalls-Seed 2025, 2000 Startwerte: Vielfache von 2⁻⁵³ (wie random()) brechen alle nach höchstens 53 Schritten (Mittel 52,0) auf 0 zusammen; beliebige Float64-Zahlen
    0,02 + 0,96·u brauchen bis 58 Schritte (Mittel 52,9), also mehr als 53."""
    a = A.doubling_many(0, 2000, SEED, 2.0)
    assert a["collapsed"] == 2000 and a["max"] == 53 and round(a["mean"], 1) == 52.0
    b = A.doubling_many(1, 2000, SEED, 2.0)
    assert b["collapsed"] == 2000 and b["max"] == 58 and round(b["mean"], 1) == 52.9


def test_doubling_single_starts_13_16_and_0_1():
    assert A.doubling_single(13 / 16)["steps"] == 4 and A.doubling_single(0.1)["steps"] == 55


@pytest.mark.parametrize("factor", C.DOUBLING_FACTORS[1:])
def test_doubling_non_dyadic_factors_never_reach_zero(factor):
    """Faktoren 1,9999999999, 1,99999999999, 1,999999999999: drei Startwerte mit je 10⁶ Schritten, nie bei 0; 2000 Zufallsstarts in 400 Schritten: keiner."""
    long = A.doubling_long(factor)
    assert long["zero_hits"] == [0, 0, 0] and long["n_steps"] == 1_000_000
    assert A.doubling_many(0, 2000, SEED, factor)["collapsed"] == 0


def test_float16_and_float32_end_states_seed_2025():
    """Float16, 400 Starts: 119 auf 0 (29,8 %), 281 im Zyklus der Länge 40. Float32, 150 Starts: 36 auf 0 (24,0 %), Zyklen 4344 (91), 836 (20), 436 (3)."""
    e16 = A.format_lab(11, 400, SEED)
    assert (e16["zero"], e16["n_cycle"]) == (119, 281) and [(c["lam"], c["starts"]) for c in e16["cycles"]] == [(40, 281)]
    e32 = A.format_lab(24, 150, SEED)
    assert (e32["zero"], e32["n_cycle"]) == (36, 114) and [(c["lam"], c["starts"]) for c in e32["cycles"]] == [(4344, 91), (836, 20), (436, 3)]
    assert e16["fix34"] == e32["fix34"] == 0 and e16["over_cap"] == e32["over_cap"] == 0


def test_float16_and_float32_with_2000_starts():
    """2000 Starts: Float16 672 auf 0, Zyklus 40 (1326) und der feste Punkt 3/4 in 2; Float32 389 auf 0, Zyklen 4344 (1316), 836 (232), 436 (62), 143 (1)."""
    e16 = A.format_lab(11, 2000, SEED)
    assert (e16["zero"], e16["fix34"], e16["n_cycle"]) == (672, 2, 1326)
    e32 = A.format_lab(24, 2000, SEED)
    assert e32["zero"] == 389 and [(c["lam"], c["starts"]) for c in e32["cycles"]] == [(4344, 1316), (836, 232), (436, 62), (143, 1)]


@pytest.fixture(scope="module")
def table():
    rows = A.format_table(2000, SEED)
    return rows, A.root_law(rows), A.zero_share(rows)


def test_zero_share_over_the_19_formats(table):
    """Anteil auf 0 über p = 8 bis 26 (je 2000 Starts): kleinster 2,55 % (p = 19, 51 von 2000), größter 98,7 % (p = 9), Mittel 35,4 %; in keinem Format null, in 16 von 19 mindestens 5 %."""
    rows, _, share = table
    assert [r["zero"] for r in rows][11] == 51 and rows[11]["p"] == 19
    assert share["min"] == 51 / 2000 and round(100 * share["max"], 1) == 98.7 and round(100 * share["mean"], 1) == 35.4
    assert share["n_zero"] == 0 and share["n_ge_005"] == 16 and share["n_formats"] == 19
    assert all(r["over_cap"] == 0 for r in rows)


def test_root_law_slopes_and_extension(table):
    """Steigung von log₂ gegen p: geometrisches Mittel 0,44 ± 0,06, längster Zyklus 0,52 ± 0,05, häufigster 0,45 ± 0,07, Einschwingzeit 0,53 ± 0,04; Fortsetzung nach p = 53:
    6,2·10⁶ (geometrisches Mittel), 1,1·10⁷ (häufigster), 7,9·10⁷ (längster)."""
    _, law, _ = table
    for key, slope, se in (("gmean", 0.44, 0.06), ("longest", 0.52, 0.05), ("common", 0.45, 0.07), ("mu_median", 0.53, 0.04)):
        fit = law[key + "_fit"]
        assert round(fit["slope"], 2) == slope and round(fit["se"], 2) == se, key
    assert law["gmean_fit"]["at53"] == pytest.approx(6.2e6, rel=0.02)
    assert law["common_fit"]["at53"] == pytest.approx(1.1e7, rel=0.03)
    assert law["longest_fit"]["at53"] == pytest.approx(7.9e7, rel=0.02)


def test_the_four_cycles_of_float32_equal_the_vormessung_cycles(table):
    """Die Zyklen 4344, 836, 436 sind Eigenschaften der Abbildung, nicht des Zufalls: sie treten bei 300 Starts in jedem der Zufalls-Seeds 1 bis 5 auf (jeder Seed einzeln geprüft)."""
    for s in range(1, 6):
        seen = {c["lam"] for c in A.format_lab(24, 300, s)["cycles"]}
        assert {4344, 836, 436} <= seen, s                                  # jeder Seed einzeln, nicht nur die Vereinigung


def test_float64_series_numbers():
    """Float64, 240 Starts (Datei, Neurechnung in tests/test_vorgerechnet.py): 31 auf 0 (12,9 %), 209 in Zyklen; Zyklen 5 638 349 (186 Starts), 14 632 801 (12), 10 210 156 (5),
    2 625 633 (4), 2 441 806 (2); Einschwingzeit der Zyklen-Starts im Median 5,4·10⁷, bis 0 im Median 9,3·10⁶; geometrisches Mittel der Zykluslänge 5,9·10⁶."""
    d = FZ.load_float64()
    if d is None:
        pytest.skip("Datei fehlt")
    es = FZ.float64_summary(d)
    assert (es["n"], es["zero"], es["n_cycle"], es["over_cap"], es["fix34"]) == (240, 31, 209, 0, 0)
    assert [(c["lam"], c["starts"]) for c in es["cycles"]] == [(5638349, 186), (14632801, 12), (10210156, 5), (2625633, 4), (2441806, 2)]
    assert es["mu_median_cycle"] == pytest.approx(5.4e7, rel=0.01) and es["mu_median_zero"] == pytest.approx(9.3e6, rel=0.01)
    assert es["gmean_len"] == pytest.approx(5.9e6, rel=0.01)
    assert es["cycles"][0]["low"] == 2.99493763122658e-12


def test_window_probability_per_step_float16_float32_float64():
    """Fenster um 1/2 (Wahrscheinlichkeit je Schritt bei Arkussinus-Dichte): Float16 9,8·10⁻³, Float32 1,06·10⁻⁴, Float64 4,58·10⁻⁹ (Formel 4,74·10⁻⁹)."""
    assert K.window_counts(np.float16, 11)["prob_per_step"] == pytest.approx(9.8e-3, rel=0.01)
    assert K.window_counts(np.float32, 24)["prob_per_step"] == pytest.approx(1.06e-4, rel=0.01)
    d = FZ.load_float64()
    if d is not None:
        assert d["fenster"]["wahrscheinlichkeit_je_schritt"] == pytest.approx(4.58e-9, rel=0.01)
        assert d["fenster"]["unterhalb"] + d["fenster"]["oberhalb"] == 33_554_433 + 62_613_422


def test_stochastic_rounding_numbers():
    """p = 24, 4000 Bahnen, 10⁵ Schritte: Rundung zum Nächsten 700 auf 0 (17,5 %), 3300 übrig; stochastisch 3794 auf 0 (94,9 %), 206 außerhalb [0, 1] (5,2 %), keine übrig (bei anderen Zufalls-Seeds bis 1 von 4000).
    p = 16 nach 5·10⁴ Schritten: RN 669 auf 0; SR 3656 auf 0 und 334 außerhalb. p = 11 nach 2·10⁴ Schritten: RN 1361 auf 0; SR 3886 auf 0, 105 außerhalb, 9 im festen Punkt 3/4."""
    d = FZ.load_sr()
    if d is None:
        pytest.skip("Datei fehlt")
    last = {(r["p"], r["mode"]): r["rows"][-1] for r in d["laeufe"]}
    assert (last[(24, "RN")]["zero"], last[(24, "RN")]["alive"], last[(24, "RN")]["outside"]) == (700, 3300, 0)
    assert (last[(24, "SR")]["zero"], last[(24, "SR")]["outside"], last[(24, "SR")]["alive"]) == (3794, 206, 0)
    assert (last[(16, "RN")]["zero"], last[(16, "SR")]["zero"], last[(16, "SR")]["outside"]) == (669, 3656, 334)
    assert (last[(11, "RN")]["zero"], last[(11, "SR")]["zero"], last[(11, "SR")]["outside"], last[(11, "SR")]["fix34"]) == (1361, 3886, 105, 9)


def test_stochastic_rounding_leaves_no_survivor_while_nearest_keeps_a_share():
    """Zählung über die drei Formate: bei stochastischem Runden ist am Ende keine Bahn mehr übrig (0 von 4000), bei Rundung zum Nächsten bleiben 2636, 3331 und 3300 übrig."""
    d = FZ.load_sr()
    if d is None:
        pytest.skip("Datei fehlt")
    last = {(r["p"], r["mode"]): r["rows"][-1] for r in d["laeufe"]}
    assert [last[(p, "SR")]["alive"] for p in (11, 16, 24)] == [0, 0, 0]
    assert [last[(p, "RN")]["alive"] for p in (11, 16, 24)] == [2636, 3331, 3300]


def test_alive_stochastic_orbits_have_the_right_distribution_at_p24():
    """Solange eine stochastisch gerundete Bahn lebt (p = 24, t = 1425, 3485 Überlebende), liegt ihr Kolmogorov-Abstand zur Arkussinus-Verteilung unter 2/√N."""
    d = FZ.load_sr()
    if d is None:
        pytest.skip("Datei fehlt")
    run = next(r for r in d["laeufe"] if r["p"] == 24 and r["mode"] == "SR")
    row = next(r for r in run["rows"] if r["t"] == 1425)
    assert row["alive"] == 3485 and row["ks"] is not None and row["ks"] <= 2 / np.sqrt(row["alive"])


def test_every_preset_gives_the_expected_verdict_and_no_preset_without_effect_reports_collapse():
    """Je Preset die erwartete Verdikt-Zeile: Preset „Float64 gegen exakt“ meldet Schritt 51 bis 54 für 0,2997, das Dreibit-Preset ein sehr frühes Abweichen, Verdopplung 13/16 nennt 4 Schritte,
    Float32 nennt 4344; ein nicht-dyadischer Faktor meldet nie einen Zusammenbruch."""
    d = A.orbit_against_exact(C.X0_BAHN, 53)
    assert d["horizon"] is not None and 45 <= d["horizon"] <= 60 and f"ab Schritt **{d['horizon']}**" in ev.verdict_horizon(d)[1]
    d3 = A.orbit_against_exact(0.875, 3)
    assert d3["horizon"] is not None and d3["horizon"] <= 5
    single = A.doubling_single(0.8125)
    kind, text = ev.verdict_doubling(A.doubling_many(0, 200, SEED, 2.0), 2.0, single, [])
    assert single["steps"] == 4 and "braucht 4 Schritte" in text
    assert "4344" in ev.verdict_lab(A.format_lab(24, 150, SEED))[1].replace(".", "")
    kind, text = ev.verdict_doubling(A.doubling_many(0, 200, SEED, 1.99999999999), 1.99999999999, A.doubling_single(0.8125, 1.99999999999), [A.doubling_long(1.99999999999)])
    assert kind == "success" and "bricht keiner" in text
