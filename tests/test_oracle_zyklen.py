"""Orakel Zyklen (ORACLE-PLAYBOOK §2): Brent (skalar und für viele Bahnen zugleich) gegen Brute Force mit Wörterbuch für ALLE Startwerte kleiner Formate,
Zyklenmenge gegen die Aufzählung, Fenster um 1/2 gegen die Aufzählung aller Float16- und Float32-Zahlen, Nullpunkt-Anteil gegen die Aufzählung."""

import math

import numpy as np
import pytest

import gkc_core as K


def all_starts(p: int, lowest_exp: int = 12) -> np.ndarray:
    """Alle p-Bit-Zahlen in [2^-lowest_exp, 1): Mantissen 2^(p-1) .. 2^p - 1 mal 2^(e - p) für e = -lowest_exp+1 .. 0."""
    out = []
    for e in range(-lowest_exp + 1, 1):
        out.extend(m * 2.0 ** (e - p) for m in range(2 ** (p - 1), 2 ** p))
    return np.array(out)


def brute_force(p: int, x0: float):
    """Bahn im Wörterbuch verfolgen bis zur ersten Wiederholung: (Länge, Einschwingzeit, kleinster Zyklenpunkt)."""
    seen, x, i = {}, x0, 0
    while x not in seen:
        seen[x] = i
        x = K.step_p(x, p)
        i += 1
    mu = seen[x]
    lam = i - mu
    low, y = x, x
    for _ in range(lam):
        y = K.step_p(y, p)
        low = min(low, y)
    return lam, mu, low


@pytest.mark.parametrize("p", [4, 6, 8, 9, 10])
def test_brent_scalar_and_lanes_match_brute_force_for_every_start(p):
    starts = all_starts(p)
    lanes = K.brent_lanes(starts, p, 100_000)
    assert lanes["ok"].all()
    for i, x0 in enumerate(starts):
        expected = brute_force(p, float(x0))
        assert (int(lanes["lam"][i]), int(lanes["mu"][i]), float(lanes["low"][i])) == expected, (p, x0)
    for x0 in starts[:: max(1, len(starts) // 150)]:
        assert K.brent(p, float(x0), 100_000) == brute_force(p, float(x0))


def test_every_orbit_in_small_formats_ends_periodically_and_the_period_is_minimal():
    """Absolutaussage „jede Bahn endet in einem Zyklus“ (endliche Zustandsmenge) wird für p = 6 und p = 8 über alle Startwerte aufgezählt; die Periode ist minimal."""
    for p in (6, 8):
        for x0 in all_starts(p):
            lam, mu, low = brute_force(p, float(x0))
            y = low
            for d in range(1, lam):
                y = K.step_p(y, p)
                assert y != low, (p, x0, d)        # kein echter Teiler und keine kleinere Periode kehrt zurück
            assert K.step_p(y, p) == low           # nach lam Schritten ist die Bahn wieder da


def test_end_states_counts_match_enumeration():
    p = 8
    starts = all_starts(p)
    es = K.end_states(K.brent_lanes(starts, p, 100_000))
    ref = [brute_force(p, float(x)) for x in starts]
    assert es["n"] == len(starts)
    assert es["zero"] == sum(1 for lam, _, low in ref if lam == 1 and low == 0.0)
    assert es["fix34"] == sum(1 for lam, _, low in ref if lam == 1 and low == 0.75)
    assert es["n_cycle"] == sum(1 for lam, _, _ in ref if lam > 1)
    assert sum(c["starts"] for c in es["cycles"]) == es["n_cycle"]
    assert {(c["lam"], c["low"]) for c in es["cycles"]} == {(lam, low) for lam, _, low in ref if lam > 1}


def test_lanes_are_independent_of_each_other_and_of_their_order():
    """Gleichschritt-Rechnung: das Ergebnis einer Bahn hängt nicht von den anderen Bahnen und nicht von der Reihenfolge ab."""
    p = 12
    starts = all_starts(p, 3)[::5]
    full = K.brent_lanes(starts, p, 100_000)
    perm = np.random.RandomState(0).permutation(len(starts))
    shuffled = K.brent_lanes(starts[perm], p, 100_000)
    for key in ("lam", "mu", "low"):
        assert np.array_equal(shuffled[key], full[key][perm], equal_nan=True), key
    single = K.brent_lanes(starts[17:18], p, 100_000)
    assert all(single[k][0] == full[k][17] for k in ("lam", "mu", "low"))


@pytest.mark.parametrize("dt, p, above, below", [(np.float16, 11, 17, 29), (np.float32, 24, 1449, 2702)])
def test_window_counts_match_enumeration_of_all_numbers_of_the_type(dt, p, above, below):
    """Alle Zahlen des Typs in [1/4, 1] aufzählen (über die Bits) und zählen, für welche 4x(1-x) genau 1 ergibt; die Formel-Halbbreite 2^(-(p+3)/2) umfasst das Fenster."""
    if dt is np.float16:
        bits = np.arange(np.float16(0.25).view(np.uint16), np.float16(1.0).view(np.uint16) + 1, dtype=np.uint16)
        x = bits.view(np.float16)
    else:
        lo, hi = np.float32(0.25).view(np.uint32), np.float32(0.75).view(np.uint32)
        x = np.arange(lo, hi + 1, dtype=np.uint32).view(np.float32)
    hit = x[(dt(4.0) * x * (dt(1.0) - x)) == dt(1.0)].astype(np.float64)
    assert len(hit) == above + below
    assert np.sum(hit >= 0.5) == above and np.sum(hit < 0.5) == below
    w = K.window_half_width(p)
    assert np.all(np.abs(hit - 0.5) <= 2 * w)
    counts = K.window_counts(dt, p)
    assert counts["above"] == above and counts["below"] == below
    assert counts["width"] == pytest.approx(2 * w, rel=0.1)
    assert counts["prob_per_step"] == pytest.approx(counts["formula_prob"], rel=0.1)


def test_float16_window_width_is_the_count_times_the_spacing_and_close_to_the_formula():
    """Gesamtbreite = 17 Zahlen im Abstand 2^-11 (oberhalb von 1/2, mit 1/2) plus 29 im Abstand 2^-12 (streng unterhalb); die Formel 2·2^-7 = 1,5625e-2 liegt 1,6 % darüber."""
    c = K.window_counts(np.float16, 11)
    assert c["width"] == 17 * 2.0 ** -11 + 29 * 2.0 ** -12
    assert c["width"] == pytest.approx(c["formula_width"], rel=0.02) and c["formula_width"] == 2 * 2.0 ** -7
    assert c["prob_per_step"] == pytest.approx((2 / math.pi) * c["width"])
