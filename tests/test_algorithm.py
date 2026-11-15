"""Einheiten des Kerns gegen Handrechnung (Handbeispiel des Plans, DEMO-PLAYBOOK §1b): jede Zahl steht hier als Rechnung, nicht als abgeschriebenes Ergebnis."""

import math
from fractions import Fraction

import pytest

import gkc_algorithm as A
import gkc_core as K


def test_doubling_13_16_brings_zero_after_4_steps():
    """13/16 = 0,1101 binär: 13/16 -> 5/8 -> 1/4 -> 1/2 -> 0, also 4 Schritte (von Hand mit Brüchen)."""
    x, seq = Fraction(13, 16), []
    while x != 0:
        x = (2 * x) % 1
        seq.append(x)
    assert seq == [Fraction(5, 8), Fraction(1, 4), Fraction(1, 2), Fraction(0)]
    assert K.doubling_steps(13 / 16) == 4 == K.binary_digits_below_point(13 / 16)


@pytest.mark.parametrize("x0, steps", [(0.1, 55), (0.3, 54), (0.7, 52)])
def test_doubling_needs_as_many_steps_as_the_last_binary_digit_lies_below_the_point(x0, steps):
    """Handbeispiel: 0,1 = m/2^55 mit ungeradem m (55 Schritte), 0,3 (54), 0,7 (52); allgemeine Startwerte brauchen mehr als 53, nicht „höchstens 53“."""
    assert K.doubling_steps(x0) == steps == K.binary_digits_below_point(x0)
    m, e = math.frexp(x0)
    mant = int(m * 2 ** 53)
    assert Fraction(x0) == Fraction(mant, 2 ** (53 - e)) and Fraction(x0).denominator == 2 ** steps


def test_dreibit_orbits_by_hand(dreibit):
    """5/8: 1 - 5/8 = 3/8, 4·5/8·3/8 = 15/16 (Gleichstand 7/8 | 1, gerade Mantisse: 1), dann 0. 7/8 -> 7/16 -> 7/8 (Zweierzyklus). 3/4 ist fest."""
    assert K.step_p(5 / 8, dreibit) == 1.0 and K.step_p(1.0, dreibit) == 0.0
    assert K.step_p(7 / 8, dreibit) == 7 / 16 and K.step_p(7 / 16, dreibit) == 7 / 8
    assert K.step_p(3 / 4, dreibit) == 3 / 4
    assert K.float_orbit(5 / 8, 3, dreibit) == [0.625, 1.0, 0.0, 0.0]


def test_dreibit_31_start_values_end_17_8_6(dreibit):
    """Von den 31 Startwerten k/32 (auf 3 Bit gerundet) enden 17 im Nullpunkt, 8 in 3/4 und 6 im Zweierzyklus (Zählung mit exakten Brüchen, Handbeispiel)."""
    assert A.dreibit_table() == {"Nullpunkt": 17, "fester Punkt 3/4": 8, "Zweierzyklus (7/8, 7/16)": 6}
    assert K.brent(dreibit, 7 / 8, 100) == (2, 0, 7 / 16)


def test_float64_zero_window_around_one_half():
    """x = 1/2 + 2^-30: exakt 4x(1-x) = 1 - 2^-58, die Hälfte des Abstands 2^-54 zur Zahl unter 1 ist größer, also rundet der Rechner auf 1,0 und dann auf 0,0.
    Bei 1/2 + 2^-27 ist 4d² = 2^-52 > 2^-54: das Ergebnis 1 - 2^-52 bleibt kleiner als 1."""
    x = 0.5 + 2.0 ** -30
    assert 4.0 * x * (1.0 - x) == 1.0 and 4.0 * 1.0 * (1.0 - 1.0) == 0.0
    y = 0.5 + 2.0 ** -27
    assert 4.0 * y * (1.0 - y) == 1.0 - 2.0 ** -52 < 1.0


def test_float64_window_boundary_is_2_pow_25_steps_above_one_half():
    """Oberhalb von 1/2 ist x = 1/2 + k·2^-53 und 4x(1-x) = 1 - 4k²·2^-106 genau dann 1, wenn 4k² ≤ 2^-54/2^-106, also k ≤ 2^25 (33 554 433 Zahlen mit k = 0)."""
    k = 1 << 25
    x_in, x_out = 0.5 + k * 2.0 ** -53, 0.5 + (k + 1) * 2.0 ** -53
    assert 4.0 * x_in * (1.0 - x_in) == 1.0
    assert 4.0 * x_out * (1.0 - x_out) < 1.0


def test_window_half_widths():
    """Halbbreite 2^(-(p+3)/2): p = 53: 2^-28 = 3,73e-9; p = 24: 2^-13,5 = 8,63e-5; p = 11: 2^-7 = 7,81e-3."""
    assert K.window_half_width(53) == pytest.approx(3.7253e-9, rel=1e-4)
    assert K.window_half_width(24) == pytest.approx(8.6316e-5, rel=1e-4)
    assert K.window_half_width(11) == 2.0 ** -7 == pytest.approx(7.8125e-3)


def test_exact_orbit_with_decimal_first_steps():
    """x0 = 0,3 (als Float64-Wert): 4·x0·(1-x0) von Hand mit Brüchen, dann der Vergleich mit Decimal."""
    x0 = Fraction(0.3)
    ex = K.exact_orbit(0.3, 3, 120)
    f = x0
    for k in range(1, 4):
        f = 4 * f * (1 - f)
        assert abs(Fraction(ex[k]) - f) < Fraction(1, 10 ** 100), k


def test_float64_distance_grows_about_factor_two_per_step_and_horizon_is_52_for_0_3():
    """Handbeispiel: x0 = 0,3, erster Schritt mit Abstand über 0,1: Schritt 52 (Erwartung log2(0,1/2^-53) = 49,7); der Abstand wächst im Mittel um 2 je Schritt (ln 2)."""
    d = A.orbit_against_exact(0.3, 53)
    assert d["horizon"] == 52
    assert d["expected"] == pytest.approx(math.log2(0.1 * 2 ** 53)) and d["expected"] == pytest.approx(49.68, abs=0.01)
    assert 1e-18 < d["dist"][1] < 1e-16                       # rund 1,3e-17 nach einem Schritt
    assert 1e-8 < d["dist"][33] < 1e-6 and 1e-5 < d["dist"][40] < 1e-3   # 1,3e-7 bzw. 3,3e-5 im Plan: nur als Größenordnung, der Abstand schwankt je Schritt um Faktoren
    assert (d["dist"][40] / d["dist"][1]) ** (1 / 39) == pytest.approx(2.0, rel=0.35)


def test_float64_cycle_of_the_most_frequent_end_state_by_hand():
    """x* = 2,99493763122658e-12: nach 5 638 349 Schritten wieder x*, und f(x*) != x*; 5 638 349 hat keinen Teiler zwischen 2 und der Wurzel (Primzahl), die Periode ist also genau so lang."""
    lam = 5_638_349
    assert not [d for d in range(2, math.isqrt(lam) + 1) if lam % d == 0]
    x = xm = 2.99493763122658e-12
    assert 4.0 * xm * (1.0 - xm) != xm
    for _ in range(lam):
        x = 4.0 * x * (1.0 - x)
    assert x == xm


def test_brent_on_a_tiny_known_cycle_returns_length_transient_and_lowest_point(dreibit):
    """Dreibit: Start 5/8 -> 1 -> 0 -> 0: Einschwingzeit 2, Zyklus der Länge 1 im Punkt 0."""
    assert K.brent(dreibit, 5 / 8, 100) == (1, 2, 0.0)
    assert K.brent(dreibit, 3 / 4, 100) == (1, 0, 0.75)


def test_brent_reports_when_the_cap_is_reached():
    assert K.brent(24, 0.2997, 50) is None
    lanes = K.brent_lanes([0.2997], 24, 50)
    assert not lanes["ok"][0] and lanes["lam"][0] == 0


def test_p_outside_the_emulation_is_refused():
    for p in (1, 27, 40):
        with pytest.raises(ValueError):
            K.check_p(p)
        with pytest.raises(ValueError):
            K.brent(p, 0.3, 10)
    assert K.check_p(53) == 53 and K.check_p(2) == 2 and K.check_p(26) == 26
