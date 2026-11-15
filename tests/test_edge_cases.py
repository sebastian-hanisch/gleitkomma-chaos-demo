"""Randfälle, an denen die Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): Startwerte 0, 1/2, 1, 3/4, p = 2, kleinste Zahl von Starts, Brent-Grenze."""

import numpy as np
import pytest

import gkc_algorithm as A
import gkc_core as K


@pytest.mark.parametrize("p", [2, 3, 11, 24, 26, 53])
def test_special_start_values_in_every_format(p):
    """0 ist fest (Lyapunov-Exponent −∞ in der Rechnung, Länge 1), 1/2 -> 1 -> 0 -> 0, 1 -> 0, 3/4 ist fest (4·¾·¼ = ¾ ist überall exakt darstellbar)."""
    assert K.brent(p, 0.0, 100) == (1, 0, 0.0)
    assert K.brent(p, 0.5, 100) == (1, 2, 0.0)
    assert K.brent(p, 1.0, 100) == (1, 1, 0.0)
    assert K.brent(p, 0.75, 100) == (1, 0, 0.75)
    lanes = K.brent_lanes([0.0, 0.5, 1.0, 0.75], p, 100)
    assert list(lanes["lam"]) == [1, 1, 1, 1] and list(lanes["mu"]) == [0, 2, 1, 0] and list(lanes["low"]) == [0.0, 0.0, 0.0, 0.75]


def test_format_with_two_bits_runs():
    """p = 2: in [1/2, 1) nur 1/2 und 3/4; jede Bahn endet in 0 oder 3/4."""
    es = A.format_lab(2, 50, 1)
    assert es["zero"] + es["fix34"] == 50 and not es["cycles"]


def test_tiny_start_needs_many_steps_but_ends_somewhere():
    """Ein Startwert nahe 0 wächst erst um den Faktor 4 je Schritt (4x(1-x) ≈ 4x): 1e-9 braucht rund 15 Schritte bis in die Größenordnung 1."""
    lam, mu, low = K.brent(24, K.round_p(1e-9, 24), 1_000_000)
    assert lam >= 1 and mu >= 15
    orbit = K.float_orbit(1e-9, 20, 24)
    assert orbit[0] < 1e-8 and max(orbit) > 0.1


def test_smallest_numbers_of_starts():
    for n in (1, 2):
        es = A.format_lab(11, n, 7)
        assert es["n"] == n and es["zero"] + es["fix34"] + es["n_cycle"] + es["over_cap"] == n
    empty = K.end_states(K.brent_lanes(np.empty(0), 11, 100))
    assert empty["n"] == 0 and empty["cycles"] == []


def test_cap_reached_is_reported_not_hidden():
    es = A.format_lab(24, 20, 3, cap=30)
    assert es["over_cap"] > 0
    assert es["zero"] + es["fix34"] + es["n_cycle"] + es["over_cap"] == 20


def test_doubling_edge_cases():
    assert K.doubling_steps(0.0) == 0
    assert K.doubling_steps(1.0) == 1                         # 2·1 mod 1 = 0
    assert K.doubling_steps(1 / 3, 2.0, 1000) == 54 == K.binary_digits_below_point(1 / 3)   # der Float64-Wert von 1/3 ist m/2^54 mit ungeradem m
    assert K.binary_digits_below_point(0.0) == 0
    assert list(K.doubling_steps_vec(np.array([0.0, 0.5, 0.8125]), 2.0, 10)) == [0, 1, 4]
    assert K.doubling_steps_vec(np.array([0.3]), 2.0, 10)[0] == -1   # 54 Schritte nötig, Grenze 10


def test_horizon_guard_and_none():
    with pytest.raises(ValueError):
        K.horizon(0.3, 53, 0.1, 400, 120)                     # mit 120 Stellen höchstens 3,3 · 103 = 339 Schritte gültig
    assert K.horizon(0.3, 53, 1e9, 20, 120) is None            # Abstand nie über 10^9
