"""Orakel Rundung und Nachbildung (ORACLE-PLAYBOOK §2, DEMO-PLAYBOOK §12).

Referenzen auf anderem Rechenweg: (1) exakte Bruchrechnung mit `fractions` (tests/conftest.py: frac_round, Rundung auf gerade Mantisse ohne Bits und ohne frexp) für alle Zahlen
der Form k/2^(p+3) und Zufallswerte, p = 3 bis 12; (2) die echten numpy-Typen Float16 (p = 11) und Float32 (p = 24): bitgleiche Bahnen über 20 000 Schritte."""

import random
from fractions import Fraction

import numpy as np
import pytest

import gkc_core as K
from conftest import frac_round, frac_step


@pytest.mark.parametrize("p", range(3, 13))
def test_round_p_and_round_vec_match_exact_fractions_on_all_k_over_2_pow_p_plus_3(p):
    """Alle Zahlen k/2^(p+3) in (0, 1): auch die Gleichstände (Hälften) stecken darin."""
    ks = np.arange(1, 2 ** (p + 3))
    vals = ks / 2.0 ** (p + 3)
    expected = np.array([float(frac_round(Fraction(int(k), 2 ** (p + 3)), p)) for k in ks])
    assert np.array_equal(K.round_vec(vals, p), expected)
    assert all(K.round_p(float(v), p) == e for v, e in zip(vals[::7], expected[::7]))


@pytest.mark.parametrize("p", [3, 5, 8, 12, 20, 26])
def test_step_matches_exact_fraction_step_on_random_values(p):
    rng = random.Random(p)
    for _ in range(300):
        x = frac_round(Fraction(rng.randrange(1, 10 ** 9), 10 ** 9), p)
        expected = float(frac_step(x, p))
        assert K.step_p(float(x), p) == expected, (p, x)
        assert float(K.step_vec(np.array([float(x)]), p)[0]) == expected


@pytest.mark.parametrize("p", [4, 7, 11])
def test_whole_orbits_match_exact_fractions(p):
    x = frac_round(Fraction(3, 10), p)
    f = float(x)
    for _ in range(60):
        x = frac_step(x, p)
        f = K.step_p(f, p)
        assert f == float(x)


def test_emulation_equals_numpy_float16_and_float32_bitwise():
    """5 Bahnen mit je 20 000 Schritten: die p-Bit-Nachbildung und der echte numpy-Typ geben dieselben Zahlen (Float16: p = 11, Float32: p = 24)."""
    for dt, p in ((np.float16, 11), (np.float32, 24)):
        four, one = dt(4.0), dt(1.0)
        rng = random.Random(5)
        for _ in range(5):
            xe = float(dt(rng.uniform(0.02, 0.98)))
            xn = dt(xe)
            for k in range(20000):
                xe = K.step_p(xe, p)
                xn = four * xn * (one - xn)
                assert float(xn) == xe, (dt.__name__, k)


def test_vectorised_step_equals_scalar_step_for_all_formats():
    rng = random.Random(1)
    for p in (3, 8, 11, 16, 24, 26, 53):
        x = np.array([rng.uniform(0.001, 0.999) for _ in range(500)])
        x = K.round_vec(x, p)
        assert np.array_equal(K.step_vec(x, p), np.array([K.step_p(float(v), p) for v in x]))
