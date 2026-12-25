"""Eigenschaftstests (ORACLE-PLAYBOOK §5.2, metamorph): Aussagen, die für das Rechnerformat gelten müssen, ohne dass das richtige Ergebnis bekannt ist.

Nullpunkt und fester Punkt 3/4 in jedem Format; die Bahn bleibt in [0, 1]; gleicher Zufalls-Seed gleiche Ausgabe; mehr Mantissenbits geben im Mittel längere Zyklen
(Steigung als Band, nicht als Punktwert); die Null ist für r = 3,9 nicht erreichbar, bei r = 3,9999999999999996 schon."""

import math

import numpy as np
import pytest

import gkc_algorithm as A
import gkc_constants as C
import gkc_core as K
from gkc_rng import SplitMix64


@pytest.mark.parametrize("p", list(range(2, 27)) + [53])
def test_zero_and_three_quarters_are_fixed_points_in_every_format(p):
    assert K.step_p(0.0, p) == 0.0 and K.step_p(0.75, p) == 0.75
    assert K.step_vec(np.array([0.0, 0.75]), p).tolist() == [0.0, 0.75]


@pytest.mark.parametrize("p", [3, 4, 5, 8, 11, 24, 53])
def test_nonzero_orbit_values_are_bounded_below(p):
    """README und App: jeder Bahnwert ungleich 0 ist mindestens min(x0, 2^(1-p)), also erreicht eine Bahn trotz unbegrenztem Exponenten nur endlich viele Formatzahlen."""
    starts = [K.round_p(x, p) for x in (1e-9, 1e-4, 0.02, 0.3, 0.4999, 0.5, 0.5001, 0.75, 0.9, 0.999999)]
    for x0 in starts:
        bound = min(x0, 2.0 ** (1 - p))
        x = x0
        for _ in range(3000):
            x = K.step_p(x, p)
            assert x == 0.0 or x >= bound


@pytest.mark.parametrize("p", [4, 11, 16, 24, 26, 53])
def test_orbits_stay_in_the_unit_interval(p):
    rng = SplitMix64(p)
    x = K.random_starts(300, p, rng)
    for _ in range(2000):
        x = K.step_vec(x, p)
        assert x.min() >= 0.0 and x.max() <= 1.0


def test_same_seed_same_output_and_other_seed_other_output():
    a, b, c = A.format_lab(11, 300, 5), A.format_lab(11, 300, 5), A.format_lab(11, 300, 6)
    assert a == b and a != c
    assert np.array_equal(A.doubling_many(1, 100, 5)["steps"], A.doubling_many(1, 100, 5)["steps"])
    assert A.rounding_run(8, "SR", 50, 40, 3) == A.rounding_run(8, "SR", 50, 40, 3)


def test_random_stream_scalar_and_array_agree_and_are_in_range():
    r1, r2 = SplitMix64(9), SplitMix64(9)
    arr = r1.uniform_array(1000)
    assert all(r2.random() == v for v in arr) and r1.state == r2.state
    assert 0.0 <= arr.min() and arr.max() < 1.0 and abs(arr.mean() - 0.5) < 0.05
    assert SplitMix64(1).uniform_array(0).size == 0


def test_zero_state_is_absorbing_and_the_share_of_zero_never_shrinks_over_time():
    """Der Nullpunkt-Anteil (RN) wächst mit der Zeit nur: eine Bahn, die auf 0 steht, bleibt dort."""
    p, x = 11, K.random_starts(500, 11, SplitMix64(2))
    last = 0
    for _ in range(300):
        x = K.step_vec(x, p)
        now = int(np.sum(x == 0.0))
        assert now >= last
        last = now
    assert last > 0


def test_more_mantissa_bits_give_longer_cycles_as_a_band_over_the_formats():
    """Steigung von log2(geometrisches Mittel der Zykluslänge) gegen p im Band 0,3 bis 0,7 (Erwartung 0,5; je 400 Startwerte, Formate 8 bis 26)."""
    law = A.root_law(A.format_table(400, 3))
    assert 0.3 <= law["gmean_fit"]["slope"] <= 0.7
    assert 0.3 <= law["mu_median_fit"]["slope"] <= 0.8


def test_zero_is_unreachable_for_r_below_four():
    """Für r < 4 ist f(x) <= r/4 < 1 in exakter Rechnung; bei r = 3,9 (Float64, 10^6 Schritte, drei Startwerte, nicht 1/2) rundet r·x·(1 − x) nicht auf 1: die Null wird nicht erreicht, der Maximalwert bleibt unter 1. Für r knapp unter 4 gilt das nicht (nächster Test)."""
    for x0 in (0.2997, 0.5123, 0.7311):
        x, peak = x0, 0.0
        for _ in range(1_000_000):
            x = 3.9 * x * (1.0 - x)
            if x > peak:
                peak = x
            assert x != 0.0
        assert peak <= 0.975 + 1e-12


def test_product_rounds_to_one_for_r_just_below_four():
    """Gegenbeispiel zu „für r < 4 rundet das Produkt nie auf 1“: r = nextafter(4, 0) = 3,9999999999999996, x = 1/2 − j·2⁻⁵⁴ (j = 3): r·x·(1 − x) rundet auf genau 1,0, danach folgt 0.
    Von den 2²⁰ Werten j = 0 … 2²⁰ − 1 trifft jeder vierte (2¹⁸); bei r = 3,999999999999999 und r = 3,9 trifft keiner."""
    r = math.nextafter(4.0, 0.0)
    assert r < 4.0 and r == 3.9999999999999996
    x = 0.5 - 3 * 2.0 ** -54
    x1 = r * x * (1.0 - x)
    assert x1 == 1.0 and r * x1 * (1.0 - x1) == 0.0
    xs = 0.5 - np.arange(2 ** 20, dtype=np.float64) * 2.0 ** -54
    assert int(np.sum(r * xs * (1.0 - xs) == 1.0)) == 2 ** 18
    for r_far in (3.999999999999999, 3.9):
        assert not np.any(r_far * xs * (1.0 - xs) == 1.0)


def test_sr_is_unbiased_in_expectation():
    """Stochastisches Runden ist erwartungstreu: v = 0,3141… liegt in [1/4, 1/2), die Zahlen des 8-Bit-Formats haben dort den Abstand 2^-9; die Ergebnisse sind die beiden
    Nachbarn, und ihr Mittel liegt bei v (Bruchteil als Wahrscheinlichkeit; 200 000 Ziehungen, Standardfehler 2e-6)."""
    v0 = 0.3141592653589793
    r = A.sr_vec(np.full(200_000, v0), 8, SplitMix64(11))
    low = np.floor(v0 / 2.0 ** -9) * 2.0 ** -9
    assert set(np.unique(r)) == {low, low + 2.0 ** -9}
    assert abs(r.mean() - v0) < 1e-5


def test_rounding_run_counts_add_up_and_zero_is_absorbing():
    out = A.rounding_run(11, "RN", 400, 60, 4)
    for row in out["rows"]:
        assert row["zero"] + row["fix34"] + row["outside"] + row["alive"] == 400
    zeros = [row["zero"] for row in out["rows"]]
    assert zeros == sorted(zeros)
    assert out["rows"][-1]["t"] == 60 and C.SR_CHECKPOINTS >= 2
    with pytest.raises(ValueError):
        A.rounding_run(11, "XX", 10, 10, 1)
