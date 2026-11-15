"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier.

Ein Verdikt ist eine reine Funktion (Art, Text) und bekommt Zeilen, nicht Zufalls-Seeds. Je Zweig und je Zahl eine Aussage."""

import gkc_evaluation as ev


def _orbit(h, p=53, expected=49.7):
    return {"p": p, "x0": 0.3, "float": [0.0] * 121, "horizon": h, "expected": expected}


def test_formatting_helpers():
    assert ev.dec(0.1) == "0,1" and ev.dec(1.99999999999) == "1,99999999999" and ev.de(3.14159, 2) == "3,14" and ev.groups(5638349) == "5.638.349" and ev.sci(0.000712, 1) == "7,1·10⁻⁴" and ev.sci(5638349.0, 1) == "5,6·10⁶"
    assert ev.percent(1, 4) == "25,0 %" and ev.percent(0, 0) == "–" and ev.format_name(24) == "Float32 (p = 24)" and ev.format_name(7) == "p = 7"


def test_horizon_verdict_success_names_step_format_and_expectation():
    kind, text = ev.verdict_horizon(_orbit(52))
    assert kind == "success" and "ab Schritt **52**" in text and "Float64 (p = 53)" in text and "49,7" in text and "2⁻53" in text


def test_horizon_verdict_first_step_is_a_warning_and_missing_horizon_is_info():
    assert ev.verdict_horizon(_orbit(1, p=3, expected=-0.3))[0] == "warning"
    kind, text = ev.verdict_horizon(_orbit(None))
    assert kind == "info" and "120 Schritte lang höchstens 0,1" in text


def _stat(ks_orbit, ks_sample=8e-4, n=1_000_000, zeros=0):
    return {"n": n, "ks_orbit": ks_orbit, "ks_sample": ks_sample, "scale": 1 / n ** 0.5, "zero_steps": zeros}


def test_stat_verdict_threshold_is_twice_the_scale_inclusive():
    kind, text = ev.verdict_stat(_stat(7.1e-4))
    assert kind == "success" and "1.000.000 Schritten" in text and "7,1·10⁻⁴" in text and "8,0·10⁻⁴" in text and "1,0·10⁻³" in text
    assert ev.verdict_stat(_stat(2e-3))[0] == "success"                       # genau 2/√N
    kind, text = ev.verdict_stat(_stat(2.1e-3))
    assert kind == "warning" and "nicht eingeschwungen" in text


def test_stat_verdict_a_collapsed_orbit_is_a_warning_with_the_count():
    kind, text = ev.verdict_stat(_stat(0.5, zeros=1234))
    assert kind == "warning" and "1.234 von 1.000.000" in text


def _many(n, collapsed, mx=None, mean=None):
    return {"n": n, "collapsed": collapsed, "max": mx, "mean": mean}


def test_doubling_verdict_factor_two_all_collapse():
    kind, text = ev.verdict_doubling(_many(1000, 1000, 55, 52.1), 2.0, {"x0": 0.1, "steps": 55}, [])
    assert kind == "success" and "Alle 1.000 Startwerte" in text and "höchstens **55** Schritten" in text and "Mittel 52,1" in text and "braucht 55 Schritte" in text


def test_doubling_verdict_factor_two_some_do_not_collapse_within_the_cap():
    kind, text = ev.verdict_doubling(_many(1000, 400, 60, 50.0), 2.0, {"x0": 0.1, "steps": 55}, [])
    assert kind == "info" and "400 von 1.000" in text and "nach höchstens 60 Schritten" in text
    kind, text = ev.verdict_doubling(_many(10, 0, None, None), 2.0, {"x0": 0.1, "steps": 55}, [])
    assert kind == "info" and "0 von 10 Startwerten" in text and "nach höchstens" not in text


def test_doubling_verdict_non_dyadic_factor_and_counter_check():
    long = [{"factor": 1.9999999999, "starts": [0.3, 0.5], "n_steps": 1_000_000, "zero_hits": [0, 0]}]
    kind, text = ev.verdict_doubling(_many(500, 0), 1.99999999999, {"x0": 0.1, "steps": None}, long)
    assert kind == "success" and "Mit dem Faktor 1,99999999999 bricht keiner der 500" in text and "nie bei 0" in text
    kind, text = ev.verdict_doubling(_many(500, 3), 1.99999999999, {"x0": 0.1, "steps": None}, long)
    assert kind == "warning" and "3 von 500" in text
    long[0]["zero_hits"] = [1, 0]
    assert "einmal bei 0" in ev.verdict_doubling(_many(500, 0), 1.99999999999, {"x0": 0.1, "steps": None}, long)[1]


def _lab(zero, cycles, n=400, p=11, fix34=0, over=0):
    n_cycle = sum(c["starts"] for c in cycles)
    return {"n": n, "p": p, "zero": zero, "fix34": fix34, "cycles": cycles, "n_cycle": n_cycle, "over_cap": over, "mu_median_cycle": 22.0}


def test_lab_verdict_names_zero_share_cycles_and_transient():
    kind, text = ev.verdict_lab(_lab(122, [{"lam": 40, "starts": 278}]))
    assert kind == "info" and "Von 400 Startwerten im Format Float16 (p = 11)" in text and "**30,5 %** auf 0" in text
    assert "69,5 % laufen in Zyklen der Längen 40 (278 Starts)" in text and "Einschwingzeit im Median 22 Schritte" in text


def test_lab_verdict_without_cycles_with_fixed_point_and_with_cap():
    kind, text = ev.verdict_lab(_lab(390, [], n=400, p=8, fix34=10, over=0))
    assert "**97,5 %** auf 0 und 2,5 % im festen Punkt 3/4" in text and text.endswith("kein Start endet in einem längeren Zyklus.")
    assert "bei 7 Starts ist innerhalb der Obergrenze kein Zyklus erkannt" in ev.verdict_lab(_lab(1, [{"lam": 3, "starts": 2}], over=7))[1]
    many = [{"lam": 10 * (i + 1), "starts": 10 - i} for i in range(6)]
    assert ev.describe_cycles(many).endswith("(7 Starts) …") and ev.describe_cycles(many, 6).endswith("(5 Starts)")


def _law(slope=0.44, se=0.055, at53=6.7e6, mu_slope=0.53):
    return {"ps": list(range(8, 27)), "gmean_fit": {"slope": slope, "se": se, "at53": at53}, "mu_median_fit": {"slope": mu_slope, "se": 0.04}}


def test_root_verdict_names_slope_share_extension_and_float64_point():
    share = {"min": 0.019, "max": 0.985, "n_ge_005": 17, "n_formats": 19}
    kind, text = ev.verdict_root(_law(), share, {"n_cycle": 201, "gmean_len": 6.2e6})
    assert kind == "info" and "**0,44 ± 0,06**" in text and "über 19 Formate" in text and "1,9 bis 98,5 %" in text and "17 von 19" in text
    assert "6,7·10⁶" in text and "über 201 Starts in Zyklen" in text and "6,2·10⁶" in text
    assert "liegt nicht vor" in ev.verdict_root(_law(), share, None)[1]


def _run(mode, zero, outside, alive, t=100_000, n=4000, p=24):
    return {"p": p, "mode": mode, "lanes": n, "T": t, "rows": [{"t": t, "zero": zero, "outside": outside, "alive": alive}]}


def test_sr_verdict_gives_both_rounding_modes_and_the_scope():
    kind, text = ev.verdict_sr(_run("RN", 780, 0, 3220), _run("SR", 3768, 232, 0))
    assert kind == "info" and "4.000 Bahnen" in text and "Float32 (p = 24)" in text and "100.000 Schritten" in text
    assert "**19,5 %** auf 0 und 80,5 % übrig" in text and "**94,2 %** auf 0, 5,8 % außerhalb von [0, 1] und 0,0 % übrig" in text
    assert "diese Nachbildung und diese Operationsfolge" in text
