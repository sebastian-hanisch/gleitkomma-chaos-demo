"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, jedes Preset verschieden (sonst wäre die Hervorhebung mehrdeutig)."""

import gkc_constants as C
import gkc_evaluation as ev
import gkc_presets as P


def test_every_preset_has_help_and_all_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) == set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_valid_for_their_controls():
    for name, preset in C.PRESETS.items():
        for key, state_key in P.PRESET_KEYS.items():
            spec, value = P.SETTING_SPECS[state_key], preset[key]
            if spec.options is not None:
                assert value in spec.options, (name, key, value)
            else:
                assert spec.lo <= value <= spec.hi, (name, key, value)


def test_default_preset_equals_the_default_settings():
    assert ev.Settings(**C.PRESETS["Float64 gegen exakt"]) == ev.Settings()
    assert {k: spec.default for k, spec in P.SETTING_SPECS.items()} == {P.PRESET_KEYS[k]: v for k, v in C.PRESETS["Float64 gegen exakt"].items()}


def test_every_preset_differs_from_every_other():
    values = [tuple(sorted(p.items())) for p in C.PRESETS.values()]
    assert len(set(values)) == len(values)


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_permalink_snaps_to_valid_options_and_clamps_ranges():
    spec = P.SETTING_SPECS["e4_p"]
    assert P.clamp(spec, 99) == 26 and P.clamp(spec, 0) == 3 and P.clamp(spec, 11) == 11
    assert P.clamp(P.SETTING_SPECS["e1_p"], 40) in (26, 53)
    assert P.clamp(P.SETTING_SPECS["e1_start"], 5.0) == 0.999 and P.clamp(P.SETTING_SPECS["seed_input"], -4) == 0
    assert P.clamp(P.SETTING_SPECS["e3_factor"], 1.99999999999) == 1.99999999999


def test_format_names_and_the_slider_options_cover_the_named_formats():
    assert {3, 11, 24, 53} <= set(C.E1_PS) and {11, 24} <= set(C.E4_PS) and set(C.SR_P_OPTIONS) == {11, 16, 24}
    assert all(p <= 26 for p in C.E4_PS) and max(C.E1_PS) == 53
