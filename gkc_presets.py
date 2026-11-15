"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import gkc_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None
    options: tuple | None = None   # Auswahlregler: nur diese Werte sind gültig (der Permalink rastet auf den nächsten ein)


SETTING_SPECS = {
    "seed_input": SettingSpec("seed", int, C.DEFAULTS["seed"], 0, C.SEED_MAX),
    "e1_p": SettingSpec("p1", int, C.DEFAULTS["e1_p"], options=C.E1_PS),
    "e1_start": SettingSpec("x1", float, C.DEFAULTS["e1_start"], 0.001, 0.999),
    "e2_n": SettingSpec("n2", int, C.DEFAULTS["e2_n"], options=C.STAT_STEPS),
    "e3_factor": SettingSpec("f3", float, C.DEFAULTS["e3_factor"], options=C.DOUBLING_FACTORS),
    "e3_start": SettingSpec("x3", float, C.DEFAULTS["e3_start"], 0.001, 0.999),
    "e3_art": SettingSpec("a3", int, C.DEFAULTS["e3_art"], 0, len(C.DOUBLING_ARTS) - 1),
    "e3_n": SettingSpec("n3", int, C.DEFAULTS["e3_n"], options=C.E3_N_OPTIONS),
    "e4_p": SettingSpec("p4", int, C.DEFAULTS["e4_p"], options=C.E4_PS),
    "e4_n": SettingSpec("n4", int, C.DEFAULTS["e4_n"], options=C.E4_N_OPTIONS),
    "e5_n": SettingSpec("n5", int, C.DEFAULTS["e5_n"], options=C.E5_N_OPTIONS),
    "e6_p": SettingSpec("p6", int, C.DEFAULTS["e6_p"], options=C.SR_P_OPTIONS),
}
PRESET_KEYS = {"seed": "seed_input", **{k: k for k in SETTING_SPECS if k != "seed_input"}}


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def clamp(spec: SettingSpec, value):
    """Wert auf die Reglergrenzen begrenzen bzw. bei Auswahlreglern auf die nächste gültige Option einrasten."""
    if spec.options is not None:
        return min(spec.options, key=lambda o: abs(o - value))
    if spec.lo is not None:
        value = max(spec.lo, value)
    if spec.hi is not None:
        value = min(spec.hi, value)
    return value


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if value != value:   # nan
                continue
            st.session_state[state_key] = clamp(spec, value)
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    for key, state_key in PRESET_KEYS.items():
        if key in C.PRESETS[name]:
            st.session_state[state_key] = C.PRESETS[name][key]


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden:")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
