"""Konstanten: Regler-Grenzen, feste Annahmen, Zufalls-Seeds der Messreihen, Farben und Presets."""

# --- Formate: p Mantissenbits (Float16 = 11, Float32 = 24, Float64 = 53) ---------------------------------------------------------------
P_DREIBIT = 3
P_FLOAT16, P_FLOAT32, P_FLOAT64 = 11, 24, 53
P_EMULATION_MIN, P_EMULATION_MAX = 3, 26
FORMAT_PS = tuple(range(8, 27))              # die 19 Formate des Wurzelgesetzes
E1_PS = tuple(range(3, 27)) + (P_FLOAT64,)   # Format-Auswahl der Bahn gegen exakt
E4_PS = tuple(range(3, 27))
FORMAT_NAMES = {3: "p = 3 (Handbeispiel)", 11: "Float16 (p = 11)", 24: "Float32 (p = 24)", 53: "Float64 (p = 53)"}

# --- Startwerte und Messgrößen -------------------------------------------------------------------------------------------------------
START_LO, START_HI = 0.02, 0.98              # Startwerte der Zufallsmessungen: gleichverteilt in (0,02; 0,98), auf das Format gerundet
X0_BAHN = 0.2997                             # Standard-Startwert (nicht 0,5 und keine andere Zweierpotenz)
X0_STATISTIK = 0.2997                        # Startwert der 10^6-Schritte-Bahn (Statistik)
HORIZON_THRESHOLD = 0.1                      # „Rechnerbahn und exakte Bahn weichen ab“: Abstand über 0,1
HORIZON_STEPS = 120                          # so weit wird die Decimal-Bahn gerechnet (120 Stellen reichen für höchstens 3,3 · (120 − 17) = 339 Schritte)
DECIMAL_DIGITS = 120
STAT_STEPS = (10_000, 100_000, 1_000_000)    # Länge der Bahn der Statistik
STAT_SAMPLE_SEED = 9001                      # Seed der exakten Vergleichsstichprobe
DOUBLING_CAP = 400                           # Schritte der Verdopplungsabbildung, die für viele Startwerte gerechnet werden
DOUBLING_FACTORS = (2.0, 1.9999999999, 1.99999999999, 1.999999999999)
DOUBLING_LONG_STEPS = 1_000_000              # Länge der Gegenprobe mit nicht-dyadischem Faktor
DOUBLING_LONG_STARTS = (0.2997, 0.5123, 0.7311)
DOUBLING_ARTS = ("Vielfache von 2⁻⁵³ (wie random())", "beliebige Float64-Zahlen")
E3_N_OPTIONS = (200, 500, 1000, 2000)
E4_N_OPTIONS = (150, 400, 1000, 2000)
E5_N_OPTIONS = (200, 500, 1000, 2000)
CYCLE_CAP = 20_000_000                       # Brent-Obergrenze im Format-Labor (kein Start der Messreihen erreicht sie)
FORMAT_STARTS = 2000
FORMAT_SEED_BASE = 1000
FORMAT_CAP = 20_000_000
SEED_MAX, DEFAULT_SEED = 999999, 2025

# --- vorgerechnet (tools/vorrechnen.py) --------------------------------------------------------------------------------------------------
FLOAT64_SEEDS = (3001, 3002, 3003, 3004, 3005, 3006)
FLOAT64_STARTS_PER_SEED = 40
FLOAT64_CAP = 1 << 28
SR_RUNS = ((11, 20_000), (16, 50_000), (24, 100_000))   # (p, Zahl der Schritte)
SR_LANES = 4000
SR_SEED_BASE = 40
SR_P_OPTIONS = (11, 16, 24)
SR_CHECKPOINTS = 14                                      # Messpunkte je Lauf, logarithmisch verteilt

# --- Farben --------------------------------------------------------------------------------------------------------------------------
COLOR_FLOAT = "#2F6B65"
COLOR_EXACT = "#c0504d"
COLOR_LINE = "#4c78a8"
COLOR_BAND = "rgba(76,120,168,0.18)"
COLOR_GREY = "rgba(150,150,150,0.55)"
COLOR_ZERO = "#c0504d"
COLOR_OUT = "#e09f3e"
COLOR_ALIVE = "#2F6B65"

# --- Presets (jeder Regler steht in jedem Preset; Schlüssel wie in gkc_presets.SETTING_SPECS) ---------------------------------------------
DEFAULTS = {
    "seed": DEFAULT_SEED,
    "e1_p": P_FLOAT64, "e1_start": X0_BAHN,
    "e2_n": 1_000_000,
    "e3_factor": 2.0, "e3_start": 0.1, "e3_art": 0, "e3_n": 1000,
    "e4_p": P_FLOAT16, "e4_n": 1000,
    "e5_n": 500,
    "e6_p": P_FLOAT16,
}
PRESETS = {
    "Float64 gegen exakt": dict(DEFAULTS),
    "Handbeispiel Dreibit": {**DEFAULTS, "e1_p": P_DREIBIT, "e1_start": 0.875},
    "Verdopplungsabbildung 13/16": {**DEFAULTS, "e3_start": 0.8125},
    "Float32 (p = 24)": {**DEFAULTS, "e4_p": P_FLOAT32, "e4_n": 150},
    "Wurzelgesetz": {**DEFAULTS, "e5_n": 2000},
    "Stochastisches Runden": {**DEFAULTS, "e6_p": P_FLOAT32},
}
PRESET_HELP = {
    "Float64 gegen exakt": "Die Bahn der Abbildung in Float64 neben der exakten Bahn (120 Dezimalstellen), Startwert 0,2997: ab welchem Schritt sind beide um mehr als 0,1 verschieden?",
    "Handbeispiel Dreibit": "Ein erfundenes Format mit nur drei Mantissenbits und dem Startwert 7/8: Die Bahn läuft in einen Zweierzyklus (7/8, 7/16), von Hand nachrechenbar.",
    "Verdopplungsabbildung 13/16": "x → 2x mod 1 mit dem Startwert 13/16 = 0,1101 binär: nach genau 4 Schritten ist die Bahn bei 0.",
    "Float32 (p = 24)": "Endzustände von 150 Startwerten in Float32: Nullpunkt und Zyklen.",
    "Wurzelgesetz": "Zykluslänge gegen die Zahl der Mantissenbits für 19 Formate, je 2000 Startwerte, und die Fortsetzung bis Float64.",
    "Stochastisches Runden": "Rundung zum Nächsten gegen stochastisches Runden in Float32 (p = 24), vorgerechnet über 4000 Bahnen und 10⁵ Schritte.",
}
