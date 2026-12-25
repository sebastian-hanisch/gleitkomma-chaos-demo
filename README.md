# Rechner-Chaos: Jede Gleitkomma-Bahn endet in einem Zyklus oder auf 0 – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-gleitkomma-chaos-demo.streamlit.app/)**

Stück 3b der Linie **„Dynamische Systeme“** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Kante: **kontrast** zu
[Stück 3 (Chaos messen)](https://github.com/sebastian-hanisch/lyapunov-chaos-demo). Stück 3 schätzt den Lyapunov-Exponenten aus einer Rechnerbahn und zeigt, dass die Statistik der
Bahn stimmt; die Schwäche dort ist der stille Schluss, die Rechnerbahn sei eine Bahn der Abbildung. Diese Demo prüft, was die Rechnerbahn ist: In Float64 weicht sie nach rund 50 Schritten von
der exakten Bahn mit demselben Startwert ab, und sie endet nach endlicher Zeit in einem Zyklus oder auf der Null (das folgt aus der endlichen Menge erreichbarer Zahlen; welche Zyklen es gibt und wie oft die Null erreicht wird, ist für Float64 nur an Stichproben gemessen: von 240 Starts enden 209 in fünf Zyklen und 31 auf 0). Vorgänger in der Linie: [Stück 2 (logistische Abbildung)](https://github.com/sebastian-hanisch/logistische-abbildung-demo);
die Verdopplungsabbildung ist die Gleitkomma-Erklärung des Zweierpotenz-Artefakts im [Lager-Chaos](https://github.com/sebastian-hanisch/lager-chaos-demo).

## Warum dieses Problem

Im Lehrbuch ist x → 4x(1 − x) das Standardbeispiel für Chaos: empfindlich gegen den Anfangswert, mit dem Lyapunov-Exponenten ln 2. Im Rechner hat die Abbildung nur endlich viele
Zustände. **Kernfrage:** Wie lange folgt eine Rechnerbahn der exakten Bahn mit demselben Startwert, passt ihre Statistik trotzdem, und wo endet sie?

## Modell

Logistische Abbildung bei r = 4 in einem Format mit p Mantissenbits: Rundung zum Nächsten (Gleichstand auf gerade Mantisse) nach jeder Operation (1 − x und 4·x·y einzeln), Exponent
unbegrenzt, keine Subnormalen. p = 11 ist bitgleich mit numpy Float16, p = 24 mit Float32 (`tests/test_oracle_rundung.py`), p = 53 ist Float64. Die Nachbildung gilt bis p = 26 (dort ist das
Produkt zweier p-Bit-Zahlen in Float64 noch exakt). Die Formeln stehen im 📐-Expander der App.

## Methodik

- **Zyklen:** Brent-Verfahren (kleinste Periode λ, Einschwingzeit μ, kleinster Zyklenpunkt als Kennung), skalar und für viele Bahnen im Gleichschritt (`gkc_core.py`); beide Umsetzungen stimmen für jeden Startwert kleiner Formate mit einer Wörterbuch-Aufzählung überein.
- **Exakte Bahn:** Python-`decimal` mit 120 Stellen, gültig für höchstens 339 Schritte; Horizont = erster Schritt mit Abstand über 0,1.
- **Startwerte:** gleichverteilt in (0,02; 0,98), auf das Format gerundet; Zufall nur über den eigenen Generator SplitMix64 (`gkc_rng.py`), der Zufalls-Seed der App ist 2025.
- **Vorgerechnet** (`tools/vorrechnen.py`, Dateien `gkc_vorgerechnet_*.json`): die Float64-Reihe (240 Startwerte, Laufzeit 925 s auf 2 Prozessen) und die stochastische Rundung (4000 Bahnen, bis 10⁵ Schritte, 30 s). In der App sind sie als „vorgerechnet“ gekennzeichnet.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen gelten für r = 4, Startwerte gleichverteilt in (0,02; 0,98) und die genannten Zufalls-Seeds; die rechte Spalte nennt den Test (`tests/test_claims.py`, Zählungen exakt, Bibliotheksgrößen als Band).

| Frage | Befund | Test |
|---|---|---|
| Vorhersagehorizont Float64 (erster Schritt mit Abstand über 0,1 gegen die exakte Bahn) | 40 Startwerte (Zufalls-Seed 11): im Mittel 53,1 Schritte, kleinster 49, größter 58 (die Spanne gilt für diese 40 Starts; bei 400 anderen Startwerten 45 bis 67, Mittel 52,71); die Erwartung log₂(0,1/2⁻⁵³) = 49,7 liegt darunter | `test_horizon_float64_mean_53_1_over_40_starts` |
| Statistik der Float64-Bahn (x₀ = 0,2997) | Kolmogorov-Abstand zur Arkussinus-Verteilung: 3,7·10⁻³ (10⁴ Schritte) und 8,8·10⁻⁴ (10⁶); eine exakte Stichprobe gleicher Größe 7,3·10⁻³ bzw. 1,2·10⁻³; alle unter 2/√N | `test_statistics_of_the_float64_orbit_…` |
| Verdopplungsabbildung, 2000 Zufallsstarts (Zufalls-Seed 2025) | Vielfache von 2⁻⁵³ (wie `random()`): alle 2000 nach höchstens 53 Schritten auf 0 (Mittel 52,0); beliebige Float64-Zahlen 0,02 + 0,96·u: alle 2000, aber bis 58 Schritte (Mittel 52,9) | `test_doubling_random_starts_2000` |
| Verdopplungsabbildung, Einzelstarts | 13/16: 4 Schritte; 0,1: 55 Schritte | `test_doubling_single_starts_13_16_and_0_1`, `tests/test_algorithm.py` |
| Nicht-dyadische Faktoren 1,9999999999, 1,99999999999, 1,999999999999 | 3 Startwerte × 10⁶ Schritte je Faktor: nie bei 0; 2000 Zufallsstarts in 400 Schritten: keiner | `test_doubling_non_dyadic_factors_never_reach_zero` |
| Float16, 400 Starts (Zufalls-Seed 2025) | 119 (29,8 %) auf 0, 281 im Zyklus der Länge 40 | `test_float16_and_float32_end_states_seed_2025` |
| Float32, 150 Starts | 36 (24,0 %) auf 0; Zyklen 4344 (91 Starts), 836 (20), 436 (3) | dort |
| 2000 Starts | Float16: 672 auf 0, 2 im festen Punkt 3/4, 1326 im Zyklus 40. Float32: 389 auf 0; Zyklen 4344 (1316), 836 (232), 436 (62), 143 (1) | `test_float16_and_float32_with_2000_starts` |
| Anteil auf 0, Formate p = 8 bis 26, je 2000 Starts | kleinster 2,55 % (p = 19), größter 98,7 % (p = 9), Mittel 35,4 %; in keinem der 19 Formate null, in 16 von 19 mindestens 5 % | `test_zero_share_over_the_19_formats` |
| Wurzelgesetz: Steigung von log₂ gegen p (19 Formate) | geometrisches Mittel der Zykluslänge 0,44 ± 0,06; längster gefundener Zyklus 0,52 ± 0,05; häufigster Zyklus 0,45 ± 0,07; Einschwingzeit (Median) 0,53 ± 0,04 (Erwartung 0,5) | `test_root_law_slopes_and_extension` |
| Fortsetzung der Geraden nach p = 53 | geometrisches Mittel 6,2·10⁶, häufigster 1,1·10⁷, längster 7,9·10⁷ | dort |
| Float64, vorgerechnet, 240 Starts | 31 (12,9 %) auf 0, 209 in Zyklen: 5 638 349 (186 Starts), 14 632 801 (12), 10 210 156 (5), 2 625 633 (4), 2 441 806 (2); geometrisches Mittel der Zykluslänge 5,9·10⁶; Einschwingzeit der Zyklen-Starts im Median 5,4·10⁷, bis zur 0 im Median 9,3·10⁶ | `test_float64_series_numbers`, `tests/test_vorgerechnet.py` |
| Fenster um 1/2, das auf 0 führt: Wahrscheinlichkeit je Schritt | Float16 9,8·10⁻³, Float32 1,06·10⁻⁴, Float64 4,58·10⁻⁹ (Formel 2·(2/π)·2^(−(p+3)/2): 4,74·10⁻⁹); Float64: 33 554 433 Zahlen oberhalb, 62 613 422 unterhalb von 1/2 | `test_window_probability_…`, `tests/test_oracle_zyklen.py` |
| Stochastisches Runden (p = 24, 4000 Bahnen, 10⁵ Schritte) | Rundung zum Nächsten: 700 (17,5 %) auf 0, 3300 übrig; stochastisch: 3794 (94,9 %) auf 0, 206 (5,2 %) außerhalb von [0, 1], keine übrig (bei anderen Zufalls-Seeds bis 1 von 4000) | `test_stochastic_rounding_numbers` |
| Stochastisches Runden, drei Formate | übrig am Ende (der feste Punkt 3/4 zählt nicht als übrig; in p = 11 stochastisch liegen 9 Bahnen dort): stochastisch 0 von 4000 in p = 11, 16, 24 nach 2·10⁴, 5·10⁴ und 10⁵ Schritten; Rundung zum Nächsten 2636, 3331, 3300 | `test_stochastic_rounding_leaves_no_survivor_…` |

Die Zyklen 4344, 836 und 436 (Float32) treten bei 300 Starts in jedem der Zufalls-Seeds 1 bis 5 auf (`test_the_four_cycles_of_float32_…`; eine Nachprüfung fand sie bei 300 Starts in allen 60 geprüften Zufalls-Seeds, bei den 150 Starts der Voreinstellung in 59 von 60): Sie gehören zur Abbildung, nicht zum Zufall. Dasselbe gilt für die fünf
Float64-Zyklen: Die Neumessung mit dem Generator SplitMix64 fand genau die fünf Zyklen der Vormessung (andere Startwerte, andere Anteile).

**Aussagen mit ihren Voraussetzungen.** „Jede Bahn endet in einem Zyklus“ folgt aus der endlichen Menge erreichbarer Zahlen: Trotz unbegrenztem Exponenten ist jeder Bahnwert ungleich 0 mindestens min(x₀, 2^(1−p)) (`test_nonzero_orbit_values_are_bounded_below`); für p = 6 und 8 ist es zusätzlich über alle Startwerte aufgezählt (`test_every_orbit_in_small_formats_…`).
„Der Nullpunkt ist erreichbar“ gilt für r = 4. Für r < 4 ist f ≤ r/4 < 1 in exakter Rechnung, und bei r deutlich unter 4 rundet das Produkt nicht auf 1 (`test_zero_is_unreachable_for_r_below_four`, r = 3,9, 3 Startwerte, 10⁶ Schritte); bei r = 3,9999999999999996 (der größten Float64-Zahl unter 4) rundet es dagegen auf 1, danach folgt 0: von den 2²⁰ Startwerten 1/2 − j·2⁻⁵⁴ bei 2¹⁸ (`test_product_rounds_to_one_for_r_just_below_four`).
Die Steigungen sind Messungen über 19 Formate mit je 2000 Startwerten bei einem Zufalls-Seed, keine Herleitung. Die Wurzel-Erwartung 0,5 stammt aus den zufälligen Abbildungen: Auf N Zuständen sind Einschwingzeit und Zykluslänge im Mittel je etwa √(πN/8) (Flajolet und Sedgewick, *Analytic Combinatorics*, Abschnitt VII.3, Abb. VII.7); dass die logistische Abbildung sich wie eine zufällige verhält, ist damit nicht bewiesen.

## Befunde und Korrekturen gegenüber dem Plan

- **Fenster um 1/2 doppelt gezählt.** Die Vormessung zählte x = 1/2 sowohl oberhalb als auch unterhalb. Korrekt: Float64 33 554 433 oberhalb (mit 1/2) und 62 613 422 streng unterhalb (Vormessung: 62 613 423), Float16 17 + 29 (Vormessung 17 + 30), Float32 1449 + 2702 (1449 + 2703). Die Gleichheit der Float16-Gesamtbreite mit der Formel in der Vormessung war ein Zufall der Doppelzählung (jetzt 1,54·10⁻² gegen 1,56·10⁻²). In der Float64-Datei ist die Korrektur nachgetragen (Vermerk im JSON).
- **Float64-Anteil auf 0:** 31 von 240 (12,9 %) mit den Startwerten aus SplitMix64; die Vormessung (Python-Zufall) 39 von 240 (16,3 %). Der Unterschied liegt bei knapp 1,5 Standardfehlern (rund 2,2 Punkte); die Demo behauptet keinen Anteil darüber hinaus.
- **Anteil des häufigsten Zyklus:** 186 von 240 (77,5 %) gegen 164 von 240 in der Vormessung; die seltenen Zyklen haben 2 bis 12 Starts, ihre Anteile sind unscharf. Die Einschwingzeit der Zyklen-Starts im Median 5,4·10⁷ (Vormessung 4,6·10⁷).
- **Verdopplungsabbildung:** „höchstens 53 Schritte“ gilt nur für Startwerte k/2⁵³ (so zieht `random()`); beliebige Float64-Zahlen brauchen bis 58 (beide mit 2000 Starts gemessen).
- **Horizont:** Mittel 53,1 (49 bis 58 bei 40 Starts) gegen 52,6 (46 bis 58) in der Vormessung; die Erwartung 49,7 ist zu niedrig, der wirksame Anfangsfehler liegt unter 2⁻⁵³.
- **Anteil auf 0 über die Formate:** kleinster Anteil 2,55 % (Vormessung 1,9 %), in 16 von 19 Formaten mindestens 5 % (17); der Befund „nie null“ hält. Float32 hat mit 2000 Starts einen vierten Zyklus (143, ein Start), den 150 Starts nicht sehen.
- **Plan abgewichen:** Das Format-Labor und das Wurzelgesetz rechnen in der App live (Brent für alle Bahnen im Gleichschritt: 19 Formate à 2000 Starts in 4 s), nicht vorgerechnet; nur Float64 und die stochastische Rundung sind eingefroren. Die stochastische Rundung ist ohne Live-Variante.

## Ehrliche Grenzen

- **Nur r = 4.** Für r deutlich unter 4 ist die Null nicht erreichbar (gerechnet, ein Test prüft r = 3,9); bei r = 3,9999999999999996, der größten Float64-Zahl unter 4, ist sie erreichbar; für andere r nahe 4 ist nichts gemessen.
- **Nachbildung bis p = 26,** Exponent unbegrenzt, keine Subnormalen, kein Überlauf; Posit und andere Formate sind nicht gemessen.
- **Float64: 240 Startwerte,** ein Zufalls-Seed-Satz, 925 s Rechenzeit; die seltenen Zyklen sind unscharf.
- **Stochastisches Runden** ist eine eigene Nachbildung mit dieser Operationsfolge. Klöwer u. a. schreiben, stochastisches Runden verhindere, dass Bahnen in periodische Orbits laufen (der Zufallsgenerator selbst ist periodisch, praktisch ohne Folgen); für die verallgemeinerte Bernoulli-Abbildung mit 1 ≤ β < 2 in Float16 berichten sie zugleich, dass die meisten Läufe damit innerhalb weniger tausend Schritte auf 0 fallen. In diesem Modell der logistischen Abbildung laufen die Bahnen statt in lange Zyklen auf 0 oder aus [0, 1] hinaus (in Float16 zusätzlich 9 von 4000 auf den festen Punkt 3/4). Ihr Versuch mit der Bernoulli-Abbildung ist hier nicht nachgestellt.
- **Beschattung nicht gemessen:** Corless zeigt für die Gauß-Abbildung, dass jede berechnete Bahn von einer wahren beschattet wird; für die logistische Abbildung bei r = 4 ist das hier nicht geprüft.
- **Die Wurzel-Skalierung** ist über 19 Formate gemessen (Steigung 0,44 bis 0,53 mit Standardfehlern 0,04 bis 0,07), nicht für p > 26; die Fortsetzung nach p = 53 ist eine Extrapolation und trifft die gemessenen Float64-Werte nur der Größenordnung nach.
- **Quellen:** R. M. Corless, *Numerical Methods for Chaotic ODE*, [arXiv 2501.06123](https://arxiv.org/abs/2501.06123), Abschnitte 4 und 6; M. Klöwer, P. V. Coveney, E. A. Paxton, T. N. Palmer, *Periodic orbits in chaotic systems simulated at low precision*, [Sci. Rep. 13 (2023) 11410](https://pmc.ncbi.nlm.nih.gov/articles/PMC10349059/).

## Verifikation

- **Kern:** Handbeispiel von Hand (13/16 in 4 Schritten, 0,1 in 55, 5/8 → 1 → 0, 7/8 ↔ 7/16, Verteilung 17/8/6 der 31 Startwerte im Dreibit-Format, Zyklus 5 638 349 als einzige lange Rechnung, 0,5 s).
- **Orakel:** `tests/test_oracle_rundung.py` (Rundung gegen exakte Brüche für alle k/2^(p+3), p = 3 bis 12; Nachbildung gegen numpy Float16 und Float32, 5 Bahnen à 20 000 Schritte bitgleich) und `tests/test_oracle_zyklen.py` (Brent skalar und im Gleichschritt gegen Wörterbuch-Aufzählung für alle Startwerte der Formate p = 4 bis 10; Fenster um 1/2 gegen die Aufzählung aller Float16- und Float32-Zahlen).
- **Eigenschaften:** Nullpunkt und 3/4 fest in jedem Format, Bahn bleibt in [0, 1], gleicher Zufalls-Seed gleiche Ausgabe, Reihenfolge der Bahnen ändert nichts, Steigung im Band 0,3 bis 0,7, stochastisches Runden erwartungstreu.
- **Verdikte** als reine Funktionen (`tests/test_verdicts.py`), je Preset die erwartete Zeile (`test_every_preset_gives_the_expected_verdict_…`).
- **Oberfläche:** AppTest-Rauchtest (jeder Regler an beiden Rändern), Layout (Schnellstart in der Seitenleiste, fester Kopf, Hervorhebung), Footer, Laufzeit-Importe.
- **Zählung:** 191 Tests (`pytest --collect-only -q tests`).

Rechenzeit der App: Erstaufruf mit allen sechs Experimenten rund 5 s, jede Regleränderung ein bis drei Sekunden (Format-Labor mit 2000 Starts in Float32: knapp 1 s, Wurzelgesetz mit 2000 Starts je Format: 4 s).

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App: sechs Experimente, Kernfrage, Annahmen, Formeln |
| `gkc_core.py` | Kern: Rundung auf p Bit (skalar und vektoriell), Schritt, Brent, exakte Bahn, Verdopplungsabbildung, Fenster um 1/2 |
| `gkc_algorithm.py` | Messroutinen der Experimente, Wurzelgesetz, stochastisches Runden |
| `gkc_rng.py` | Zufallsgenerator SplitMix64 (aus `restaurant-tischmix-demo` kopiert, vektorisiert erweitert) |
| `gkc_frozen.py` | Laden und Zusammenfassen der vorgerechneten Reihen |
| `gkc_constants.py` | Regler-Grenzen, Zufalls-Seeds, Farben, Presets |
| `gkc_evaluation.py` | Verdikte (reine Funktionen) und Zahlenformate |
| `gkc_layout.py` | Fester Kopf (Stylesheet) |
| `gkc_presets.py` | Permalink, Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `gkc_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `gkc_vorgerechnet_float64.json`, `gkc_vorgerechnet_stochastisch.json` | vorgerechnete Messreihen |
| `tools/vorrechnen.py` | erzeugt die beiden Dateien (`float64`: 15 Minuten, `stochastisch`: 30 s) |
| `requirements-dev.txt` | Laufzeit plus pytest |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tests/` | Handbeispiel, Orakel, Eigenschaften, Claims, Vorrechnung, Verdikte, Randfälle, Presets, Layout, AppTest-Smoke-Test, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

- Float64-Zyklensuche live (Laufzeit 15 Minuten auf 2 Prozessen).
- Andere Formate als p-Bit-Mantissen (Posit, bfloat16 mit begrenztem Exponenten) und andere Parameter r als 4.
- Messung der Beschattung (Corless) für die logistische Abbildung und eine größere Float64-Reihe (1000 statt 240 Startwerte).
- PDF-Export.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, pandas und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zur Reihe: [Dynamische Systeme: Ruhepunkt, Kreislauf, Chaos](https://sebastianhanisch.net/konzepte-dynamische-systeme.html).
