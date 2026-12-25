"""Kennzahlen, Verdikt-Logik (reine Funktionen (Art, Text)) und die gecachten Messaufrufe der App."""

from dataclasses import dataclass

import gkc_algorithm as A
import gkc_constants as C


@dataclass(frozen=True)
class Settings:
    seed: int = C.DEFAULTS["seed"]
    e1_p: int = C.DEFAULTS["e1_p"]
    e1_start: float = C.DEFAULTS["e1_start"]
    e2_n: int = C.DEFAULTS["e2_n"]
    e3_factor: float = C.DEFAULTS["e3_factor"]
    e3_start: float = C.DEFAULTS["e3_start"]
    e3_art: int = C.DEFAULTS["e3_art"]
    e3_n: int = C.DEFAULTS["e3_n"]
    e4_p: int = C.DEFAULTS["e4_p"]
    e4_n: int = C.DEFAULTS["e4_n"]
    e5_n: int = C.DEFAULTS["e5_n"]
    e6_p: int = C.DEFAULTS["e6_p"]


def de(x: float, digits: int = 1) -> str:
    """Zahl mit Dezimalkomma."""
    return f"{x:.{digits}f}".replace(".", ",")


def dec(x) -> str:
    """Kürzeste Darstellung einer Zahl (repr) mit Dezimalkomma, z. B. für Startwerte und Faktoren."""
    return repr(float(x)).replace(".", ",")


def sci(x: float, digits: int = 1) -> str:
    """Zahl in Zehnerpotenz-Schreibweise mit Dezimalkomma: 2,3·10⁻⁸."""
    mant, exp = f"{x:.{digits}e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant.replace('.', ',')}·10{str(int(exp)).translate(sup)}"


def groups(n: int) -> str:
    """Ganze Zahl mit Punkt als Tausendertrenner."""
    return f"{n:,}".replace(",", ".")


def percent(part: int, whole: int) -> str:
    return f"{de(100.0 * part / whole, 1)} %" if whole else "–"


def format_name(p: int) -> str:
    return C.FORMAT_NAMES.get(p, f"p = {p}")


# ----------------------------------------------------------------------------------------------------------------------------- Verdikte
def verdict_horizon(d: dict) -> tuple[str, str]:
    """Experiment 1: erster Schritt, in dem die Rechnerbahn um mehr als 0,1 von der exakten abweicht."""
    name, h = format_name(d["p"]), d["horizon"]
    if h is None:
        return "info", (f"Im Format {name} bleibt die Rechnerbahn von {dec(d['x0'])} aus {len(d['float']) - 1} Schritte lang höchstens 0,1 von der exakten Bahn entfernt "
                        "(Bahnen, die früh in einen Zyklus oder auf 0 laufen, sehen anders aus; die exakte Bahn läuft weiter).")
    if h == 1:
        return "warning", f"Im Format {name} weicht die Rechnerbahn schon im ersten Schritt um mehr als 0,1 von der exakten Bahn ab (Rundung des Startwerts und eines Schritts)."
    return "success", (f"Im Format {name} weicht die Rechnerbahn ab Schritt **{h}** um mehr als 0,1 von der exakten Bahn ab "
                       f"(Erwartung log₂(0,1/ε) = {de(d['expected'], 1)} bei ε = 2⁻{d['p']}); danach folgt sie der exakten Bahn mit demselben Startwert nicht mehr (ob eine exakte Bahn mit anderem Startwert in der Nähe bleibt, ist hier nicht gemessen).")


def verdict_stat(s: dict) -> tuple[str, str]:
    """Experiment 2: Kolmogorov-Abstand der Float64-Bahn gegen die Arkussinus-Verteilung und gegen eine exakte Stichprobe."""
    n = groups(s["n"])
    if s["zero_steps"] > 0:
        return "warning", (f"Diese Bahn ist auf 0 gefallen ({groups(s['zero_steps'])} von {n} Schritten stehen auf 0): ihre Statistik ist die der Null. "
                           "Ein anderer Startwert wählt eine Bahn, die in dieser Länge nicht kollabiert.")
    near = s["ks_orbit"] <= 2 * s["scale"]
    text = (f"Kolmogorov-Abstand zur Arkussinus-Verteilung bei {n} Schritten: Bahn {sci(s['ks_orbit'])}, exakte Stichprobe gleicher Größe {sci(s['ks_sample'])} "
            f"(Größenordnung 1/√N = {sci(s['scale'])}).")
    if near:
        return "success", text + " Kein Unterschied in der Größenordnung: Die Statistik der Rechnerbahn stimmt, obwohl die einzelne Bahn nach rund 50 Schritten nicht mehr bei der exakten Bahn mit demselben Startwert bleibt."
    return "warning", text + " Der Abstand der Bahn liegt über dem Doppelten von 1/√N; bei dieser Länge ist die Verteilung noch nicht eingeschwungen."


def verdict_doubling(many: dict, factor: float, single: dict, long: list) -> tuple[str, str]:
    """Experiment 3: Verdopplungsabbildung; many = doubling_many, single = Einzelstart, long = Liste von doubling_long für die Faktoren ungleich 2."""
    n, k = many["n"], many["collapsed"]
    if factor == 2.0:
        if k == n:
            core = (f"Alle {groups(n)} Startwerte brechen nach höchstens **{many['max']}** Schritten auf 0 zusammen (Mittel {de(many['mean'], 1)}); "
                    f"der Einzelstart {dec(single['x0'])} braucht {single['steps']} Schritte.")
        else:
            core = (f"{groups(k)} von {groups(n)} Startwerten brechen innerhalb von {C.DOUBLING_CAP} Schritten auf 0 zusammen"
                    + (f", nach höchstens {many['max']} Schritten" if k else "") + ".")
        kind = "success" if k == n else "info"
    else:
        core = (f"Mit dem Faktor {dec(factor)} bricht keiner der {groups(n)} Startwerte innerhalb von {C.DOUBLING_CAP} Schritten auf 0 zusammen" if k == 0
                else f"Mit dem Faktor {dec(factor)} brechen {groups(k)} von {groups(n)} Startwerten innerhalb von {C.DOUBLING_CAP} Schritten auf 0 zusammen")
        kind = "success" if k == 0 else "warning"
    hits = {x["factor"]: sum(x["zero_hits"]) for x in long}
    if long:
        core += (" Gegenprobe mit nicht-dyadischen Faktoren ("
                 + ", ".join(dec(f) for f in hits) + f"), je {len(long[0]['starts'])} Startwerte, {groups(long[0]['n_steps'])} Schritte: "
                 + ("nie bei 0." if not any(hits.values()) else "einmal bei 0: " + str({dec(f): h for f, h in hits.items() if h}) + "."))
    return kind, core


def describe_cycles(cycles: list, limit: int = 4) -> str:
    return ", ".join(f"{groups(c['lam'])} ({c['starts']} Starts)" for c in cycles[:limit]) + (" …" if len(cycles) > limit else "")


def verdict_lab(es: dict) -> tuple[str, str]:
    """Experiment 4: Endzustände im Format-Labor."""
    n, p = es["n"], es["p"]
    head = f"Von {groups(n)} Startwerten im Format {format_name(p)} enden **{percent(es['zero'], n)}** auf 0"
    if es["fix34"]:
        head += f" und {percent(es['fix34'], n)} im festen Punkt 3/4"
    if es["over_cap"]:
        head += f"; bei {es['over_cap']} Starts ist innerhalb der Obergrenze kein Zyklus erkannt worden"
    if es["cycles"]:
        return "info", head + f", {percent(es['n_cycle'], n)} laufen in Zyklen der Längen {describe_cycles(es['cycles'])}; Einschwingzeit im Median {groups(int(es['mu_median_cycle']))} Schritte."
    return "info", head + "; kein Start endet in einem längeren Zyklus."


def verdict_root(law: dict, share: dict, f64: dict | None) -> tuple[str, str]:
    """Experiment 5: Wurzelgesetz über die Formate, mit der Fortsetzung nach p = 53 und dem vorgerechneten Float64-Punkt."""
    g = law["gmean_fit"]
    text = (f"Steigung von log₂(geometrisches Mittel der Zykluslänge) gegen p: **{de(g['slope'], 2)} ± {de(g['se'], 2)}** (Wurzel-Erwartung 0,5), "
            f"über {len(law['ps'])} Formate, Einschwingzeit {de(law['mu_median_fit']['slope'], 2)} ± {de(law['mu_median_fit']['se'], 2)}. "
            f"Nullpunkt-Anteil je Format {de(100 * share['min'], 1)} bis {de(100 * share['max'], 1)} %, in {share['n_ge_005']} von {share['n_formats']} Formaten mindestens 5 %. ")
    text += f"Fortsetzung der Geraden nach p = 53: {sci(g['at53'], 1)} Schritte"
    if f64 is not None and f64["n_cycle"]:
        text += f", vorgerechnet in Float64 (geometrisches Mittel über {f64['n_cycle']} Starts in Zyklen): {sci(f64['gmean_len'], 1)}."
    else:
        text += "; die vorgerechnete Float64-Messreihe liegt nicht vor."
    return "info", text


def verdict_sr(rn: dict, sr: dict) -> tuple[str, str]:
    """Experiment 6: Rundung zum Nächsten gegen stochastisches Runden am Ende des Laufs (in diesem Modell, mit dieser Operationsfolge)."""
    a, b, n, p = rn["rows"][-1], sr["rows"][-1], rn["lanes"], rn["p"]
    return "info", (f"In diesem Modell (r = 4, {groups(n)} Bahnen, Format {format_name(p)}, jede Operation einzeln gerundet) nach {groups(rn['T'])} Schritten: "
                    f"Rundung zum Nächsten **{percent(a['zero'], n)}** auf 0 und {percent(a['alive'], n)} übrig (sie laufen in Zyklen); "
                    f"stochastisches Runden **{percent(b['zero'], n)}** auf 0, {percent(b['outside'], n)} außerhalb von [0, 1] und {percent(b['alive'], n)} übrig. "
                    "Das gilt für diese Nachbildung und diese Operationsfolge; ob stochastisches Runden anderswo Perioden verhindert, sagt die Messung nicht.")
