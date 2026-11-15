"""Gemeinsame Fixtures und Hilfen: Wurzelordner im Importpfad, exakte Bruchrechnung als Orakel für das Rechnerformat (DEMO-PLAYBOOK §1b, §12)."""

import sys
from fractions import Fraction
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def frac_round(v: Fraction, p: int) -> Fraction:
    """Orakel der Rundung: positive rationale Zahl auf p signifikante Binärstellen, Gleichstand auf gerade Mantisse, Exponent unbegrenzt.
    Rechnet nur mit ganzen Zahlen und Brüchen (kein frexp, keine Bits), also auf einem anderen Weg als gkc_core.round_p und round_vec."""
    if v == 0:
        return v
    e = 0
    while v >= 2:
        v /= 2
        e += 1
    while v < 1:
        v *= 2
        e -= 1
    m = v * 2 ** (p - 1)                       # in [2^(p-1), 2^p)
    fl = m.numerator // m.denominator
    rest = m - fl
    if rest > Fraction(1, 2) or (rest == Fraction(1, 2) and fl % 2 == 1):
        fl += 1
    return Fraction(fl, 2 ** (p - 1)) * Fraction(2) ** e


def frac_step(x: Fraction, p: int) -> Fraction:
    """Ein Schritt der logistischen Abbildung bei r = 4 in exakten Brüchen mit Rundung nach jeder Operation."""
    y = frac_round(1 - x, p)
    return frac_round(4 * x * y, p)


@pytest.fixture
def dreibit():
    """Das Handbeispiel-Format: p = 3, in [1/2, 1) die Zahlen 1/2, 5/8, 3/4, 7/8."""
    return 3
