"""Comprobaciones del metodo predictor-corrector con soluciones exactas conocidas.

1) ^C D^phi y = Gamma(1+phi),            y(0) = 0  ->  y(t) = t^phi.
2) ^C D^phi y = -y,                      y(0) = 1  ->  y(t) = E_phi(-t^phi) (Mittag-Leffler).
3) phi = 1 en el SEIQRD: comparacion con solve_ivp (LSODA, tolerancias estrictas).
Al reducir el paso a la mitad, el error debe disminuir.

Uso:  python prueba_caputo_pc.py
"""
import sys
from math import gamma
from pathlib import Path

import numpy as np

from caputo_pc import predictor_corrector

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "comparacion_caputo_fabrizio"))
import modelos_cf as m  # noqa: E402


def mittag_leffler(z, a):
    """E_a(z) por su serie; suficiente para |z| moderado (aqui |z| <= 2)."""
    s = 0.0
    for k in range(int(170 / a)):          # Gamma(a k + 1) cabe en coma flotante
        s += z ** k / gamma(a * k + 1)
    return s


print("1) y = t^phi en [0, 1]")
for phi in (0.55, 0.7, 0.85):
    errores = []
    for h in (0.02, 0.01, 0.005):
        t, Y = predictor_corrector(lambda t, y: np.array([gamma(1 + phi)]), 0.0, 1.0, h, phi)
        errores.append(np.max(np.abs(Y[:, 0] - t ** phi)))
    print(f"   phi={phi:.2f}  error maximo con h=0.02, 0.01, 0.005: " + ", ".join(f"{e:.2e}" for e in errores))

print("2) y = E_phi(-t^phi) en [0, 2]")
for phi in (0.55, 0.7, 0.85, 1.0):
    errores = []
    for h in (0.02, 0.01, 0.005):
        t, Y = predictor_corrector(lambda t, y: -y, 1.0, 2.0, h, phi)
        exacta = np.array([mittag_leffler(-(ti ** phi), phi) for ti in t])
        errores.append(np.max(np.abs(Y[:, 0] - exacta)))
    print(f"   phi={phi:.2f}  error maximo con h=0.02, 0.01, 0.005: " + ", ".join(f"{e:.2e}" for e in errores))

print("3) SEIQRD con phi = 1 en [0, 60] dias, frente a solve_ivp")
t, Y = predictor_corrector(lambda t, V: m.Xi(V), m.V0, 60.0, 0.01, 1.0)
ref = m.ordinario(t)
rel = np.max(np.abs(Y.T - ref)) / np.max(np.abs(ref))
print(f"   diferencia maxima relativa: {rel:.2e}")
