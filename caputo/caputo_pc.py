"""Metodo predictor-corrector fraccionario de Diethelm, Ford y Freed (2002) para

    ^C D^phi y(t) = f(t, y(t)),   y(0) = y0,   0 < phi <= 1,

a partir de la forma integral (Volterra)

    y(t) = y0 + 1/Gamma(phi) * int_0^t (t - s)^(phi - 1) f(s, y(s)) ds.

Prediccion: f constante en cada intervalo  -> pesos b_{j,n+1}.
Correccion: f lineal a trozos (trapecio)   -> pesos a_{j,n+1}.
Para phi = 1 la correccion es la regla del trapecio aplicada a y' = f.

Referencia: K. Diethelm, N. J. Ford, A. D. Freed (2002), Nonlinear Dynamics 29, 3-22.
"""
from math import gamma

import numpy as np


def predictor_corrector(f, y0, tf, h, phi, correcciones=1):
    """Resuelve el problema en [0, tf] con paso h.

    f            funcion f(t, y) que devuelve un arreglo del mismo tamano que y
    y0           dato inicial (escalar o vector)
    tf, h        tiempo final y paso; se usan N = round(tf / h) pasos
    phi          orden de la derivada de Caputo, 0 < phi <= 1
    correcciones numero de veces que se aplica el corrector (1 = esquema PECE)

    Devuelve (t, Y) con t de tamano N + 1 e Y de forma (N + 1, d).
    El costo crece como N^2, porque cada paso usa toda la historia (memoria del operador).
    """
    if not 0 < phi <= 1:
        raise ValueError("phi debe cumplir 0 < phi <= 1")
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    if not (h > 0 and tf >= 0):
        raise ValueError("se necesita h > 0 y tf >= 0")
    N = int(round(tf / h))
    if abs(tf / h - N) > 1e-8:
        raise ValueError("tf debe ser un multiplo de h")
    t = np.arange(N + 1) * h
    Y = np.zeros((N + 1, y0.size))
    F = np.zeros((N + 1, y0.size))
    Y[0] = y0
    F[0] = f(t[0], y0)

    k = np.arange(N + 2, dtype=float)
    kp = k ** phi              # k^phi
    kp1 = k ** (phi + 1)       # k^(phi+1)
    cte_pred = h ** phi / gamma(phi + 1)      # (1/Gamma(phi)) * h^phi / phi
    cte_corr = h ** phi / gamma(phi + 2)

    for n in range(N):
        m = n - np.arange(n + 1)                     # m = n - j, para j = 0..n
        b = kp[m + 1] - kp[m]                        # (n+1-j)^phi - (n-j)^phi
        y_pred = y0 + cte_pred * (b @ F[: n + 1])

        a = np.empty(n + 1)
        a[0] = kp1[n] - (n - phi) * kp[n + 1]
        if n >= 1:
            mm = m[1:]                               # n - j, para j = 1..n
            a[1:] = kp1[mm + 2] + kp1[mm] - 2.0 * kp1[mm + 1]
        historia = a @ F[: n + 1]

        y_new = y_pred
        for _ in range(correcciones):
            y_new = y0 + cte_corr * (f(t[n + 1], y_new) + historia)
        Y[n + 1] = y_new
        F[n + 1] = f(t[n + 1], y_new)
    return t, Y
