"""Comprobaciones numericas de la seccion 4.3.2 (sistema SEIQRD con derivada de Caputo).

Usa el metodo predictor-corrector de caputo_pc.py. Las cotas las establece la
demostracion; aqui solo se ilustran con la solucion aproximada.

Comprobaciones, para phi = 0.85, 0.70 y 0.55:
  1. Un dato libre de enfermedad (35200, 0, 0, 0, 0, D0) queda constante.
  2. Minimo de las seis componentes (no negatividad).
  3. T(t) >= m = min{T0, lambda/mu}.
  4. T(t) <= T0 + lambda t^phi / Gamma(1 + phi).
  5. D(t) >= D0 y numero de pasos en que D disminuye.
  6. Sistema aumentado de siete variables: max |z - (T - m)|.
  7. Residuo del balance integral: T - T0 - I^phi[lambda - mu (T - D)], con la
     integral calculada exactamente para el interpolante lineal (pesos del corrector).
  8. Tabla del comportamiento inicial (tabla_inicio): cocientes
     (V_i(t) - V_i(0)) Gamma(1 + phi) / t^phi para D e I, con tf = 0.01 y h = 2e-6.
El dato libre de enfermedad se comprueba hasta t = 20 dias.
"""
from math import gamma

import numpy as np

from caputo_pc import predictor_corrector

lam, alpha, beta, nu, xi, tau, theta, delta, mu = 3.52, 1.7, 0.052, 2.0, 0.041, 0.2, 0.041, 0.2, 0.0001
V0 = np.array([38000.0, 2000.0, 1000.0, 3000.0, 50.0, 1000.0])
T0 = V0.sum()
m = min(T0, lam / mu)


def rho(x):
    """Extension de 1/x: igual a 1/x si x >= m/2 y lineal, positiva y C^1 si x < m/2."""
    return 1.0 / x if x >= m / 2 else 4.0 / m ** 2 * (m - x)


def campo(t, V):
    S, E, I, Q, R, D = V
    inc = alpha * S * I * rho(V.sum())
    return np.array([
        lam - inc - mu * S,
        inc - (mu + beta) * E,
        beta * E - (xi + nu + mu + tau) * I,
        nu * I - (theta + mu + delta) * Q,
        xi * I + theta * Q - mu * R,
        delta * Q + tau * I,
    ])


def campo_aumentado(t, X):
    S, E, I, Q, R, D, z = X
    inc = alpha * S * I * rho(z + m)
    return np.array([
        lam - inc - mu * S,
        inc - (mu + beta) * E,
        beta * E - (xi + nu + mu + tau) * I,
        nu * I - (theta + mu + delta) * Q,
        xi * I + theta * Q - mu * R,
        delta * Q + tau * I,
        lam - mu * (z + m) + mu * D,
    ])


def integral_fraccionaria_lineal(g, h, phi):
    """I^phi de la funcion lineal a trozos que interpola g en la malla t_n = n h."""
    N = len(g) - 1
    out = np.zeros(N + 1)
    c = h ** phi / gamma(phi + 2)
    k = np.arange(N + 2, dtype=float)
    kp, kp1 = k ** phi, k ** (phi + 1)
    for n in range(1, N + 1):
        j = np.arange(1, n)
        a0 = (n - 1) ** (phi + 1) - (n - 1 - phi) * n ** phi
        aj = kp1[n - j + 1] + kp1[n - j - 1] - 2 * kp1[n - j]
        out[n] = c * (a0 * g[0] + aj @ g[1:n] + g[n])
    return out


def tabla_inicio(h=2e-6, tf=0.01):
    for phi in (0.85, 0.70, 0.55):
        g = gamma(1 + phi)
        t, Y = predictor_corrector(campo, V0, tf, h, phi)
        for tt in (1e-4, 1e-3, 1e-2):
            k = int(round(tt / h))
            esc = t[k] ** phi / g
            print(f"phi={phi} t={tt:g}: D -> {(Y[k, 5] - V0[5]) / esc:.2f}, I -> {(Y[k, 2] - V0[2]) / esc:.1f}")


def main(tf=200.0, h=0.05):
    print(f"T0 = {T0:.0f}, m = {m:.0f}, tf = {tf}, h = {h}")
    for phi in (0.85, 0.70, 0.55):
        g = gamma(1 + phi)
        t, Y = predictor_corrector(campo, V0, tf, h, phi)
        T = Y.sum(axis=1)
        D = Y[:, 5]
        cota_sup = T0 + lam * t ** phi / g
        _, Ylibre = predictor_corrector(campo, np.array([lam / mu, 0, 0, 0, 0, 1000.0]), 20.0, h, phi)
        X0 = np.append(V0, T0 - m)
        _, X = predictor_corrector(campo_aumentado, X0, tf, h, phi)
        k = 4  # t = 4h, cerca de cero
        print(f"\nphi = {phi}")
        print(f"  dato libre: max |V - V*| = {np.abs(Ylibre - Ylibre[0]).max():.2e}")
        print(f"  minimo de las componentes = {Y.min():.4f}")
        print(f"  min T = {T.min():.2f}  (m = {m:.0f})")
        print(f"  max [T - cota superior] para t > 0 = {(T - cota_sup)[1:].max():.4f}")
        res = T - T0 - integral_fraccionaria_lineal(lam - mu * (T - D), h, phi)
        print(f"  residuo discreto del balance integral de T (misma cuadratura del corrector) = {np.abs(res).max():.2e}")
        print(f"  min D - D0 = {(D - D[0]).min():.4f};  pasos con D decreciente = {(np.diff(D) < 0).sum()}")
        print(f"  aumentado: max |z - (T - m)| = {np.abs(X[:, 6] - (X[:, :6].sum(axis=1) - m)).max():.2e}")
        print(f"  aumentado: max |V_aum - V| = {np.abs(X[:, :6] - Y).max():.2e}")
        print(f"  (D(t)-D0)/(t^phi/Gamma(1+phi)) en t = {t[k]:.2f}: {(D[k] - D[0]) / (t[k] ** phi / g):.2f}")
        print(f"  Gamma(1+phi) = {g:.6f};  max I = {Y[:, 2].max():.2f} en t = {t[Y[:, 2].argmax()]:.2f};  I(tf) = {Y[-1, 2]:.4f}")


if __name__ == "__main__":
    main()
    tabla_inicio()
