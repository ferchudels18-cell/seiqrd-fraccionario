"""Modelos SEIQRD de Caputo--Fabrizio: articulo (Bhatter et al., 2025) y corregido (tipo Zhang).

Notacion del informe: c = M/(1-phi), k = phi/(1-phi), a = 1/c, b = k/c, con M = 1.
  - Modelo del articulo:  CF D V = Xi(V).  Forma integral: V(t) - V0 = a Xi(V(t)) + b int_0^t Xi.
    En t = 0 exige a Xi(V0) = 0, que no se cumple; para t > 0 la ecuacion integral obliga a un
    salto inicial hasta W0, solucion de  W0 - a Xi(W0) = V0.
  - Modelo corregido:     CF D V = Xi(V) - Xi(V0) e^{-kt}.  Equivale a (I - aJ) V' = b Xi, V(0) = V0.
Para t > 0 los dos cumplen (I - aJ) V' = b Xi; solo cambia el punto de partida (V0 o W0).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve


def _ivp(*args, **kw):
    """solve_ivp que se detiene si la integracion falla."""
    s = solve_ivp(*args, **kw)
    if not s.success:
        raise RuntimeError(s.message)
    return s


def _resolver(F, x0, J):
    """fsolve que comprueba la convergencia y el residuo."""
    x, info, ier, msg = fsolve(F, x0, fprime=J, xtol=1e-13, full_output=True)
    r = F(x)
    # se acepta solo si todo es finito y el residuo es pequeno, cualquiera sea ier
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(r)) and np.abs(r).max() <= 1e-8):
        raise RuntimeError(f"fsolve no convergio (ier={ier}): {msg}")
    return x

lam, alp, bet, nu, xi, th, tau, dl, mu = 3.52, 1.7, 0.052, 2.0, 0.041, 0.041, 0.2, 0.2, 0.0001
V0 = np.array([38000., 2000., 1000., 3000., 50., 1000.])
NOMBRES = ["Susceptibles $S$", "Expuestos $E$", "Infectados $I$",
           "En cuarentena $Q$", "Recuperados $R$", "Fallecidos $D$"]


def Xi(V):
    S, E, I, Q, R, D = V
    T = S + E + I + Q + R + D
    inf = alp * S * I / T
    return np.array([lam - inf - mu * S,
                     inf - (bet + mu) * E,
                     bet * E - (xi + nu + mu + tau) * I,
                     nu * I - (th + mu + dl) * Q,
                     xi * I + th * Q - mu * R,
                     dl * Q + tau * I])


def Jac(V):
    S, E, I, Q, R, D = V
    T = S + E + I + Q + R + D
    # derivadas de f = alp*S*I/T
    fS = alp * I * (T - S) / T**2
    fI = alp * S * (T - I) / T**2
    fO = -alp * S * I / T**2          # respecto de E, Q, R, D
    df = np.array([fS, fO, fI, fO, fO, fO])
    J = np.zeros((6, 6))
    J[0] = -df; J[0, 0] -= mu
    J[1] = df;  J[1, 1] -= (bet + mu)
    J[2, 1] = bet; J[2, 2] = -(xi + nu + mu + tau)
    J[3, 2] = nu;  J[3, 3] = -(th + mu + dl)
    J[4, 2] = xi;  J[4, 3] = th; J[4, 4] = -mu
    J[5, 2] = tau; J[5, 3] = dl
    return J


def coef(phi, M=1.0):
    c = M / (1 - phi); k = phi / (1 - phi)
    return 1 / c, k / c          # a, b


def campo_reducido(phi):
    a, b = coef(phi)
    def G(t, V):
        return np.linalg.solve(np.eye(6) - a * Jac(V), b * Xi(V))
    return G


def ordinario(t_eval):
    s = _ivp(lambda t, V: Xi(V), (t_eval[0], t_eval[-1]), V0, t_eval=t_eval,
                  method="LSODA", rtol=1e-10, atol=1e-8)
    return s.y


def corregido(phi, t_eval):
    s = _ivp(campo_reducido(phi), (t_eval[0], t_eval[-1]), V0, t_eval=t_eval,
                  method="LSODA", rtol=1e-10, atol=1e-8)
    return s.y


def salto_articulo(phi):
    """W0 con W0 - a Xi(W0) = V0 (estado justo despues de t = 0 en el modelo del articulo)."""
    a, _ = coef(phi)
    W = _resolver(lambda W: W - a * Xi(W) - V0, V0, lambda W: np.eye(6) - a * Jac(W))
    return W


def articulo(phi, t_eval):
    """Rama con salto: solucion de la forma integral del articulo para t > 0.
    La primera columna devuelta es W0 = V(0+), no el dato publicado V0."""
    W0 = salto_articulo(phi)
    s = _ivp(campo_reducido(phi), (t_eval[0], t_eval[-1]), W0, t_eval=t_eval,
                  method="LSODA", rtol=1e-10, atol=1e-8)
    return s.y, W0


def articulo_integral_directo(phi, h, tf):
    """Comprobacion independiente, sin usar la EDO reducida: resuelve paso a paso
    V_n - V0 = a Xi(V_n) + b * (regla del trapecio de Xi en [0, t_n])   (implicito, Newton).
    En el extremo izquierdo de la integral se usa Xi(W0), con W0 = V(0+), porque para t > 0
    el integrando es continuo y parte de W0; la fila 0 devuelta conserva el dato V0."""
    a, b = coef(phi)
    n = int(round(tf / h))
    V = np.zeros((n + 1, 6)); V[0] = V0
    acum = np.zeros(6)                  # trapecio en [0, t_{j-1}]
    W0 = salto_articulo(phi)
    Xant = Xi(W0)
    for j in range(1, n + 1):
        base = V0 + b * (acum + 0.5 * h * Xant)
        W = _resolver(lambda W: W - (a + 0.5 * b * h) * Xi(W) - base, V[j - 1] if j > 1 else W0,
                      lambda W: np.eye(6) - (a + 0.5 * b * h) * Jac(W))
        Xw = Xi(W)
        acum = acum + 0.5 * h * (Xant + Xw)
        Xant = Xw; V[j] = W
    return np.linspace(0, n * h, n + 1), V.T
