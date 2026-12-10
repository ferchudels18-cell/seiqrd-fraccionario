"""Calculos del anexo C (control con Caputo--Fabrizio y detalles del barrido).

1. Filas del lado derecho controlado en t = 0, con los datos publicados (V0), para ver que ningun
   control en [0,1]^2 las anula a la vez.
2. Ensayo con rampas en la formulacion modificada con control
       ^CF D V = Xi(V,u) - Xi(V0,u(0)) e^{-kt},
   cuya forma integral es V = V0 + a[Xi(V,u) - Xi(V0,u(0))] + b int_0^t Xi(V(s),u(s)) ds,
   con a = 1 - phi, b = phi (M = 1). Si u es absolutamente continuo, al derivar queda
       (I - a J_V) V' = b Xi(V,u) + a Xi_u u'.
   Se aplica u1 = 0 y una cuarentena u2 que sube de 0 a 1 de forma lineal en [10, 10 + w], y se mide
   cuanto cambia I durante la rampa, en este modelo y en el ordinario (V' = Xi(V,u)).
   Comprobacion: residuo de la forma integral (con la integral calculada por Gauss-Legendre sobre la
   salida densa de Radau) y comparacion de la curva sin control con la forma C de la seccion 4.6.

Salida: resultados_anexo_c.json.  Uso:  python control_cf_anexo.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from control_seiqrd import P, V0, T0, CFG, aE, aI, aQ, campo

AQUI = Path(__file__).resolve().parent
KQ = CFG["kq"]
T_INI = 10.0                      # inicio de la rampa (dias)
RAMPAS = [1.0, 0.1, 0.01]         # duraciones w (dias)
ORDENES = [0.85, 0.70, 0.55]
TOL = dict(rtol=1e-11, atol=1e-9)


def jac(V, u1, u2):
    """Jacobiana del campo controlado respecto del estado."""
    S, E, I, Q, R, D = V
    T = V.sum()
    k = P["alp"] * (1 - u1)
    dC = -k * S * I / T ** 2 * np.ones(6)
    dC[0] = k * I * (T - S) / T ** 2
    dC[2] = k * S * (T - I) / T ** 2
    J = np.zeros((6, 6))
    J[0] = -dC; J[0, 0] -= P["mu"]
    J[1] = dC; J[1, 1] -= aE
    J[2, 1] = P["bet"]; J[2, 2] = -(aI + KQ * u2)
    J[3, 2] = P["nu"] + KQ * u2; J[3, 3] = -aQ
    J[4, 2] = P["xi"]; J[4, 3] = P["th"]; J[4, 4] = -P["mu"]
    J[5, 2] = P["tau"]; J[5, 3] = P["dl"]
    return J


def xi_u2(V):
    """Derivada del campo respecto de u2."""
    I = V[2]
    return np.array([0.0, 0.0, -KQ * I, KQ * I, 0.0, 0.0])


def rampa(w):
    """u2(t) para una rampa lineal de 0 a 1 en [T_INI, T_INI + w] (continua)."""
    return lambda t: float(np.clip((t - T_INI) / w, 0.0, 1.0))


GL_X, GL_W = np.polynomial.legendre.leggauss(8)


def tramos(fabrica, t_fin, cortes, y0):
    """Integra por tramos [puntos_j, puntos_{j+1}]; fabrica(j) da el campo del tramo j, con u2' fija
    en ese tramo (tambien en sus extremos). Devuelve los nodos, los estados, el estado exacto en cada
    corte y los tramos de solve_ivp (con salida densa)."""
    puntos = [0.0] + [c for c in cortes if 0 < c < t_fin] + [t_fin]
    y, ts, ys, sols, bordes = np.array(y0, float), [], [], [], {0.0: np.array(y0, float)}
    for j, (a, b) in enumerate(zip(puntos[:-1], puntos[1:])):
        s = solve_ivp(fabrica(j), (a, b), y, method="Radau", dense_output=True,
                      max_step=max((b - a) / 50, 1e-4), **TOL)
        if not s.success:
            raise RuntimeError(s.message)
        ts.append(s.t); ys.append(s.y.T); sols.append(s); y = s.y[:, -1].copy(); bordes[b] = y
    return np.concatenate(ts), np.concatenate(ys), bordes, sols


def integral_gauss(sols, g):
    """int_0^t g(V(s), s) ds en los nodos de cada tramo, con Gauss-Legendre de 8 puntos en cada
    paso de Radau y la salida densa."""
    total, nodos, vals = np.zeros(6), [], []
    for s in sols:
        for k in range(len(s.t)):
            if k > 0:
                a, b = s.t[k - 1], s.t[k]
                x = (b - a) / 2 * GL_X + (a + b) / 2
                total = total + (b - a) / 2 * sum(wi * g(s.sol(xi), xi) for wi, xi in zip(GL_W, x))
            nodos.append(s.t[k]); vals.append(total.copy())
    return np.array(nodos), np.array(vals)


def cf_modificado(phi, w, t_fin):
    a, b = 1 - phi, phi
    u = rampa(w) if w else (lambda t: 0.0)
    pend = [0.0, 1.0 / w, 0.0] if w else [0.0]          # u2' en cada tramo

    def fabrica(j):
        def f(t, V):
            A = np.eye(6) - a * jac(V, 0.0, u(t))
            return np.linalg.solve(A, b * campo(V, 0.0, u(t)) + a * xi_u2(V) * pend[j])
        return f
    cortes = [T_INI, T_INI + w] if w else []
    t, Y, bordes, sols = tramos(fabrica, t_fin, cortes, V0)
    # residuo de la forma integral, con la integral por Gauss sobre la salida densa
    tn, integral = integral_gauss(sols, lambda V, s: campo(V, 0.0, u(s)))
    Xi = np.array([campo(Y[i], 0.0, u(t[i])) for i in range(len(t))])
    res = Y - V0 - a * (Xi - campo(V0, 0.0, u(0.0))) - b * integral
    return t, Y, bordes, float(np.abs(res).max())


def ordinario(w, t_fin):
    u = rampa(w)
    t, Y, bordes, _ = tramos(lambda j: (lambda t, V: campo(V, 0.0, u(t))), t_fin, [T_INI, T_INI + w], V0)
    return t, Y, bordes


if __name__ == "__main__":
    out = {}
    # 1. filas en t = 0
    filas = {}
    for nombre, (u1, u2) in {"u=(0,0)": (0, 0), "u=(1,1)": (1, 1)}.items():
        filas[nombre] = campo(V0, u1, u2).tolist()
    C0 = P["alp"] * V0[0] * V0[2] / T0
    filas["C0"] = C0
    filas["u1_anula_S"] = 1 - (P["lam"] - P["mu"] * V0[0]) / C0     # lambda - mu S0 - (1 - u1) C0 = 0
    filas["u1_anula_E"] = 1 - aE * V0[1] / C0
    out["filas_t0"] = filas

    # 2. rampas
    ens = {}
    for phi in ORDENES:
        a = 1 - phi
        d = {}
        t, Y, _, res = cf_modificado(phi, None, 60.0)
        d["sin_control_I60"] = float(Y[-1, 2]); d["residuo_sin_control"] = res
        for w in RAMPAS:
            tc, Yc, bc, rc = cf_modificado(phi, w, T_INI + w + 1.0)
            to, Yo, bo = ordinario(w, T_INI + w + 1.0)
            Ic0, Ic1 = float(bc[T_INI][2]), float(bc[T_INI + w][2])
            Io0, Io1 = float(bo[T_INI][2]), float(bo[T_INI + w][2])
            d[f"w={w:g}"] = dict(I10_cf=Ic0, dI_cf=Ic1 - Ic0, I10_ord=Io0, dI_ord=Io1 - Io0,
                                 residuo_integral=rc, min_comp=float(Yc.min()))
        I10 = d["w=1"]["I10_cf"]
        d["limite_aprox"] = -a * KQ * I10 / (1 + a * (aI + KQ))
        ens[f"phi={phi:g}"] = d
    out["rampas"] = ens
    # comparacion con la forma C de la seccion 4.6 (sin control)
    r46 = json.loads((AQUI / "resultados_46.json").read_text(encoding="utf-8"))["cf"]
    out["comparacion_46"] = {f"phi={phi:g}": dict(I60_aqui=ens[f"phi={phi:g}"]["sin_control_I60"],
                                                  I60_seccion46=r46[f"{phi:g}"]["C_t60"][2])
                             for phi in ORDENES}
    (AQUI / "resultados_anexo_c.json").write_text(json.dumps(out, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(out, indent=1))
