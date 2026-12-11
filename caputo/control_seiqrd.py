"""Control optimo del SEIQRD con derivada de Caputo (seccion 4.8).

Modelo controlado (u1: reduce el contagio; u2: aumenta el paso a cuarentena), 0 <= u_i <= 1:
    C = alpha (1 - u1) S I / T
    S' = lambda - C - mu S                E' = C - (beta + mu) E
    I' = beta E - (xi + nu + kq u2 + mu + tau) I
    Q' = (nu + kq u2) I - (theta + mu + delta) Q
    R' = xi I + theta Q - mu R            D' = delta Q + tau I
con ^C D_t^phi en lugar de ' (phi = 1: derivada usual) y T = S + E + I + Q + R + D.

Costo (sin costo final):
    J(u) = int_0^tf [wE E + wI I + wQ Q + b1/2 u1^2 + b2/2 u2^2] dt,
con (wE, wI, wQ) = (0,25; 1; 0,10)/T0 y b1 = b2 = 0,01 (valores ilustrativos), kq = 1, tf = 60.

Condiciones necesarias (Bergounioux y Bourdin, 2020, teorema 3.12), sin costo final:
    adjunto  p(t) = 1/Gamma(phi) int_t^tf (s - t)^(phi-1) grad_V H(s) ds   (forma integral derecha)
    controles u1 = P[0,1]( alpha S I (pE - pS) / (b1 T) ),  u2 = P[0,1]( kq I (pI - pQ) / b2 ).
Barrido: estado hacia adelante y adjunto hacia atras con el predictor-corrector de caputo_pc.py
(el adjunto se resuelve en el tiempo invertido s = tf - t, donde su forma integral es la de un
problema de Caputo con dato cero), y actualizacion relajada de los controles.

Salidas: resultados_48.json y figuras fig48_*.png en
Capitulo_IV/redaccion/Figuras/Capitulo4/Simulaciones (o en figuras/ del repositorio).
Uso:  python control_seiqrd.py
"""
import json
import time
from math import gamma
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

from caputo_pc import predictor_corrector

AQUI = Path(__file__).resolve().parent
_TESIS = AQUI.parents[1] / "Capitulo_IV" / "redaccion" / "Figuras" / "Capitulo4" / "Simulaciones"
# Dentro de la carpeta de la tesis se usa la carpeta de figuras del capitulo IV; en otro caso,
# la carpeta figuras/ del repositorio.
CARPETA = _TESIS if (AQUI.parents[1] / "Capitulo_IV" / "redaccion" / "Capitulo4_completo.tex").is_file() else AQUI.parent / "figuras"
CARPETA.mkdir(parents=True, exist_ok=True)

P = dict(lam=3.52, alp=1.7, bet=0.052, nu=2.0, xi=0.041, th=0.041, tau=0.2, dl=0.2, mu=0.0001)
V0 = np.array([38000.0, 2000.0, 1000.0, 3000.0, 50.0, 1000.0])
T0 = float(V0.sum())
TF = 60.0
CFG = dict(kq=1.0, b1=0.01, b2=0.01)     # se cambian en las pruebas de sensibilidad del costo
W = np.array([0.0, 0.25, 1.0, 0.10, 0.0, 0.0]) / T0      # pesos de S, E, I, Q, R, D en el costo
aE = P["bet"] + P["mu"]
aI = P["xi"] + P["nu"] + P["mu"] + P["tau"]
aQ = P["th"] + P["mu"] + P["dl"]


# ----------------------------------------------------------------------------- modelo
def campo(V, u1, u2):
    S, E, I, Q, R, D = V
    T = V.sum()
    if not np.isfinite(T) or T <= 0:
        raise ValueError(f"total no valido: {T}")
    C = P["alp"] * (1 - u1) * S * I / T
    KQ = CFG["kq"]
    q = P["nu"] + KQ * u2
    return np.array([P["lam"] - C - P["mu"] * S,
                     C - aE * E,
                     P["bet"] * E - (aI + KQ * u2) * I,
                     q * I - aQ * Q,
                     P["xi"] * I + P["th"] * Q - P["mu"] * R,
                     P["dl"] * Q + P["tau"] * I])


def grad_H(V, p, u1, u2):
    """grad_V H = grad_V L + J(V,u)^T p, con J la jacobiana del campo controlado."""
    S, E, I, Q, R, D = V
    T = V.sum()
    k = P["alp"] * (1 - u1)
    dC = -k * S * I / T ** 2 * np.ones(6)          # derivada de C respecto de E, Q, R, D
    dC[0] = k * I * (T - S) / T ** 2
    dC[2] = k * S * (T - I) / T ** 2
    pS, pE, pI, pQ, pR, pD = p
    KQ = CFG["kq"]
    lin = np.array([-P["mu"] * pS,
                    -aE * pE + P["bet"] * pI,
                    -(aI + KQ * u2) * pI + (P["nu"] + KQ * u2) * pQ + P["xi"] * pR + P["tau"] * pD,
                    -aQ * pQ + P["th"] * pR + P["dl"] * pD,
                    -P["mu"] * pR,
                    0.0])
    return W + (pE - pS) * dC + lin


def estado(u1, u2, phi, h):
    """Estado hacia adelante; u1, u2 son arreglos en la malla.
    Nota: el predictor (una correccion, esquema PECE) puede tomar valores negativos de I en el paso
    intermedio; los valores guardados son los corregidos. Con u = 0 y h = 0,025, I(60) difiere de
    LSODA (rtol 1e-10, atol 1e-8) en menos de 1e-3 personas con phi = 1."""
    N = int(round(TF / h))
    if len(u1) != N + 1 or len(u2) != N + 1:
        raise ValueError("los controles deben tener N + 1 nodos")
    f = lambda t, V: campo(V, u1[int(round(t / h))], u2[int(round(t / h))])
    t, Y = predictor_corrector(f, V0, TF, h, phi)
    return t, Y


def adjunto(Y, u1, u2, phi, h):
    """Adjunto en forma integral derecha, resuelto en el tiempo invertido s = tf - t."""
    N = len(Y) - 1

    def f(s, q):
        k = N - int(round(s / h))
        return grad_H(Y[k], q, u1[k], u2[k])
    _, Q = predictor_corrector(f, np.zeros(6), TF, h, phi)
    return Q[::-1]                                   # p en la malla t_0, ..., t_N


def costo(t, Y, u1, u2):
    B1, B2 = CFG["b1"], CFG["b2"]
    L = Y @ W + B1 / 2 * u1 ** 2 + B2 / 2 * u2 ** 2
    partes = {"E": np.trapezoid(W[1] * Y[:, 1], t), "I": np.trapezoid(W[2] * Y[:, 2], t),
              "Q": np.trapezoid(W[3] * Y[:, 3], t), "u1": np.trapezoid(B1 / 2 * u1 ** 2, t),
              "u2": np.trapezoid(B2 / 2 * u2 ** 2, t)}
    return float(np.trapezoid(L, t)), {k: float(v) for k, v in partes.items()}


def proyecciones(Y, p):
    S, I, T = Y[:, 0], Y[:, 2], Y.sum(axis=1)
    KQ, B1, B2 = CFG["kq"], CFG["b1"], CFG["b2"]
    z1 = P["alp"] * S * I * (p[:, 1] - p[:, 0]) / (B1 * T)
    z2 = KQ * I * (p[:, 2] - p[:, 3]) / B2
    return np.clip(z1, 0, 1), np.clip(z2, 0, 1), z1, z2


# ----------------------------------------------------------------------------- barrido
def barrido(phi, h, inicio=(0.0, 0.0), libres=(True, True), relaj=0.5, iter_max=300):
    if not (0 < relaj <= 1 and iter_max >= 1 and all(0 <= c <= 1 for c in inicio)):
        raise ValueError("relaj en (0,1], iter_max >= 1 e inicio en [0,1]^2")
    N = int(round(TF / h))
    u1 = np.full(N + 1, inicio[0] if libres[0] else 0.0)
    u2 = np.full(N + 1, inicio[1] if libres[1] else 0.0)
    t, Y = estado(u1, u2, phi, h)
    J, _ = costo(t, Y, u1, u2)
    hist = []
    for it in range(1, iter_max + 1):
        p = adjunto(Y, u1, u2, phi, h)
        v1, v2, _, _ = proyecciones(Y, p)
        if not libres[0]:
            v1 = np.zeros_like(v1)
        if not libres[1]:
            v2 = np.zeros_like(v2)
        residuo = max(np.abs(v1 - u1).max(), np.abs(v2 - u2).max())    # residuo sin relajar
        n1, n2 = u1 + relaj * (v1 - u1), u2 + relaj * (v2 - u2)
        du = max(np.abs(n1 - u1).max(), np.abs(n2 - u2).max())
        u1, u2 = n1, n2
        t, Yn = estado(u1, u2, phi, h)
        dV = np.abs(Yn - Y).max() / T0
        Jn, _ = costo(t, Yn, u1, u2)
        dJ = abs(Jn - J) / abs(Jn)
        Y, J = Yn, Jn
        hist.append([du, dV, dJ, residuo])
        if du <= 1e-5 and dV <= 1e-6 and dJ <= 1e-6 and residuo <= 1e-4:
            break
    p = adjunto(Y, u1, u2, phi, h)
    v1, v2, _, _ = proyecciones(Y, p)
    if not libres[0]:
        v1 = np.zeros_like(v1)
    if not libres[1]:
        v2 = np.zeros_like(v2)
    res_final = max(np.abs(v1 - u1).max(), np.abs(v2 - u2).max())   # residuo de la solucion devuelta
    Jf, partes = costo(t, Y, u1, u2)
    return dict(t=t, Y=Y, p=p, u1=u1, u2=u2, J=Jf, partes=partes, iter=it,
                convergio=bool(hist[-1][0] <= 1e-5 and hist[-1][1] <= 1e-6 and hist[-1][2] <= 1e-6
                               and hist[-1][3] <= 1e-4 and res_final <= 1e-4),
                residuo_final=float(res_final), hist=hist)


def resumen(r):
    t, Y = r["t"], r["Y"]
    k = int(np.argmax(Y[:, 2]))
    return {"J": r["J"], "partes": r["partes"], "iter": r["iter"], "convergio": r["convergio"],
            "residuo_final": r["residuo_final"] if r["residuo_final"] is None else float(r["residuo_final"]), "I60": float(Y[-1, 2]), "Q60": float(Y[-1, 3]),
            "E60": float(Y[-1, 1]), "nuevos_D": float(Y[-1, 5] - V0[5]),
            "int_I": float(np.trapezoid(Y[:, 2], t)),
            "maxI": [float(Y[k, 2]), float(t[k])],
            "u1_medio": float(np.trapezoid(r["u1"], t) / TF), "u2_medio": float(np.trapezoid(r["u2"], t) / TF),
            "min_comp": float(Y.min()), "min_T": float(Y.sum(axis=1).min()),
            # u1 en el tope (tolerancia 1e-4, la del residuo de proyeccion); minimo de u2 en los primeros 10 dias
            "u1_en_1_hasta": float(t[np.flatnonzero(r["u1"] >= 1 - 1e-4)].max()) if (r["u1"] >= 1 - 1e-4).any() else None,
            "u_inicial": [float(r["u1"][0]), float(r["u2"][0])],
            "u2_min_10d": ([float(r["u2"][t <= 10].min()), float(t[t <= 10][int(np.argmin(r["u2"][t <= 10]))])]
                           if r["u2"].any() else None)}


# ----------------------------------------------------------------------------- comprobaciones
def integral_frac(G, orden, h):
    """I^orden G en todos los nodos, con G lineal a trozos (pesos del corrector de caputo_pc)."""
    G = np.atleast_2d(np.asarray(G, dtype=float).T).T
    N = len(G) - 1
    k = np.arange(N + 2, dtype=float)
    kp, kp1 = k ** orden, k ** (orden + 1)
    c = h ** orden / gamma(orden + 2)
    out = np.zeros_like(G)
    for n in range(1, N + 1):
        a = np.empty(n + 1)
        a[0] = kp1[n - 1] - (n - 1 - orden) * kp[n]
        m = n - np.arange(1, n)
        a[1:n] = kp1[m + 1] + kp1[m - 1] - 2.0 * kp1[m]
        a[n] = 1.0
        out[n] = c * (a @ G[: n + 1])
    return out


def r0_control(c1, c2):
    return P["alp"] * P["bet"] * (1 - c1) / (aE * (aI + CFG["kq"] * c2))


def residuos(r, phi, h):
    """Residuo de las formas integrales del estado y del adjunto (en las dos, f en los valores guardados)."""
    Y, p, u1, u2 = r["Y"], r["p"], r["u1"], r["u2"]
    F = np.array([campo(Y[k], u1[k], u2[k]) for k in range(len(Y))])
    res_V = np.abs(Y - V0 - integral_frac(F, phi, h)).max() / T0
    G = np.array([grad_H(Y[k], p[k], u1[k], u2[k]) for k in range(len(Y))])
    q = p[::-1]
    res_p = np.abs(q - integral_frac(G[::-1], phi, h)).max() / np.abs(p).max()
    Tt = Y.sum(axis=1)
    g = P["lam"] - P["mu"] * (Tt - Y[:, 5])
    res_T = np.abs(Tt - T0 - integral_frac(g, phi, h)[:, 0]).max() / T0
    # traza terminal I^{1-phi}_{tf-} p, evaluada cerca de tf (en el tiempo invertido)
    if phi < 1:
        traza = integral_frac(q, 1 - phi, h)
        tr = {f"tf-{d}": float(np.abs(traza[int(round(d / h))]).max()) for d in (0.1, 1.0, 5.0)}
        tr["max_p"] = float(np.abs(p).max())
    else:
        tr = {"p(tf)": float(np.abs(p[-1]).max())}
    return {"estado": float(res_V), "adjunto": float(res_p), "balance_T": float(res_T), "traza_terminal": tr}


def gradiente(phi, h, u1, u2, direcciones, eps=1e-3):
    """Compara la derivada direccional de J por diferencias centradas con int dH/du . du dt."""
    t, Y = estado(u1, u2, phi, h)
    p = adjunto(Y, u1, u2, phi, h)
    S, I, T = Y[:, 0], Y[:, 2], Y.sum(axis=1)
    H1 = CFG["b1"] * u1 - (p[:, 1] - p[:, 0]) * P["alp"] * S * I / T
    H2 = CFG["b2"] * u2 + (p[:, 3] - p[:, 2]) * CFG["kq"] * I
    out = []
    for d1, d2 in direcciones:
        adj = float(np.trapezoid(H1 * d1 + H2 * d2, t))
        Jm = costo(t, estado(u1 - eps * d1, u2 - eps * d2, phi, h)[1], u1 - eps * d1, u2 - eps * d2)[0]
        Jp = costo(t, estado(u1 + eps * d1, u2 + eps * d2, phi, h)[1], u1 + eps * d1, u2 + eps * d2)[0]
        dif = (Jp - Jm) / (2 * eps)
        out.append({"adjunto": adj, "diferencias": float(dif), "error_abs": float(abs(adj - dif)),
                    "error_rel": float(abs(adj - dif) / max(abs(dif), 1e-14))})
    return out


def perturbaciones_factibles(r, phi, h, eps=0.02):
    """Cambio de J al mover el candidato en direcciones factibles (debe ser >= 0 salvo errores de malla)."""
    t, u1, u2 = r["t"], r["u1"], r["u2"]
    J0 = r["J"]
    out = {}
    for nombre, (a, b) in {"0-10": (0, 10), "20-30": (20, 30), "45-55": (45, 55)}.items():
        m = ((t >= a) & (t <= b)).astype(float)
        for c, signo in (("u1", 1), ("u1", -1), ("u2", 1), ("u2", -1)):
            v1, v2 = u1.copy(), u2.copy()
            if c == "u1":
                v1 = np.clip(u1 + signo * eps * m, 0, 1)
            else:
                v2 = np.clip(u2 + signo * eps * m, 0, 1)
            if np.abs(v1 - u1).max() + np.abs(v2 - u2).max() == 0:
                continue
            Jn = costo(t, estado(v1, v2, phi, h)[1], v1, v2)[0]
            out[f"{c}{'+' if signo > 0 else '-'}[{nombre}]"] = float(Jn - J0)
    # un solo nodo en los extremos: mide el defecto entre el gradiente continuo y el discreto
    for k, nom in ((0, "t=0"), (len(t) - 1, "t=tf")):
        for c in ("u1", "u2"):
            for signo in (1, -1):
                v1, v2 = u1.copy(), u2.copy()
                w = v1 if c == "u1" else v2
                w[k] = np.clip(w[k] + signo * eps, 0, 1)
                if np.abs(v1 - u1).max() + np.abs(v2 - u2).max() == 0:
                    continue
                Jn = costo(t, estado(v1, v2, phi, h)[1], v1, v2)[0]
                out[f"{c}{'+' if signo > 0 else '-'}[nodo {nom}]"] = float(Jn - J0)
    return out


def hamiltoniano(r):
    Y, p, u1, u2 = r["Y"], r["p"], r["u1"], r["u2"]
    L = Y @ W + CFG["b1"] / 2 * u1 ** 2 + CFG["b2"] / 2 * u2 ** 2
    H = L + np.array([p[k] @ campo(Y[k], u1[k], u2[k]) for k in range(len(Y))])
    return H


def ordinario(r):
    """phi = 1: estado con LSODA y el control del barrido interpolado linealmente."""
    from scipy.integrate import solve_ivp
    t, u1, u2 = r["t"], r["u1"], r["u2"]
    g = lambda s, V: campo(V, np.interp(s, t, u1), np.interp(s, t, u2))
    s = solve_ivp(g, (0, TF), V0, method="LSODA", rtol=1e-10, atol=1e-8, t_eval=t, max_step=0.05)
    if not s.success:
        raise RuntimeError(s.message)
    return float(np.abs(s.y.T - r["Y"]).max() / T0)


# ----------------------------------------------------------------------------- figuras
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 13,
    "axes.unicode_minus": True, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})
TINTA = "#191919"
COMA = FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ","))
MILES = FuncFormatter(lambda x, pos: (f"{x:,.0f}".replace(",", " ") if abs(x) >= 10000 else f"{x:g}".replace(".", ",")))
EST = {"sin": dict(color="#191919", ls=":", lw=1.8, label="Sin control"),
       "u1": dict(color="#f47230", ls=(0, (5, 2)), lw=1.8, marker="o", ms=5, mfc="white", markevery=(120, 240),
                  label="Solo prevención"),
       "u2": dict(color="#006b52", ls="-.", lw=1.8, label="Solo cuarentena"),
       "const": dict(color="#9b7ff5", ls=(0, (12, 4)), lw=2.0, label="Constantes"),   # morado claro: distinto del verde en gris
       "conj": dict(color="#257de0", ls="-", lw=2.2, label="Candidato conjunto")}
ORD = {1.0: dict(color="#257de0", ls="-", lw=2.0, label="$\\phi=1$"),
       0.70: dict(color="#f47230", ls=(0, (5, 2)), lw=2.0, label="$\\phi=0{,}70$")}


def fig_controles(cand, nombre):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.7))
    for phi, r in cand.items():
        ax[0].plot(r["t"], r["u1"], **ORD[phi])
        ax[1].plot(r["t"], r["u2"], **ORD[phi])
    for a, tit in zip(ax, ("Prevención $u_1$", "Paso a cuarentena $u_2$")):
        a.set_title(tit, fontsize=13, color=TINTA)
        a.set_xlim(0, TF)
        a.set_ylim(-0.03, 1.03)
        a.set_xlabel("Tiempo (días)")
        a.yaxis.set_major_formatter(COMA)
    ax[0].set_ylabel("Intensidad")
    ax[1].legend(loc="upper right", fontsize=12)
    fig.tight_layout()
    fig.savefig(CARPETA / nombre, dpi=300)
    plt.close(fig)


def fig_estrategias(estr, nombre):
    """Filas: E, I, Q, D; columnas: phi = 1 y phi = 0,70 (cada fila con la misma escala)."""
    from matplotlib.ticker import LogLocator, NullFormatter
    filas = [(1, "Expuestos $E$", False), (2, "Infectados $I$", True), (3, "En cuarentena $Q$", True),
             (5, "Fallecidos $D$", False)]
    fig, ax = plt.subplots(4, 2, figsize=(8, 10.8), sharey="row")
    for c, phi in enumerate((1.0, 0.70)):
        for fi, (j, tit, log) in enumerate(filas):
            a = ax[fi, c]
            for clave in ("sin", "u2", "const", "conj", "u1"):   # u1 al final: casi coincide con el candidato
                t, Y = estr[phi][clave]
                a.plot(t, Y[:, j], **EST[clave])
            f = "1" if phi == 1 else "0{,}70"
            a.set_title(f"{tit}, $\\phi={f}$", fontsize=13, color=TINTA)
            a.set_xlim(0, TF)
            if log:
                a.set_yscale("log")
                a.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
                a.yaxis.set_major_formatter(MILES)
                a.yaxis.set_minor_formatter(NullFormatter())
            else:
                from matplotlib.ticker import MaxNLocator
                a.yaxis.set_major_locator(MaxNLocator(6))
                a.yaxis.set_major_formatter(MILES)
            if fi == 3:
                a.set_xlabel("Tiempo (días)")
        for fi, (_, _, log) in enumerate(filas):
            ax[fi, 0].set_ylabel("Personas (escala log.)" if log else "Personas")
    h, l = ax[0, 0].get_legend_handles_labels()
    orden = [l.index(EST[k]["label"]) for k in ("sin", "u1", "u2", "const", "conj")]
    h, l = [h[i] for i in orden], [l[i] for i in orden]
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=13, handlelength=3.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.065, 1, 1))
    fig.savefig(CARPETA / nombre, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------- principal
if __name__ == "__main__":
    from scipy.optimize import minimize
    reloj = time.time()
    H_FINO, H_MEDIO = 0.025, 0.05
    res = {"parametros": {"tf": TF, **CFG, "pesos_por_T0": (W * T0).tolist(), "T0": T0}}
    cand, estr = {}, {}
    for phi in (1.0, 0.70):
        clave = f"phi={phi}"
        R = res[clave] = {}
        # 1) candidato conjunto en tres mallas
        sol = {}
        R["mallas"] = {}
        for h in (0.1, 0.05, 0.025):
            r = sol[h] = barrido(phi, h)
            R["mallas"][str(h)] = resumen(r)
            if phi == 1.0:
                Hh = hamiltoniano(r)
                R["mallas"][str(h)]["H_variacion_rel"] = float((Hh.max() - Hh.min()) / abs(Hh.mean()))
            print(f"phi={phi} h={h}: J={r['J']:.6f} iter={r['iter']} conv={r['convergio']} ({time.time() - reloj:.0f} s)")

        def dif(hg, hf):
            a, b = sol[hg], sol[hf]
            s = int(round(hg / hf))
            m1 = a["t"] >= 1.0
            return {"u1_desde_dia1": float(np.abs(a["u1"] - b["u1"][::s])[m1].max()),
                    "u2_desde_dia1": float(np.abs(a["u2"] - b["u2"][::s])[m1].max()),
                    "dif_u2_t0": float(abs(a["u2"][0] - b["u2"][0])),
                    "u1": float(np.abs(a["u1"] - b["u1"][::s]).max()),
                    "u2": float(np.abs(a["u2"] - b["u2"][::s]).max()),
                    "V_rel": float(np.abs(a["Y"] - b["Y"][::s]).max() / T0),
                    "J_rel": float(abs(a["J"] - b["J"]) / b["J"])}
        R["dif_mallas"] = {"0.1-0.05": dif(0.1, 0.05), "0.05-0.025": dif(0.05, 0.025)}
        r = cand[phi] = sol[H_FINO]
        # 2) arranques
        R["arranques"] = {}
        for ini in ((0.5, 0.5), (1.0, 1.0)):
            ra = barrido(phi, H_FINO, inicio=ini)
            R["arranques"][str(ini)] = {"J": ra["J"], "iter": ra["iter"], "convergio": ra["convergio"],
                                        "dif_u": float(max(np.abs(ra["u1"] - r["u1"]).max(),
                                                           np.abs(ra["u2"] - r["u2"]).max()))}
        # 3) comprobaciones
        R["residuos"] = residuos(r, phi, H_FINO)
        t = r["t"]
        N = len(t) - 1
        uc = np.full(N + 1, 0.5)
        bump = np.exp(-((t - 20) / 5) ** 2)
        R["gradiente_u05"] = gradiente(phi, H_FINO, uc, uc, [(bump, 0 * bump), (0 * bump, bump), (np.ones(N + 1), np.ones(N + 1))])
        R["perturbaciones"] = perturbaciones_factibles(r, phi, H_FINO)
        if phi == 1.0:
            Hh = hamiltoniano(r)
            R["hamiltoniano"] = {"medio": float(Hh.mean()), "variacion_rel": float((Hh.max() - Hh.min()) / abs(Hh.mean()))}
            R["dif_LSODA"] = ordinario(r)
        # 4) estrategias de comparacion
        cero = np.zeros(N + 1)
        tt, Y0c = estado(cero, cero, phi, H_FINO)
        r1 = barrido(phi, H_FINO, libres=(True, False))
        r2 = barrido(phi, H_FINO, libres=(False, True))

        def Jconst(c):
            a, b = np.full(N + 1, c[0]), np.full(N + 1, c[1])
            return costo(tt, estado(a, b, phi, H_FINO)[1], a, b)[0]
        x0 = [float(np.trapezoid(r["u1"], tt) / TF), float(np.trapezoid(r["u2"], tt) / TF)]   # promedios del candidato
        oc = minimize(Jconst, x0=x0, bounds=[(0, 1), (0, 1)], method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-9})
        if not oc.success:
            raise RuntimeError(f"L-BFGS-B no convergio: {oc.message}")
        c1, c2 = oc.x
        a, b = np.full(N + 1, c1), np.full(N + 1, c2)
        Yc = estado(a, b, phi, H_FINO)[1]
        rc = dict(t=tt, Y=Yc, u1=a, u2=b, J=costo(tt, Yc, a, b)[0], partes=costo(tt, Yc, a, b)[1],
                  iter=oc.nit, convergio=bool(oc.success), residuo_final=None)
        rs = dict(t=tt, Y=Y0c, u1=cero, u2=cero, J=costo(tt, Y0c, cero, cero)[0],
                  partes=costo(tt, Y0c, cero, cero)[1], iter=0, convergio=True, residuo_final=0.0)
        R["estrategias"] = {"sin": resumen(rs), "u1": resumen(r1), "u2": resumen(r2),
                            "const": {**resumen(rc), "c1": float(c1), "c2": float(c2),
                                      "R0_const": float(r0_control(c1, c2))},
                            "conj": resumen(r)}
        # comprobacion de malla para las estrategias de una sola intervencion (h = 0,05)
        r1m = barrido(phi, H_MEDIO, libres=(True, False))
        r2m = barrido(phi, H_MEDIO, libres=(False, True))
        cm = sol[H_MEDIO]
        R["estrategias_h0.05"] = {"u1": resumen(r1m), "u2": resumen(r2m), "conj": resumen(cm)}
        estr[phi] = {k: (v["t"], v["Y"]) for k, v in (("sin", rs), ("u1", r1), ("u2", r2), ("const", rc), ("conj", r))}
        # 5) sensibilidad a kq y a los pesos b (malla media)
        R["sens_costo"] = {}
        base = dict(CFG)
        for nom, cambio in (("kq=0.5", dict(kq=0.5)), ("kq=2", dict(kq=2.0)),
                            ("b1x0.5", dict(b1=0.005)), ("b1x2", dict(b1=0.02)),
                            ("b2x0.5", dict(b2=0.005)), ("b2x2", dict(b2=0.02))):
            CFG.update(cambio)
            try:
                rr = barrido(phi, H_MEDIO)
                R["sens_costo"][nom] = resumen(rr)
            finally:
                CFG.clear()
                CFG.update(base)
        R["sens_costo"]["base_h0.05"] = R["mallas"]["0.05"]
        print(f"  phi={phi} listo ({time.time() - reloj:.0f} s)")
    res["R0_sin_control"] = float(r0_control(0, 0))
    res["R0_max_control"] = float(r0_control(1, 1))
    (AQUI / "resultados_48.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    fig_controles(cand, "fig48_controles.png")
    fig_estrategias(estr, "fig48_estrategias.png")
    print(f"Listo en {time.time() - reloj:.0f} s")
