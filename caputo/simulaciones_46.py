"""Simulaciones de la seccion 4.6 (modelo SEIQRD de Bhatter et al., 2025).

Partes:
  A. Modelo ordinario (phi = 1) con T = suma de los seis grupos: LSODA y comprobacion con RK4.
  B. Comprobacion de las figuras 3, 7 y 8 del articulo: T = suma frente a T fijo = 280 000 000.
  C. Caputo--Fabrizio con M = 1: rama con salto (desde W0) frente a la formulacion modificada
     (desde V0), con la ecuacion reducida (I - aJ) V' = b Xi y una comprobacion con la regla del
     trapecio aplicada directamente a la forma integral.
  D. Pruebas del metodo predictor--corrector (soluciones exactas y phi = 1 frente a LSODA).
  E. Derivada de Caputo con phi = 1; 0,95; 0,85; 0,70 y 0,55: predictor--corrector, refinamiento
     de malla, metricas a 60 y 400 dias y figuras.

Las figuras se guardan en Capitulo_IV/redaccion/Figuras/Capitulo4/Simulaciones (PNG, 300 dpi),
o en la carpeta figuras/ del repositorio si no existe la carpeta de la tesis.
Uso:  python simulaciones_46.py
"""
import json
import sys
import time
from math import gamma
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from caputo_pc import predictor_corrector

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent / "comparacion_caputo_fabrizio"))
import modelos_cf as cf  # noqa: E402

_TESIS = AQUI.parents[1] / "Capitulo_IV" / "redaccion" / "Figuras" / "Capitulo4" / "Simulaciones"
# Dentro de la carpeta de la tesis se usa la carpeta de figuras del capitulo IV; en otro caso,
# la carpeta figuras/ del repositorio.
CARPETA = _TESIS if (AQUI.parents[1] / "Capitulo_IV" / "redaccion" / "Capitulo4_completo.tex").is_file() else AQUI.parent / "figuras"
CARPETA.mkdir(parents=True, exist_ok=True)

lam, alp, bet, nu, xi, th, tau, dl, mu = 3.52, 1.7, 0.052, 2.0, 0.041, 0.041, 0.2, 0.2, 0.0001
V0 = np.array([38000.0, 2000.0, 1000.0, 3000.0, 50.0, 1000.0])
TF = 400.0
NOMBRES = ["Susceptibles $S$", "Expuestos $E$", "Infectados $I$",
           "En cuarentena $Q$", "Recuperados $R$", "Fallecidos $D$"]
TOL = dict(method="LSODA", rtol=1e-10, atol=1e-8)

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
    "axes.unicode_minus": True, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})
TINTA = "#191919"
from matplotlib.ticker import FuncFormatter
COMA = FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ","))


def campo(V, T_fijo=None):
    S, E, I, Q, R, D = V
    T = V.sum() if T_fijo is None else T_fijo
    inc = alp * S * I / T
    return np.array([lam - inc - mu * S,
                     inc - (bet + mu) * E,
                     bet * E - (xi + nu + mu + tau) * I,
                     nu * I - (th + mu + dl) * Q,
                     xi * I + th * Q - mu * R,
                     dl * Q + tau * I])


def ordinario(t_eval, T_fijo=None, y0=V0):
    s = solve_ivp(lambda t, V: campo(V, T_fijo), (0, t_eval[-1]), y0, t_eval=t_eval, **TOL)
    if not s.success:
        raise RuntimeError(s.message)
    return s.y.T


def rk4(h, tf=TF):
    n = int(round(tf / h)); Y = np.zeros((n + 1, 6)); Y[0] = V0
    for j in range(n):
        y = Y[j]
        k1 = campo(y); k2 = campo(y + h / 2 * k1); k3 = campo(y + h / 2 * k2); k4 = campo(y + h * k3)
        Y[j + 1] = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.arange(n + 1) * h, Y


def metricas(t, Y):
    """Valores a 60 y 400 dias, maximo de Q y de R con su dia."""
    out = {}
    for dia in (60, 400):
        k = int(np.argmin(np.abs(t - dia)))
        assert abs(t[k] - dia) < 1e-9, f"la malla no contiene el dia {dia}"
        out[f"t{dia}"] = Y[k].tolist()
        out[f"T{dia}"] = float(Y[k].sum())
    for i, nom in ((3, "Q"), (4, "R"), (2, "I"), (1, "E")):
        k = int(np.argmax(Y[:, i]))
        out[f"max{nom}"] = [float(Y[k, i]), float(t[k])]
    return out


# los parametros deben ser los mismos que en modelos_cf.py
assert np.allclose(cf.V0, V0) and np.allclose(campo(V0), cf.Xi(V0))
assert np.allclose(campo(V0 * 0.9 + 3.0), cf.Xi(V0 * 0.9 + 3.0))

resultados = {}
reloj = time.time()

# ---------------------------------------------------------------- A. ordinario
print("A. Modelo ordinario")
t_ref = np.round(np.arange(0, TF + 1e-9, 0.01), 10)
Yord = ordinario(t_ref)
resultados["ordinario"] = metricas(t_ref, Yord)
dif_rk = {}
for h in (0.02, 0.01):
    th_, Yr = rk4(h)
    idx = np.searchsorted(t_ref, np.round(th_, 10))
    dif_rk[str(h)] = float(np.max(np.abs(Yr - Yord[idx])) / np.max(np.abs(Yord)))
resultados["ordinario"]["rk4_vs_lsoda_rel"] = dif_rk
Tt = Yord.sum(axis=1)
res_T = Tt - Tt[0] - np.concatenate([[0], np.cumsum(0.5 * 0.01 * ((lam - mu * (Tt - Yord[:, 5]))[1:] + (lam - mu * (Tt - Yord[:, 5]))[:-1]))])
resultados["ordinario"]["balance_T"] = float(np.abs(res_T).max())
resultados["ordinario"]["pendientes_iniciales"] = campo(V0).tolist()
k1 = int(round(1 / 0.01)); k2 = int(round(2 / 0.01))
resultados["ordinario"]["I_1dia_2dias"] = [float(Yord[k1, 2]), float(Yord[k2, 2])]
for clave in ("t60", "t400"):
    print(f"   {clave}: " + ", ".join(f"{v:.2f}" for v in resultados['ordinario'][clave]))
print(f"   max Q = {resultados['ordinario']['maxQ']}, max R = {resultados['ordinario']['maxR']}")
print(f"   RK4 frente a LSODA (relativa): {dif_rk};  balance de T: {resultados['ordinario']['balance_T']:.2e}")

# Las figuras se guardan de dos en dos (pares de grupos), para que cada grafico se vea grande.
PARES = ((0, 1, "SE"), (2, 3, "IQ"), (4, 5, "RD"))
plt.rcParams["font.size"] = 11.5


def guardar(fig, nombre):
    fig.savefig(CARPETA / nombre, dpi=300)
    plt.close(fig)


for i, j, suf in PARES:
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
    for a, k in zip(ax, (i, j)):
        a.plot(t_ref, Yord[:, k], color="#257de0", lw=2)
        a.set_title(NOMBRES[k], fontsize=12, color=TINTA)
        a.set_xlim(0, TF)
        a.set_xlabel("Tiempo (días)")
        a.set_ylabel("Personas")
    fig.tight_layout()
    guardar(fig, f"fig46_ordinario_{suf}.png")

# ---------------------------------------------------- B. figuras publicadas
print("B. Figuras publicadas (phi = 1)")
Yfijo = ordinario(t_ref, T_fijo=280_000_000.0)
k400 = len(t_ref) - 1
resultados["figuras_publicadas"] = {
    "T_suma": {"S400": float(Yord[k400, 0]), "R400": float(Yord[k400, 4]), "D400": float(Yord[k400, 5]),
               "maxR": resultados["ordinario"]["maxR"]},
    "T_fijo": {"S400": float(Yfijo[k400, 0]), "R400": float(Yfijo[k400, 4]), "D400": float(Yfijo[k400, 5]),
               "maxR": [float(Yfijo[:, 4].max()), float(t_ref[Yfijo[:, 4].argmax()])]},
}
sol = solve_ivp(lambda t, V: campo(V), (0, TF), V0, method="DOP853", rtol=1e-12, atol=1e-10)
sol2 = solve_ivp(lambda t, V: campo(V, 280_000_000.0), (0, TF), V0, method="DOP853", rtol=1e-12, atol=1e-10)
for s_ in (sol, sol2):
    if not s_.success or abs(s_.t[-1] - TF) > 1e-9:
        raise RuntimeError("DOP853 no llego al dia 400")
resultados["figuras_publicadas"]["DOP853_suma"] = sol.y[:, -1].tolist()
resultados["figuras_publicadas"]["DOP853_fijo"] = sol2.y[:, -1].tolist()
print("   ", json.dumps(resultados["figuras_publicadas"], indent=1)[:900])

# ------------------------------------------------------- C. Caputo--Fabrizio
print("C. Caputo--Fabrizio")
resultados["cf"] = {}
t_cf = np.round(np.concatenate([np.arange(0, 3, 0.001), np.arange(3, TF + 1e-9, 0.01)]), 10)
t_cf = np.unique(t_cf)
curvas_cf = {}
for phi in (0.85, 0.70, 0.55):
    a, b = cf.coef(phi)
    Yc = cf.corregido(phi, t_cf).T
    Ys, W0 = cf.articulo(phi, t_cf)
    Ys = Ys.T
    curvas_cf[phi] = (Yc, Ys)
    sv = lambda Y: min(np.linalg.svd(np.eye(6) - a * cf.Jac(v), compute_uv=False).min() for v in Y)
    _, Ytr = cf.articulo_integral_directo(phi, 0.01, 60.0)
    k60 = int(np.argmin(np.abs(t_cf - 60)))
    resultados["cf"][str(phi)] = {
        "W0": W0.tolist(),
        "residuo_W0": float(np.abs(W0 - a * cf.Xi(W0) - V0).max()),
        "C_t60": Yc[k60].tolist(), "C_t400": Yc[-1].tolist(),
        "salto_t60": Ys[k60].tolist(), "salto_t400": Ys[-1].tolist(),
        "min_T": [float(Yc.sum(axis=1).min()), float(Ys.sum(axis=1).min())],
        "min_valor_singular": [float(sv(Yc)), float(sv(Ys))],
        "trapecio_vs_lsoda_salto_t60": float(np.abs(Ytr.T[-1] - Ys[k60]).max()),
        # incluye t = 0+, donde la rama con salto vale W0 y la modificada V0
        "maxdif_I_D": np.abs(Yc[:, [2, 5]] - Ys[:, [2, 5]]).max(axis=0).tolist(),
    }
    print(f"   phi={phi}: W0_I={W0[2]:.4f}  D400 C={Yc[-1,5]:.2f} salto={Ys[-1,5]:.2f}"
          f"  trapecio-LSODA(t=60)={resultados['cf'][str(phi)]['trapecio_vs_lsoda_salto_t60']:.2e}")

phi = 0.70
Yc, Ys = curvas_cf[phi]
Yo_cf = ordinario(t_cf)
COL = {"ord": "#191919", "salto": "#f47230", "C": "#257de0"}
for i, nom, suf in ((2, "Infectados $I$", "I"), (5, "Fallecidos $D$", "D")):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.9))
    for col, lim in enumerate((3, TF)):
        a = ax[col]
        m = t_cf <= lim
        a.plot(t_cf[m], Yo_cf[m, i], color=COL["ord"], lw=1.4, ls="--", label="Ordinario ($\\phi=1$)")
        a.plot(t_cf[m], Yc[m, i], color=COL["C"], lw=2, label="Formulación modificada (desde $V_0$)")
        a.plot(t_cf[m][1:], Ys[m][1:, i], color=COL["salto"], lw=2, ls="-.", label="Rama con salto (desde $W_0$)")
        if col == 0:
            a.plot([0], [V0[i]], "o", ms=6, mfc="white", mec=COL["salto"], mew=1.5, zorder=5)
            a.plot([0], [Ys[0, i]], "o", ms=6, color=COL["salto"], zorder=5)
        a.xaxis.set_major_formatter(COMA)
        a.set_xlim(-0.05 if col == 0 else -4, lim)
        a.set_title(f"{nom}, primeros 3 días" if col == 0 else f"{nom}, 400 días", fontsize=12, color=TINTA)
        a.set_xlabel("Tiempo (días)")
    ax[0].set_ylabel("Personas")
    h_, l_ = ax[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, fontsize=10, handlelength=3)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    guardar(fig, f"fig46_cf_{suf}.png")

# ------------------------------------------------- D. pruebas del metodo PC
print("D. Pruebas del predictor-corrector")


def mittag_leffler(z, a):
    return sum(z ** k / gamma(a * k + 1) for k in range(int(170 / a)))


pruebas = {"potencia": {}, "mittag": {}}
for phi_ in (0.55, 0.70, 0.85):
    err = []
    for h in (0.02, 0.01, 0.005):
        t, Y = predictor_corrector(lambda t, y: np.array([gamma(1 + phi_)]), 0.0, 1.0, h, phi_)
        err.append(float(np.max(np.abs(Y[:, 0] - t ** phi_))))
    pruebas["potencia"][str(phi_)] = err
for phi_ in (0.55, 0.70, 0.85, 1.0):
    err = []
    for h in (0.02, 0.01, 0.005):
        t, Y = predictor_corrector(lambda t, y: -y, 1.0, 2.0, h, phi_)
        ex = np.array([mittag_leffler(-(ti ** phi_), phi_) for ti in t])
        err.append(float(np.max(np.abs(Y[:, 0] - ex))))
    pruebas["mittag"][str(phi_)] = err
t, Y = predictor_corrector(lambda t, V: campo(V), V0, 60.0, 0.01, 1.0)
ref = ordinario(np.round(t, 10))
pruebas["seiqrd_phi1_rel"] = float(np.max(np.abs(Y - ref)) / np.max(np.abs(ref)))
resultados["pruebas_pc"] = pruebas
for k_, v_ in pruebas.items():
    print("  ", k_, v_)

# ----------------------------------------------------- E. Caputo, varios ordenes
print("E. Caputo con varios ordenes")
ORDENES = (1.0, 0.95, 0.85, 0.70, 0.55)
resultados["caputo"] = {}
curvas = {}
for phi_ in ORDENES:
    sols = {}
    for h in (0.1, 0.05, 0.025, 0.0125):
        t, Y = predictor_corrector(lambda t, V: campo(V), V0, TF, h, phi_)
        sols[h] = (t, Y)
    t4, Y4 = sols[0.0125]
    t1, Y1 = sols[0.1]
    t2, Y2 = sols[0.05]
    t3, Y3 = sols[0.025]
    d12 = float(np.max(np.abs(Y1 - Y2[::2])))
    d23 = float(np.max(np.abs(Y2 - Y3[::2])))
    # cocientes empiricos con los mismos nodos (los de h = 0,1) para las tres parejas
    c12 = np.max(np.abs(Y1 - Y2[::2])); c23 = np.max(np.abs(Y2[::2] - Y3[::4])); c34 = np.max(np.abs(Y3[::4] - Y4[::8]))
    # diferencia en las cifras que se publican (t = 60 y 400) entre h = 0.05 y 0.025
    k60a, k60b = int(round(60 / 0.05)), int(round(60 / 0.025))
    pub = float(max(np.abs(Y2[k60a] - Y3[k60b]).max(), np.abs(Y2[-1] - Y3[-1]).max()))
    k60c = int(round(60 / 0.0125))
    pub2 = float(max(np.abs(Y3[k60b] - Y4[k60c]).max(), np.abs(Y3[-1] - Y4[-1]).max()))
    d34 = float(np.max(np.abs(Y3 - Y4[::2])))
    d34_dia1 = float(np.max(np.abs(Y3 - Y4[::2])[t3 > 1]))   # despues del primer dia
    met = metricas(t4, Y4)
    met.update({"dif_h0025_h00125": d34, "dif_h0025_h00125_despues_dia1": d34_dia1, "dif_publicadas_fina": pub2})
    if phi_ == 1.0:
        met["pc_vs_lsoda_t60_t400"] = [float(np.abs(Y4[k60c] - Yord[6000]).max()), float(np.abs(Y4[-1] - Yord[-1]).max())]
    met.update({"dif_h01_h005": d12, "dif_h005_h0025": d23,
                "cocientes_empiricos_nodos_h01": [float(np.log2(c12 / c23)), float(np.log2(c23 / c34))], "dif_publicadas": pub,
                "min_comp": float(min(Y.min() for _, Y in sols.values())),
                "min_T": float(min(Y.sum(axis=1).min() for _, Y in sols.values()))})
    resultados["caputo"][str(phi_)] = met
    curvas[phi_] = (t4, Y4)
    print(f"   phi={phi_}: D400={Y4[-1,5]:.2f} R400={Y4[-1,4]:.2f} maxQ={met['maxQ']}  "
          f"dif h: {d12:.3e}, {d23:.3e}, {d34:.3e}  cocientes {met['cocientes_empiricos_nodos_h01']}  pub {pub:.3e} {pub2:.3e}  ({time.time()-reloj:.0f} s)")

# colores categoricos distintos (paleta validada para daltonismo) y ademas trazos distintos
AZULES = {1.0: "#257de0", 0.95: "#f47230", 0.85: "#00b894", 0.70: "#6a4ce2", 0.55: "#ec4647"}
ESTILO = {1.0: "-", 0.95: (0, (9, 2.5)), 0.85: (0, (4, 2)), 0.70: "-.", 0.55: ":"}


def etiqueta(p):
    return "$\\phi=1$" if p == 1.0 else f"$\\phi={p:.2f}$".replace(".", "{,}")


for base, lim in (("fig46_caputo", TF), ("fig46_caputo_inicio", 10.0)):
    for i, j, suf in PARES:
        fig, ax = plt.subplots(1, 2, figsize=(8, 3.8))
        for a, k in zip(ax, (i, j)):
            for p in ORDENES:
                t3, Y3 = curvas[p]
                m = t3 <= lim
                a.plot(t3[m], Y3[m, k], color=AZULES[p], ls=ESTILO[p], lw=1.9, label=etiqueta(p))
            a.set_title(NOMBRES[k], fontsize=12, color=TINTA)
            a.set_xlim(0, lim)
            a.set_xlabel("Tiempo (días)")
            a.set_ylabel("Personas")
        h_, l_ = ax[0].get_legend_handles_labels()
        fig.legend(h_, l_, loc="lower center", ncol=5, fontsize=11, handlelength=4)
        fig.tight_layout(rect=(0, 0.08, 1, 1))
        guardar(fig, f"{base}_{suf}.png")

(AQUI / "resultados_46.json").write_text(json.dumps(resultados, indent=1), encoding="utf-8")
print(f"Listo en {time.time()-reloj:.0f} s. Figuras en {CARPETA}")
