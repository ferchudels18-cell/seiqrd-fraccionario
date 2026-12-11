"""Escenarios de la seccion 4.7: interaccion entre variables y efecto de los parametros.

Se cambia un parametro (o el dato inicial) cada vez y se dejan los demas como en el articulo
(Bhatter et al., 2025, tabla 1, p. 497; datos de la p. 501). Ordenes: phi = 1 y phi = 0,70.

Grupos de escenarios:
  alfa   alpha = 1,36; 1,70; 2,04 (menos 20 %, referencia, mas 20 %)
  nu     nu = 1; 2; 3
  I0     I0 = 500; 1000; 1500, con S0 ajustado para conservar T0 = 45 050
  theta  theta = 0,0205; 0,041; 0,082 (mitad, referencia, doble)
  umbral dato cercano al equilibrio P0 = (lambda/mu, 0, 0, 0, 0, 0) con 10 infectados y
         alpha = 0,8; 1 y 1,2 veces alpha_c = a_E a_I / beta (R0 = 0,8; 1 y 1,2)

Metricas: R0 (formula y radio espectral de F V^-1), Re(t) = R0 S/T al inicio y a los 400 dias
(y el dia en que baja de 1, si empieza en 1 o mas), maximo de E y su dia, integrales de I y Q en
[0, 400] (persona-dias; con phi = 1, I se integra como septimo estado del sistema; Q y el caso
phi = 0,70, con la regla del trapecio), D(400) - D0, R(400), E, I y Q a los 400 dias.
Controles extra: integral fraccionaria de D, horizonte de 800 dias con phi = 0,70 y cruce de
las curvas con I0 = 500 y 1500.
phi = 1: solve_ivp (LSODA, rtol 1e-10, atol 1e-8).  phi = 0,70: predictor-corrector, h = 0,025,
repetido con h = 0,0125 para medir el cambio de las metricas.
Comprobaciones: radio espectral frente a la formula; en el grupo umbral, fase inicial frente al
sistema linealizado del bloque infectado en [0, 50] y pendiente de log I (dias 50 a 150, phi = 1)
frente al valor propio dominante.

Figuras (PNG, 300 dpi) en Capitulo_IV/redaccion/Figuras/Capitulo4/Simulaciones (o en figuras/ del repositorio):
  fig47_alfa_nu.png (completa) y, por variable con phi = 1 y 0,70 lado a lado,
  fig47_I0_{E,I,Q}.png, fig47_theta_{Q,R,D}.png y fig47_umbral_{E,I,Q}.png
Resultados numericos: resultados_47.json
Convencion: derivada de Caputo con escala temporal de referencia de un dia; los coeficientes
conservan sus valores numericos al cambiar phi (tasas en dia^-phi y lambda en personas dia^-phi).
Los dias de cruce se interpolan linealmente entre instantes calculados; los maximos y minimos son
nodos de la malla, y se marca cuando caen en el extremo del intervalo (no son maximos interiores).
Uso:  python escenarios_47.py
"""
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from math import gamma

from matplotlib.ticker import FuncFormatter
from scipy.integrate import solve_ivp

from caputo_pc import predictor_corrector

AQUI = Path(__file__).resolve().parent
_TESIS = AQUI.parents[1] / "Capitulo_IV" / "redaccion" / "Figuras" / "Capitulo4" / "Simulaciones"
# Dentro de la carpeta de la tesis se usa la carpeta de figuras del capitulo IV; en otro caso,
# la carpeta figuras/ del repositorio.
CARPETA = _TESIS if (AQUI.parents[1] / "Capitulo_IV" / "redaccion" / "Capitulo4_completo.tex").is_file() else AQUI.parent / "figuras"
CARPETA.mkdir(parents=True, exist_ok=True)
CARPETA.mkdir(parents=True, exist_ok=True)

BASE = dict(lam=3.52, alp=1.7, bet=0.052, nu=2.0, xi=0.041, th=0.041, tau=0.2, dl=0.2, mu=0.0001)
V0 = np.array([38000.0, 2000.0, 1000.0, 3000.0, 50.0, 1000.0])
TF = 400.0
H, H_FINO = 0.025, 0.0125
PHIS = (1.0, 0.70)


def campo(V, p):
    S, E, I, Q, R, D = V
    T = V.sum()
    if not np.isfinite(T) or T <= 0:
        raise ValueError(f"total no valido: {T}")
    inc = p["alp"] * S * I / T
    return np.array([p["lam"] - inc - p["mu"] * S,
                     inc - (p["bet"] + p["mu"]) * E,
                     p["bet"] * E - (p["xi"] + p["nu"] + p["mu"] + p["tau"]) * I,
                     p["nu"] * I - (p["th"] + p["mu"] + p["dl"]) * Q,
                     p["xi"] * I + p["th"] * Q - p["mu"] * R,
                     p["dl"] * Q + p["tau"] * I])


def tasas(p):
    return p["mu"] + p["bet"], p["xi"] + p["nu"] + p["mu"] + p["tau"], p["th"] + p["mu"] + p["dl"]


def r0(p):
    aE, aI, _ = tasas(p)
    return p["alp"] * p["bet"] / (aE * aI)


def matrices_FV(p):
    """F y V del bloque (E, I, Q) en P0, con S*/T* = 1 (ver seccion 4.4)."""
    aE, aI, aQ = tasas(p)
    F = np.array([[0, p["alp"], 0], [0, 0, 0], [0, 0, 0]], dtype=float)
    Vm = np.array([[aE, 0, 0], [-p["bet"], aI, 0], [0, -p["nu"], aQ]])
    return F, Vm


def radio_espectral(p):
    F, Vm = matrices_FV(p)
    return float(max(abs(np.linalg.eigvals(F @ np.linalg.inv(Vm)))))


def simular(p, y0, phi, h=H, tf=TF):
    """Devuelve (t, Y, J): J es la integral de I en [0, tf]. Con phi = 1 se calcula como septimo
    estado J' = I, J(0) = 0 (fuera del total T); con phi < 1, con la regla del trapecio."""
    y0 = np.array(y0, dtype=float, copy=True)
    n = int(round(tf / h))
    if n < 1 or abs(tf / h - n) > 1e-8:
        raise ValueError("tf/h debe ser entero")
    t = np.arange(n + 1) * h
    if phi == 1.0:
        aum = lambda tt, Z: np.append(campo(Z[:6], p), Z[2])
        s = solve_ivp(aum, (0, tf), np.append(y0, 0.0), t_eval=t, method="LSODA", rtol=1e-10, atol=1e-8)
        if not s.success:
            raise RuntimeError(s.message)
        return t, s.y.T[:, :6].copy(), float(s.y[6, -1])
    t2, Y = predictor_corrector(lambda tt, V: campo(V, p), y0, tf, h, phi)
    assert np.allclose(t2, t, rtol=0, atol=1e-9)
    return t2, Y, float(np.trapezoid(Y[:, 2], t2))


def primer_cruce(t, d, descendente=False):
    """Primer cruce de d por cero, interpolado linealmente.
    descendente=True: primer tramo con d[k] >= 0 > d[k+1] (paso de >= 0 a negativo).
    Si no: primer cambio de signo entre valores no nulos consecutivos (se ignoran los ceros
    iniciales y los toques sin cambio de signo); si entre ellos hay ceros, se da el primero."""
    if descendente:
        for k in range(len(d) - 1):
            a, b = d[k], d[k + 1]
            if a >= 0 > b:
                return float(t[k] + a * (t[k + 1] - t[k]) / (a - b))
        return None
    nz = np.flatnonzero(d != 0)
    for i, j in zip(nz[:-1], nz[1:]):
        if np.sign(d[i]) != np.sign(d[j]):
            if j > i + 1:
                return float(t[i + 1])
            return float(t[i] + d[i] * (t[j] - t[i]) / (d[i] - d[j]))
    return None


def metricas(t, Y, y0, p):
    kE = int(np.argmax(Y[:, 1]))
    re = r0(p) * Y[:, 0] / Y.sum(axis=1)          # R0 * S/T: numero reproductivo efectivo
    return {
        "Re0": float(re[0]), "Re400": float(re[-1]),
        "dia_Re_bajo_1": primer_cruce(t, re - 1.0, descendente=True) if re[0] >= 1.0 else None,
        "maxE": [float(Y[kE, 1]), float(t[kE])], "maxE_en_borde": bool(kE in (0, len(t) - 1)),
        "int_I": float(np.trapezoid(Y[:, 2], t)),
        "int_Q": float(np.trapezoid(Y[:, 3], t)),
        "nuevos_D": float(Y[-1, 5] - y0[5]),
        "R400": float(Y[-1, 4]),
        "E400": float(Y[-1, 1]), "I400": float(Y[-1, 2]), "Q400": float(Y[-1, 3]),
        "min_comp": float(Y.min()), "min_T": float(Y.sum(axis=1).min()),
    }


def cambio_relativo(m1, m2):
    """Mayor cambio relativo entre las metricas de dos pasos (sin dias ni minimos)."""
    claves = ("int_I", "int_Q", "nuevos_D", "R400", "E400", "I400", "Q400", "Re0", "Re400")
    v = [abs(m1[k] - m2[k]) / max(abs(m2[k]), 1e-12) for k in claves]
    v.append(abs(m1["maxE"][0] - m2["maxE"][0]) / max(abs(m2["maxE"][0]), 1e-12))
    return float(max(v))


# ------------------------------------------------------------------ escenarios
def con(**cambios):
    p = dict(BASE); p.update(cambios); return p


aE0, aI0, _ = tasas(BASE)
ALFA_C = aE0 * aI0 / BASE["bet"]
Y0_UMBRAL = np.array([BASE["lam"] / BASE["mu"] - 10.0, 0.0, 10.0, 0.0, 0.0, 0.0])


def y0_I(I0):
    y = V0.copy(); y[2] = I0; y[0] = V0[0] + V0[2] - I0; return y


GRUPOS = {
    "alfa": [("1,36", con(alp=1.36), V0), ("1,70", con(), V0), ("2,04", con(alp=2.04), V0)],
    "nu": [("1", con(nu=1.0), V0), ("2", con(), V0), ("3", con(nu=3.0), V0)],
    "I0": [("500", con(), y0_I(500.0)), ("1000", con(), V0), ("1500", con(), y0_I(1500.0))],
    "theta": [("0,0205", con(th=0.0205), V0), ("0,041", con(), V0), ("0,082", con(th=0.082), V0)],
    "umbral": [("0,8", con(alp=0.8 * ALFA_C), Y0_UMBRAL), ("1", con(alp=ALFA_C), Y0_UMBRAL),
               ("1,2", con(alp=1.2 * ALFA_C), Y0_UMBRAL)],
}

reloj = time.time()
res = {"alfa_c": ALFA_C, "grupos": {}}
curvas = {}
for g, lista in GRUPOS.items():
    res["grupos"][g] = []
    for etiqueta, p, y0 in lista:
        fila = {"valor": etiqueta, "R0": r0(p), "radio_espectral": radio_espectral(p),
                "T0": float(y0.sum()), "y0": y0.tolist()}
        for phi in PHIS:
            t, Y, J = simular(p, y0, phi)
            m = metricas(t, Y, y0, p)
            m["int_I_trapecio"], m["int_I"] = m["int_I"], J
            if phi != 1.0:
                tfi, Yf, Jf = simular(p, y0, phi, H_FINO)
                assert np.allclose(tfi[::2], t, rtol=0, atol=1e-9)
                mf = metricas(tfi, Yf, y0, p)
                mf["int_I"] = Jf
                m["cambio_rel_h_fino"] = cambio_relativo(m, mf)
                m["dif_dias_h_fino"] = {"maxE": abs(m["maxE"][1] - mf["maxE"][1]),
                                         "Re_bajo_1_discrepa": (m["dia_Re_bajo_1"] is None) != (mf["dia_Re_bajo_1"] is None),
                                         "Re_bajo_1": (None if m["dia_Re_bajo_1"] is None or mf["dia_Re_bajo_1"] is None
                                                       else abs(m["dia_Re_bajo_1"] - mf["dia_Re_bajo_1"]))}
            fila[f"phi={phi}"] = m
            curvas[(g, etiqueta, phi)] = (t, Y)
        res["grupos"][g].append(fila)
        print(f"{g:7s} {etiqueta:7s} R0={fila['R0']:.4f}  "
              + "  ".join(f"phi={phi}: intI={fila[f'phi={phi}']['int_I']:.1f} nD={fila[f'phi={phi}']['nuevos_D']:.1f}"
                          for phi in PHIS) + f"  ({time.time() - reloj:.0f} s)")

# ------------------------------------------ comprobaciones del grupo umbral
lin = {}
for etiqueta, p, y0 in GRUPOS["umbral"]:
    F, Vm = matrices_FV(p)
    A = F - Vm                                   # bloque infectado linealizado en P0
    sig = np.sort(np.linalg.eigvals(A).real)[::-1]
    t, Y = curvas[("umbral", etiqueta, 1.0)]
    # pendiente de log I entre los dias 50 y 150 (phi = 1), lejos del transitorio inicial
    k1, k2 = np.searchsorted(t, [50.0, 150.0])
    assert abs(t[k1] - 50) < 1e-9 and abs(t[k2] - 150) < 1e-9 and Y[k1, 2] > 0 and Y[k2, 2] > 0
    pend = float((np.log(Y[k2, 2]) - np.log(Y[k1, 2])) / (t[k2] - t[k1]))
    # valor propio mayor del bloque con S/T del dia 100 en lugar de 1 (explica la pequena diferencia)
    z = Y[np.searchsorted(t, 100.0)]
    aE_, aI_, _ = tasas(p)
    ae = p["alp"] * z[0] / z.sum()
    sig_100 = float((-(aE_ + aI_) + np.sqrt((aE_ - aI_) ** 2 + 4 * ae * p["bet"])) / 2)
    # fase inicial: no lineal frente a linealizado, en [0, 50], para phi = 1 y 0,70
    fase = {}
    for phi in PHIS:
        tt = np.arange(int(round(50 / H)) + 1) * H
        if phi == 1.0:
            s = solve_ivp(lambda _, z: A @ z, (0, 50), y0[1:4], t_eval=tt, method="LSODA", rtol=1e-10, atol=1e-12)
            if not s.success:
                raise RuntimeError(s.message)
            Z = s.y.T
        else:
            tz, Z = predictor_corrector(lambda _, z: A @ z, y0[1:4], 50.0, H, phi)
            assert np.allclose(tz, tt, rtol=0, atol=1e-9)
        tc, Yc = curvas[("umbral", etiqueta, phi)]
        assert np.allclose(tc[: len(tt)], tt, rtol=0, atol=1e-9)
        Yc = Yc[: len(tt), 1:4]
        error, escala = np.abs(Yc - Z).max(axis=0), np.abs(Z).max(axis=0)
        fase[str(phi)] = {"global": float(error.max() / escala.max()),
                          **{nm: float(e / s_) for nm, e, s_ in zip("EIQ", error, escala)}}
    minimos = {}
    for phi in PHIS:
        tq, Yq = curvas[("umbral", etiqueta, phi)]
        k = int(np.argmin(Yq[:, 2]))
        minimos[str(phi)] = None if k in (0, len(tq) - 1) else float(tq[k])   # None: sin minimo interior
    lin[etiqueta] = {"dia_minimo_I": minimos, "valores_propios": sig.tolist(), "pendiente_logI_50_150": pend, "valor_propio_S_T_dia100": sig_100, "dif_rel_lineal_0_50": fase}
    print(f"umbral {etiqueta}: sigma1={sig[0]:.6f}  pendiente log I={pend:.6f}  lineal vs no lineal={fase}")
res["comprobaciones_umbral"] = lin

# D(400) - D0 con phi = 0,70 frente a la integral con peso (t-s)^(phi-1)/Gamma(phi) de delta Q + tau I
# (forma integral de Caputo): en cada subintervalo, promedio de g en los extremos por el peso exacto
# del nucleo; y la integral ordinaria, para comparar
t, Y = curvas[("alfa", "1,70", 0.70)]
g = BASE["dl"] * Y[:, 3] + BASE["tau"] * Y[:, 2]
w0 = ((TF - t[:-1]) ** 0.70 - (TF - t[1:]) ** 0.70) / gamma(1.70)
res["control_integral_D_phi070"] = {
    "D400_menos_D0": float(Y[-1, 5] - V0[5]),
    "integral_fraccionaria": float(np.sum(w0 * (g[:-1] + g[1:]) / 2)),
    "integral_ordinaria": float(np.trapezoid(g, t)),
}
t, Y = curvas[("nu", "1", 1.0)]
res["nu1_phi1_dia400"] = {"S": float(Y[-1, 0]), "D": float(Y[-1, 5]), "S_sobre_T": float(Y[-1, 0] / Y[-1].sum())}
# horizonte: compara la integral de I y D - D0 acumulados hasta los dias 400 y 800 (phi = 0,70)
hz = {}
for tf in (400.0, 800.0):
    th, Yh, _ = simular(BASE, V0, 0.70, H, tf)
    hz[str(int(tf))] = {"int_I": float(np.trapezoid(Yh[:, 2], th)), "nuevos_D": float(Yh[-1, 5] - V0[5])}
res["horizonte_phi070_referencia"] = hz
# I0 = 500 frente a I0 = 1500 con phi = 1: primer cruce (interpolado) de las curvas de E, I y Q
cruce = {}
ta, Ya = curvas[("I0", "500", 1.0)]
tb, Yb = curvas[("I0", "1500", 1.0)]
assert np.array_equal(ta, tb)
for j, nom in ((1, "E"), (2, "I"), (3, "Q")):
    # desde el dia 1: E y Q parten iguales, y en t = 0 su diferencia es cero salvo por redondeo
    sel = ta >= 1.0
    cruce[nom] = primer_cruce(ta[sel], Ya[sel, j] - Yb[sel, j])
cruce["cociente_I400"] = float(Ya[-1, 2] / Yb[-1, 2])
cruce["S_sobre_T_400"] = [float(Ya[-1, 0] / Ya[-1].sum()), float(Yb[-1, 0] / Yb[-1].sum())]
res["cruce_I0_phi1"] = cruce
print("horizonte phi=0,70:", hz, " cruce I0:", cruce)
print("control D (phi=0,70):", res["control_integral_D_phi070"], " nu=1:", res["nu1_phi1_dia400"])
res["max_dif_radio_formula"] = max(abs(f["R0"] - f["radio_espectral"]) for g in res["grupos"].values() for f in g)
res["max_cambio_rel_h_fino"] = max(f[f"phi={PHIS[1]}"]["cambio_rel_h_fino"] for g in res["grupos"].values() for f in g)
print("max |R0 - radio espectral| =", res["max_dif_radio_formula"],
      "  max cambio relativo de metricas con h fino =", res["max_cambio_rel_h_fino"])

# ------------------------------------------------------------------- figuras
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 13,
    "axes.unicode_minus": True, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
    "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False,
})
TINTA = "#191919"
# valor bajo, referencia y valor alto: colores categoricos distintos y trazos distintos
# luminosidad decreciente (L* aprox. 63, 52 y 40) para que tambien se distingan en escala de grises
ESTILO = [dict(color="#f47230", ls=(0, (5, 2))), dict(color="#257de0", ls="-"), dict(color="#006b52", ls="-.")]
NOMBRES = {1: "Expuestos $E$", 2: "Infectados $I$", 3: "En cuarentena $Q$", 4: "Recuperados $R$", 5: "Fallecidos $D$"}
SIMBOLO = {"alfa": r"\alpha", "nu": r"\nu", "I0": r"I_0", "theta": r"\theta", "umbral": r"R_0"}
ORDEN_TXT = {1.0: r"$\phi=1$", 0.70: r"$\phi=0{,}70$"}
LOG = {1, 2, 3}          # E, I y Q en escala logaritmica; R y D en escala lineal
COMA = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "\u2009"))


def figura(filas, nombre):
    """filas: lista de (grupo, phi, columnas). Cada columna es el indice de un compartimento."""
    fig, ax = plt.subplots(len(filas), 3, figsize=(10, 2.55 * len(filas) + 0.4), squeeze=False)
    for r, (g, phi, cols) in enumerate(filas):
        for c, i in enumerate(cols):
            a = ax[r, c]
            for k, (etq, _, _) in enumerate(GRUPOS[g]):
                t, Y = curvas[(g, etq, phi)]
                m0 = Y[:, i] > 0 if i in LOG else slice(None)   # en escala log. solo valores positivos
                a.plot(t[m0], Y[m0, i], lw=1.7, label=f"${SIMBOLO[g]}={etq.replace(',', '{,}')}$", **ESTILO[k])
            if i in LOG:
                a.set_yscale("log")
            else:
                a.yaxis.set_major_formatter(COMA)
            a.set_xlim(0, TF)
            a.set_title(f"{NOMBRES[i]}, {ORDEN_TXT[phi]}", fontsize=13, color=TINTA)
            if c == 0 or (i in LOG) != (cols[0] in LOG):
                a.set_ylabel("Personas" + (" (escala log.)" if i in LOG else ""))
            if r == len(filas) - 1:
                a.set_xlabel("Tiempo (días)")
        ax[r, 2].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=12, handlelength=3.2)
    # dentro de un mismo grupo de escenarios, cada variable usa la misma escala en los dos ordenes;
    # en escala log. se usan potencias de 10 completas: el tope cubre todos los valores (incluido
    # t = 0) y el piso se toma desde el dia 1 (la subida de E desde cero en el grupo umbral no
    # estira el eje)
    for g in {f[0] for f in filas}:
        idx = [r for r, f in enumerate(filas) if f[0] == g]
        for c in range(3):
            lim = limites(g, [filas[r][1] for r in idx], filas[idx[0]][2][c])
            for r in idx:
                ax[r, c].set_ylim(*lim)
    fig.tight_layout()
    fig.savefig(CARPETA / nombre, dpi=300)
    plt.close(fig)


def limites(g, phis, i):
    """Escala comun de la variable i en los ordenes phis del grupo g."""
    vals = np.concatenate([curvas[(g, etq, p)][1][curvas[(g, etq, p)][0] >= 1.0, i]
                           for p in phis for etq, _, _ in GRUPOS[g]])
    tope = max(curvas[(g, etq, p)][1][:, i].max() for p in phis for etq, _, _ in GRUPOS[g])
    if i in LOG:
        pos = vals[np.isfinite(vals) & (vals > 0)]
        # margen de 0,03 decadas para que las curvas que tocan una potencia de 10 no queden en el borde
        return 10 ** (np.floor(np.log10(pos.min())) - 0.03), 10 ** (np.ceil(np.log10(tope)) + 0.03)
    return 0, 1.05 * tope


def figura_par(g, i, nombre):
    """Una variable i del grupo g, con phi = 1 y phi = 0,70 lado a lado y la misma escala."""
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.9), sharey=True)
    lim = limites(g, (1.0, 0.70), i)
    for a, phi in zip(ax, (1.0, 0.70)):
        for k, (etq, _, _) in enumerate(GRUPOS[g]):
            t, Y = curvas[(g, etq, phi)]
            m0 = Y[:, i] > 0 if i in LOG else slice(None)
            a.plot(t[m0], Y[m0, i], lw=1.9, label=f"${SIMBOLO[g]}={etq.replace(',', '{,}')}$", **ESTILO[k])
        if i in LOG:
            a.set_yscale("log")
        else:
            a.yaxis.set_major_formatter(COMA)
        a.set_ylim(*lim)
        a.set_xlim(0, TF)
        a.set_title(f"{NOMBRES[i]}, {ORDEN_TXT[phi]}", fontsize=13, color=TINTA)
        a.set_xlabel("Tiempo (días)")
    ax[0].set_ylabel("Personas" + (" (escala log.)" if i in LOG else ""))
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=12.5, handlelength=3.2)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(CARPETA / nombre, dpi=300)
    plt.close(fig)


EIQ, QRD = (1, 2, 3), (3, 4, 5)
LETRA = {1: "E", 2: "I", 3: "Q", 4: "R", 5: "D"}
# la figura de alfa y nu se mantiene completa; las demas se guardan por variable
figura([("alfa", 1.0, EIQ), ("alfa", 0.70, EIQ), ("nu", 1.0, EIQ), ("nu", 0.70, EIQ)], "fig47_alfa_nu.png")
for g, cols in (("I0", EIQ), ("theta", QRD), ("umbral", EIQ)):
    for i in cols:
        figura_par(g, i, f"fig47_{g}_{LETRA[i]}.png")

(AQUI / "resultados_47.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(f"Listo en {time.time() - reloj:.0f} s")
