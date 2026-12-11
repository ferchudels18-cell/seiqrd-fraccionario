"""Calculos de la seccion 4.5: indices de sensibilidad normalizados de R0.

1. Indices exactos (fracciones) a partir de las formulas por logaritmos.
2. Valores publicados (tabla 2, p. 501) y valor de la simplificacion publicada de S_mu.
3. Comprobacion con diferencias centradas relativas (pasos 1e-4 y 1e-5).
4. Prediccion lineal frente a cambio exacto para un aumento del 1 % en nu.
5. Indices de R(D*) = R0 S*/T* respecto de lambda y mu, con D* = 1000.
6. Figura de barras: Figuras/Capitulo4/Simulaciones/fig45_sensibilidad_r0.png
"""
from fractions import Fraction as Fr
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "axes.unicode_minus": True,
                     "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.labelcolor": "#191919"})  # mismo estilo que las figuras de 4.6

P = dict(lam=Fr("3.52"), alpha=Fr("1.7"), beta=Fr("0.052"), nu=Fr(2), xi=Fr("0.041"),
         tau=Fr("0.2"), theta=Fr("0.041"), delta=Fr("0.2"), mu=Fr("0.0001"))
_TESIS = Path(__file__).resolve().parent.parents[1] / "Capitulo_IV" / "redaccion" / "Figuras" / "Capitulo4" / "Simulaciones"
# Dentro de la carpeta de la tesis se usa la carpeta de figuras del capitulo IV; en otro caso,
# la carpeta figuras/ del repositorio.
CARPETA = _TESIS if (Path(__file__).resolve().parent.parents[1] / "Capitulo_IV" / "redaccion" / "Capitulo4_completo.tex").is_file() else Path(__file__).resolve().parent.parent / "figuras"
CARPETA.mkdir(parents=True, exist_ok=True)
PUBLICADO = {"alpha": 1, "beta": 0.001919, "mu": -0.000102, "xi": -0.018294, "nu": -0.892418, "tau": -0.892418}
SIMBOLO = {"alpha": r"$\alpha$", "beta": r"$\beta$", "mu": r"$\mu$", "xi": r"$\xi$", "nu": r"$\nu$",
           "tau": r"$\tau$", "lam": r"$\lambda$", "theta": r"$\theta$", "delta": r"$\delta$"}


def r0(p):
    return p["alpha"] * p["beta"] / ((p["mu"] + p["beta"]) * (p["xi"] + p["nu"] + p["mu"] + p["tau"]))


def r_dstar(p, Dstar):
    return r0(p) * p["lam"] / (p["lam"] + p["mu"] * Dstar)


def indices_exactos(p):
    aE = p["mu"] + p["beta"]
    aI = p["xi"] + p["nu"] + p["mu"] + p["tau"]
    return {"alpha": Fr(1), "beta": p["mu"] / aE, "mu": -p["mu"] / aE - p["mu"] / aI,
            "xi": -p["xi"] / aI, "nu": -p["nu"] / aI, "tau": -p["tau"] / aI,
            "lam": Fr(0), "theta": Fr(0), "delta": Fr(0)}


def indice_numerico(f, p, k, h):
    """Diferencia centrada relativa: cambia el parametro k en +-h (proporcion)."""
    q1, q2 = dict(p), dict(p)
    q1[k] = p[k] * (1 + Fr(h))
    q2[k] = p[k] * (1 - Fr(h))
    return float((f(q1) - f(q2)) / (2 * Fr(h) * f(p)))


def figura(ind):
    orden = sorted(ind, key=lambda k: float(ind[k]))
    vals = [float(ind[k]) for k in orden]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=300)
    ax.axvline(0, color="#191919", linewidth=0.8, zorder=0)
    ax.barh(range(len(orden)), vals, height=0.6, color="#257de0", zorder=2)
    for i, v in enumerate(vals):
        texto = "0" if v == 0 else f"{v:.6f}".replace(".", ",").replace("-", "\u2212").rstrip("0").rstrip(",")
        x = v + (0.03 if v >= 0 else -0.03)
        ax.text(x, i, texto, va="center", ha="left" if v >= 0 else "right", fontsize=9, color="#191919")
    ax.set_yticks(range(len(orden)), [SIMBOLO[k] for k in orden], fontsize=12, color="#191919")
    ax.set_xlim(-1.25, 1.25)
    ax.set_xlabel(r"Índice de sensibilidad normalizado $\Upsilon_\psi^{R_0}$", fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "\u2212")))
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    CARPETA.mkdir(parents=True, exist_ok=True)
    ruta = CARPETA / "fig45_sensibilidad_r0.png"
    fig.savefig(ruta)
    plt.close(fig)
    return ruta


def main():
    ind = indices_exactos(P)
    aE = P["mu"] + P["beta"]
    aI = P["xi"] + P["nu"] + P["mu"] + P["tau"]
    print(f"R0 = {float(r0(P)):.10f}")
    print(f"{'param':>6} {'exacto':>16} {'publicado':>11} {'dif1e-4':>16} {'dif1e-5':>16}")
    for k in ("alpha", "beta", "mu", "xi", "nu", "tau", "lam", "theta", "delta"):
        n4 = indice_numerico(r0, P, k, 1e-4)
        n5 = indice_numerico(r0, P, k, 1e-5)
        pub = PUBLICADO.get(k, "")
        print(f"{k:>6} {float(ind[k]):16.12f} {pub!s:>11} {n4:16.12f} {n5:16.12f}")
    for h in (1e-4, 1e-5):
        err = max(abs(indice_numerico(r0, P, k, h) - float(ind[k])) for k in ind)
        print(f"max |diferencia centrada - formula| con h = {h:g}: {err:.2e}")
    # Cambio de un solo parametro para llegar a R0 = 1 (calculo exacto, no lineal)
    alpha_1 = P["alpha"] / r0(P)
    nu_1 = P["nu"] - aI * (1 - r0(P))
    print(f"R0 = 1 con alpha = {float(alpha_1):.6f} (+{100 * float(alpha_1 / P['alpha'] - 1):.2f} %) "
          f"o con nu = {float(nu_1):.6f} ({100 * float(nu_1 / P['nu'] - 1):.2f} %)")
    s_mu_pub = -P["mu"] * (P["xi"] + P["nu"] + P["tau"] + 2 * P["mu"] + P["beta"]) / aI
    print(f"\nSimplificacion publicada de S_mu: {float(s_mu_pub):.9f} (falta dividir por a_E = {aE})")

    q = dict(P)
    q["nu"] = P["nu"] * Fr("1.01")
    cambio = float(r0(q) / r0(P) - 1)
    print(f"\nnu +1 %: prediccion {float(ind['nu']) * 1:.6f} %, cambio exacto {100 * cambio:.6f} %")

    Dstar = 1000
    for k in ("lam", "mu", "alpha"):
        f = lambda p: r_dstar(p, Dstar)
        exacto = {"lam": P["mu"] * Dstar / (P["lam"] + P["mu"] * Dstar),
                  "mu": ind["mu"] - P["mu"] * Dstar / (P["lam"] + P["mu"] * Dstar),
                  "alpha": Fr(1)}[k]
        print(f"R(D*=1000), indice de {k}: exacto {float(exacto):.6f}, numerico {indice_numerico(f, P, k, 1e-5):.6f}")

    print("\nFigura guardada en", figura(ind))


if __name__ == "__main__":
    main()
