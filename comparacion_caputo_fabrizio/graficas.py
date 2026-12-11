"""Graficas de comparacion: modelo del articulo (CF D V = Xi(V)) vs modelo corregido
(CF D V = Xi(V) - Xi(V0) e^{-kt}), con el modelo ordinario como referencia.

Uso:  python graficas.py      (guarda PDF y PNG en la carpeta figuras/ e imprime una tabla de valores)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import modelos_cf as m

CARPETA = Path(__file__).parent / "figuras"
CARPETA.mkdir(exist_ok=True)

AZUL, NARANJA, GRIS = "#257de0", "#f47230", "#666666"     # corregido, articulo, ordinario
TINTA, TINTA2 = "#191919", "#666666"
ORDENES = (0.85, 0.7, 0.55)
T_VENTANA = 60.0          # dias mostrados en las figuras por compartimento

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TINTA,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "axes.grid": True,
    "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
})


def guardar(fig, nombre):
    for ext in ("pdf", "png"):
        fig.savefig(CARPETA / f"{nombre}.{ext}", bbox_inches="tight")
    plt.close(fig)


def figura_por_orden(phi, t, sufijo=""):
    Yo = m.ordinario(t)
    Yc = m.corregido(phi, t)
    Ya, W0 = m.articulo(phi, t)
    fig, ejes = plt.subplots(2, 3, figsize=(10, 5.6))
    for i, ax in enumerate(ejes.flat):
        ax.plot(t, Yo[i], color=GRIS, lw=1.4, ls="--", label="EDO clásica (sin derivada fraccionaria)")
        ax.plot(t, Yc[i], color=AZUL, lw=2, label="Corregido: $^{CF}D^{\\phi}V=\\Xi(V)-\\Xi(V_0)e^{-kt}$")
        ax.plot(t, Ya[i], color=NARANJA, lw=2, label="Artículo: $^{CF}D^{\\phi}V=\\Xi(V)$")
        # salto del modelo del articulo en t = 0: de V0 (punto hueco) a W0
        ax.plot([0, 0], [m.V0[i], W0[i]], color=NARANJA, lw=1.2, ls=":")
        ax.plot(0, m.V0[i], "o", ms=6, mfc="white", mec=NARANJA, mew=1.5, zorder=5)
        ax.set_title(m.NOMBRES[i], fontsize=9.5, color=TINTA, loc="left")
        ax.set_xlim(-t[-1] / 60, t[-1])
        if i >= 3:
            ax.set_xlabel("Tiempo (días)")
    ejes[0, 0].set_ylabel("Personas"); ejes[1, 0].set_ylabel("Personas")
    h, l = ejes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), fontsize=9)
    fig.suptitle(f"$\\phi={phi}$, $M=1$", x=0.01, y=1.03, ha="left", fontsize=10, color=TINTA)
    fig.tight_layout()
    guardar(fig, f"comparacion_phi{int(round(phi * 100)):03d}{sufijo}")
    return Yo, Yc, Ya, W0


def figura_diferencias(t, resultados):
    """Diferencia articulo - corregido en I y D para los tres ordenes (un tono, de claro a oscuro)."""
    tonos = {0.85: "#84b9f3", 0.7: "#257de0", 0.55: "#0f4a96"}
    fig, ejes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, i in zip(ejes, (2, 5)):
        for phi in ORDENES:
            _, Yc, Ya, _ = resultados[phi]
            ax.plot(t[1:], (Ya[i] - Yc[i])[1:], color=tonos[phi], lw=2, label=f"$\\phi={phi}$")
        ax.axhline(0, color="#bdbdbd", lw=0.8)
        ax.set_title(f"{m.NOMBRES[i]}: artículo menos corregido", fontsize=9.5, color=TINTA, loc="left")
        ax.set_xlabel("Tiempo (días)")
        ax.set_xlim(0, t[-1])
    ejes[0].set_ylabel("Diferencia (personas)")
    ejes[0].legend(fontsize=9)
    fig.tight_layout()
    guardar(fig, "diferencias_I_D")


def figura_poster():
    """Figura compacta para el poster: I y D con phi = 0.55 (donde el salto se ve mas claro) en los
    primeros 3 dias, y los fallecidos de mas del modelo del articulo (D_art - D_corr) para los tres
    ordenes en 60 dias."""
    phi = 0.55
    t = np.linspace(0, 3, 3001)
    Yo, Yc = m.ordinario(t), m.corregido(phi, t)
    Ya, W0 = m.articulo(phi, t)
    with plt.rc_context({"font.size": 6.5, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "grid.linewidth": 0.4}):
        fig, ejes = plt.subplots(1, 3, figsize=(5.9, 1.75))
        for ax, i in zip(ejes[:2], (2, 5)):
            ax.plot(t, Yo[i], color=GRIS, lw=0.9, ls="--", label="EDO clásica")
            ax.plot(t, Yc[i], color=AZUL, lw=1.3, label="Corregido")
            ax.plot(t, Ya[i], color=NARANJA, lw=1.3, label="Artículo")
            ax.plot([0, 0], [m.V0[i], W0[i]], color=NARANJA, lw=0.8, ls=":")
            ax.plot(0, m.V0[i], "o", ms=3.5, mfc="white", mec=NARANJA, mew=0.9, zorder=5)
            ax.set_title(f"{m.NOMBRES[i]}, $\\phi={phi}$", fontsize=7, color=TINTA, loc="left")
            ax.set_xlim(-0.05, 3); ax.set_xlabel("Tiempo (días)")
        ejes[0].legend(fontsize=5.8, loc="upper right", handlelength=1.6)
        tl = np.linspace(0, 60, 3001)
        # tono violeta (distinto del azul del modelo corregido), de claro a oscuro al bajar phi
        tonos = {0.85: "#b3a6f4", 0.7: "#6a4ce2", 0.55: "#3a2391"}
        for p in ORDENES:
            dif = m.articulo(p, tl)[0][5] - m.corregido(p, tl)[5]
            ax = ejes[2]
            ax.plot(tl[1:], dif[1:], color=tonos[p], lw=1.3, label=f"$\\phi={p}$")
        ejes[2].axhline(0, color="#bdbdbd", lw=0.6)
        # nota que explica la curva: empieza en el tamano del salto y se va reduciendo
        d0 = W0[5] - m.V0[5]
        ejes[2].annotate(f"{d0:.0f} de más al inicio\n(luego se reduce)", xy=(0.6, d0 * 0.97),
                         xytext=(9, d0 * 0.80), fontsize=5.6, color=TINTA,
                         arrowprops=dict(arrowstyle="->", lw=0.5, color=TINTA))
        ejes[2].set_title("Diferencia de fallecidos", fontsize=7, color=TINTA, loc="left")
        ejes[2].set_ylabel("Fallecidos de más (personas)", fontsize=6)
        ejes[2].set_xlabel("Tiempo (días)"); ejes[2].set_xlim(0, 60)
        ejes[2].legend(fontsize=5.8, handlelength=1.6)
        fig.tight_layout(w_pad=1.0)
        fig.savefig(CARPETA / "poster_comparacion.pdf", bbox_inches="tight")
        fig.savefig(CARPETA / "poster_comparacion.png", bbox_inches="tight", dpi=300)
        plt.close(fig)


def main():
    figura_poster()
    t = np.linspace(0, T_VENTANA, 6001)
    t_largo = np.linspace(0, 400, 4001)
    resultados = {phi: figura_por_orden(phi, t) for phi in ORDENES}
    t_corto = np.linspace(0, 3, 3001)
    for phi in ORDENES:
        figura_por_orden(phi, t_corto, sufijo="_primeros3dias")
    figura_diferencias(t, resultados)

    np.set_printoptions(suppress=True, precision=1, linewidth=140)
    print("Orden | a | salto en t=0 (W0 - V0) para S,E,I,Q,R,D")
    for phi in ORDENES:
        a, _ = m.coef(phi)
        print(f"{phi:5} | {a:.2f} |", resultados[phi][3] - m.V0)
    print("\nMaxima |articulo - corregido| en los nodos de 0,01 a 60 dias y diferencia en t = 400 (S,E,I,Q,R,D)")
    for phi in ORDENES:
        _, Yc, Ya, _ = resultados[phi]
        dmax = np.abs(Ya - Yc)[:, 1:].max(axis=1)
        Yc4 = m.corregido(phi, t_largo)[:, -1]
        Ya4 = m.articulo(phi, t_largo)[0][:, -1]
        print(f"{phi:5} | max {dmax} | t=400 {Ya4 - Yc4}")
    print("\nInfectados en t = 0,01 y t = 5 dias, y fallecidos en t = 60:")
    for phi in ORDENES:
        Yo, Yc, Ya, _ = resultados[phi]
        for nom, Y in (("ordinario", Yo), ("corregido", Yc), ("articulo", Ya)):
            print(f"{phi:5} {nom:10} I(0,01)={Y[2, 1]:8.1f}  D(60)={Y[5, -1]:8.1f}  I(5)={np.interp(5, t, Y[2]):7.1f}")


if __name__ == "__main__":
    main()
