"""Calculos de la seccion 4.4: numero basico de reproduccion y umbral con Caputo.

1. R0 exacto con fracciones y sus dos factores.
2. Matrices F, V (con la entrada -nu), V^{-1}, K = F V^{-1} y comprobacion V V^{-1} = I.
   Tambien se comprueba que la matriz publicada (con 0 en la posicion (3,2)) da la misma K.
3. Valores propios del jacobiano completo en los equilibrios (35200, 0, 0, 0, 0, D*),
   comparados con la formula por bloques: -mu, -mu, 0, -a_Q y las raices de
   sigma^2 + (a_E + a_I) sigma + a_E a_I (1 - R(D*)) = 0.
4. Casos ilustrativos R = 0.8, 1 y 1.2 (se cambia solo alpha; D* = 0), con el criterio
   de Matignon aplicado al bloque infectado (E, I, Q).
"""
from fractions import Fraction as Fr

import numpy as np

P = dict(lam=Fr("3.52"), alpha=Fr("1.7"), beta=Fr("0.052"), nu=Fr(2), xi=Fr("0.041"),
         tau=Fr("0.2"), theta=Fr("0.041"), delta=Fr("0.2"), mu=Fr("0.0001"))
aE = P["mu"] + P["beta"]
aI = P["xi"] + P["nu"] + P["mu"] + P["tau"]
aQ = P["theta"] + P["mu"] + P["delta"]
S_eq = P["lam"] / P["mu"]


def matrices(alpha=float(P["alpha"]), s=1.0, nu_32=-float(P["nu"])):
    Fm = np.array([[0, alpha * s, 0], [0, 0, 0], [0, 0, 0]], dtype=float)
    Vm = np.array([[float(aE), 0, 0], [-float(P["beta"]), float(aI), 0], [0, nu_32, float(aQ)]])
    return Fm, Vm


def jacobiano(Dstar=0.0, alpha=float(P["alpha"])):
    """Jacobiano completo en (S*, 0, 0, 0, 0, D*), orden S, E, I, Q, R, D."""
    s = float(S_eq) / (float(S_eq) + Dstar)
    m, b, n, x, t, h, d = (float(P[k]) for k in ("mu", "beta", "nu", "xi", "tau", "theta", "delta"))
    A = np.zeros((6, 6))
    A[0, 0], A[0, 2] = -m, -alpha * s
    A[1, 1], A[1, 2] = -(m + b), alpha * s
    A[2, 1], A[2, 2] = b, -(x + n + m + t)
    A[3, 2], A[3, 3] = n, -(h + m + d)
    A[4, 2], A[4, 3], A[4, 4] = x, h, -m
    A[5, 2], A[5, 3] = t, d
    return A


def raices(R):
    b, c = float(aE + aI), float(aE * aI) * (1 - R)
    r = np.sqrt(b * b - 4 * c)
    return (-b + r) / 2, (-b - r) / 2


def main():
    R0 = P["alpha"] * P["beta"] / (aE * aI)
    print(f"a_E = {aE}, a_I = {aI}, a_Q = {aQ}, S* = {S_eq}")
    print(f"R0 = {R0} = {float(R0):.10f};  beta/a_E = {float(P['beta'] / aE):.6f};  alpha/a_I = {float(P['alpha'] / aI):.6f}")

    Fm, Vm = matrices()
    Vinv = np.linalg.inv(Vm)
    print("max |V V^-1 - I| =", np.abs(Vm @ Vinv - np.eye(3)).max())
    K = Fm @ Vinv
    _, Vpub = matrices(nu_32=0.0)
    print("max |K - K_publicada| =", np.abs(K - Fm @ np.linalg.inv(Vpub)).max())
    print("K =\n", K, "\nradio espectral =", max(abs(np.linalg.eigvals(K))))

    for Dstar in (0.0, 1000.0):
        R = float(R0) * float(S_eq) / (float(S_eq) + Dstar)
        ev = np.sort(np.linalg.eigvals(jacobiano(Dstar)).real)
        print(f"\nD* = {Dstar:.0f}: R(D*) = {R:.6f}; raices = {raices(R)}")
        print("  valores propios del jacobiano:", np.round(ev, 6))

    print("\nCasos ilustrativos (solo cambia alpha, D* = 0):")
    for R in (0.8, 1.0, 1.2):
        alpha = R / float(R0) * float(P["alpha"])
        Fm, Vm = matrices(alpha=alpha)
        bloque = Fm - Vm
        ev_b = np.linalg.eigvals(bloque)
        # |arg z| > phi*pi/2 para todo phi en (0,1) equivale a z != 0 y Re z <= 0;
        # aqui el espectro del bloque es real, asi que basta revisar Re z < 0.
        cumple = all(z.real < -1e-12 for z in ev_b)
        print(f"  R = {R}: alpha = {alpha:.6f}; bloque (E,I,Q): {np.round(np.sort(ev_b.real), 6)}; "
              f"cumple Matignon para todo phi en (0,1): {cumple}")


if __name__ == "__main__":
    main()
