"""Check the static defect bound and the pointwise envelope.

  Delta = M - F(0) <= beta d_star / (2 pi)
  avg C_r(t) <= 4 sqrt(beta L Delta cosh(l t)) + 8 Delta cosh(l t),   L = avg ||[H, B] sqrt(rho)||_2
"""
import numpy as np

from bound_core import contact_derivative, otoc, spectrum
from check_inequality import random_hamiltonian, site_op, X, Y, Z


def run(H, probes, beta, k=2):
    E, V, R = spectrum(H, beta)
    lam = 2 * np.pi / beta
    Bs = [V.conj().T @ B @ V for B in probes]
    n = len(Bs)
    y = np.sqrt(R)
    Q = sum(B @ (R[:, None] * B) for B in Bs) / n
    M = float(np.real(np.trace(Q @ Q)))
    F0 = 0.0
    for a in Bs:
        for b in Bs:
            P = (y[:, None] * a) @ (y[:, None] * b)      # y a y b
            F0 += float(np.real(np.trace(P @ P)))
    delta = M - F0 / n ** 2
    d = sum(contact_derivative(E, R, a, b) for a in Bs for b in Bs) / n ** 2
    L = sum(np.linalg.norm((E[:, None] * B - B * E[None, :]) * y[None, :] * y[None, :]) for B in Bs) / n
    worst = 0.0
    for x in np.linspace(0.0, 8.0, 41):
        t = x / lam
        c = sum(otoc(E, R, a, b, t) for a in Bs for b in Bs) / n ** 2
        env = 4 * np.sqrt(beta * L * delta * np.cosh(x)) + 8 * delta * np.cosh(x)
        worst = max(worst, c / env)
    width = 0.5 * (E.max() - E.min()) / n
    return delta, beta * d / (2 * np.pi), 2 * k ** 2 * beta * width / (np.pi * n), worst


def main():
    rng = np.random.default_rng(5)
    for n in (2, 3, 4):
        for beta in (0.2, 1.0, 5.0):
            H = random_hamiltonian(n, 2, rng, "all")
            probes = [site_op([X, Y, Z][i % 3], i, n) for i in range(n)]
            delta, mid, top, worst = run(H, probes, beta)
            print(f"n={n} beta={beta}: Delta={delta:.6f} <= beta d/2pi={mid:.6f} <= width bound={top:.6f}"
                  f"  ok={delta <= mid + 1e-12 and mid <= top + 1e-12}  max C/envelope={worst:.3f}", flush=True)


if __name__ == "__main__":
    main()
