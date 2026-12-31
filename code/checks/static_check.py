"""The weighted time integral of the squared commutator from equilibrium data alone:

  int cosh(l t)/sinh^2(l t) avg C_r dt = (beta^2/2 pi) [ d - sum_{rs} |Q_rs|^2 w_rs tanh(beta w_rs/4) ].

The left side is computed by time quadrature, the right side from the eigenbasis at t = 0.
"""
import numpy as np

from bound_core import contact_derivative, otoc, spectrum
from check_inequality import random_hamiltonian, site_op, X, Y, Z


def both_sides(H, probes, beta, h_frac=4e-3, cut=30.0):
    E, V, R = spectrum(H, beta)
    lam = 2 * np.pi / beta
    Bs = [V.conj().T @ B @ V for B in probes]
    n = len(Bs)
    Q = sum(B @ (R[:, None] * B) for B in Bs) / n
    w = E[:, None] - E[None, :]
    d = sum(contact_derivative(E, R, a, b) for a in Bs for b in Bs) / n ** 2
    static = beta ** 2 / (2 * np.pi) * (d - float(np.sum(np.abs(Q) ** 2 * w * np.tanh(beta * w / 4))))
    dt = h_frac / lam
    total = 0.0
    for t in (np.arange(int(cut / h_frac)) + 0.5) * dt:
        c = sum(otoc(E, R, a, b, t) for a in Bs for b in Bs) / n ** 2
        total += np.cosh(lam * t) / np.sinh(lam * t) ** 2 * c
    return 2 * total * dt, static


def main():
    rng = np.random.default_rng(3)
    for n, beta in [(2, 0.5), (2, 3.0), (3, 1.0), (3, 6.0)]:
        H = random_hamiltonian(n, 2, rng, "all")
        probes = [site_op([X, Y, Z][i % 3], i, n) for i in range(n)]
        lhs, rhs = both_sides(H, probes, beta)
        print(f"n={n} beta={beta}: time integral={lhs:.10f} static formula={rhs:.10f} "
              f"relative gap={abs(lhs - rhs) / abs(rhs):.1e}", flush=True)


if __name__ == "__main__":
    main()
