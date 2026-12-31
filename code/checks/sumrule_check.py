"""Test the exact thermal sum rule

  int_R cosh(l t)/sinh^2(l t) [ avg_{a,b} C_r(B_a,B_b,t) + ||Q(t)-Q||_2^2 ] dt  =  beta^2 d_star / (2 pi),
  l = 2 pi / beta,  Q = avg_a B_a sqrt(rho) B_a,
  d_star = avg_{a,b} Tr( sqrt(rho) [B_b,[H,B_a]] sqrt(rho) B_a B_b ),
for commuting Hermitian contractions B_a.  Midpoint quadrature (the integrand is finite at t = 0).
"""
import numpy as np

from bound_core import contact_derivative, otoc, spectrum
from check_inequality import random_hamiltonian, site_op, X, Y, Z


def sum_rule(H, probes, beta, h_frac=4e-3, cut=30.0):
    E, V, R = spectrum(H, beta)
    lam = 2 * np.pi / beta
    Bs = [V.conj().T @ B @ V for B in probes]
    n = len(Bs)
    Q = sum(B @ (R[:, None] * B) for B in Bs) / n
    w = E[:, None] - E[None, :]
    dt = h_frac / lam
    ts = (np.arange(int(cut / h_frac)) + 0.5) * dt     # t > 0, integrand is even
    total = 0.0
    for t in ts:
        ph = np.exp(1j * w * t)
        dQ = float(np.sum(np.abs(Q * (ph - 1)) ** 2))
        c = sum(otoc(E, R, Bs[i], Bs[j], t) for i in range(n) for j in range(n)) / n ** 2
        total += np.cosh(lam * t) / np.sinh(lam * t) ** 2 * (c + dQ)
    lhs = 2 * total * dt
    dstar = sum(contact_derivative(E, R, Bs[i], Bs[j]) for i in range(n) for j in range(n)) / n ** 2
    return lhs, beta ** 2 * dstar / (2 * np.pi)


def contraction(rng, dim):
    """A random Hermitian contraction on one qubit (not unitary)."""
    a = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    a = (a + a.conj().T) / 2
    return a / np.linalg.norm(a, 2) * rng.uniform(0.5, 1.0)


def main():
    rng = np.random.default_rng(7)
    for case, (n, beta, kind) in enumerate([(2, 0.3, "unitary"), (2, 2.0, "unitary"), (3, 1.0, "unitary"),
                                            (3, 4.0, "unitary"), (2, 1.5, "contraction"), (3, 0.8, "contraction")]):
        H = random_hamiltonian(n, 2, rng, "all")
        if kind == "unitary":
            probes = [site_op([X, Y, Z][i % 3], i, n) for i in range(n)]
        else:
            probes = [site_op(contraction(rng, 2), i, n) for i in range(n)]
        lhs, rhs = sum_rule(H, probes, beta)
        print(f"case {case}: n={n} beta={beta} {kind:11s} LHS={lhs:.8f} RHS={rhs:.8f} "
              f"relative gap={abs(lhs - rhs) / abs(rhs):.2e}", flush=True)


if __name__ == "__main__":
    main()
