"""Per-pair form of the thermal sum rule. For commuting Hermitian contractions A, B

  int cosh(l t)/sinh^2(l t) [ C_r(A,B,t) + <Q_A(t)-Q_A, Q_B(t)-Q_B> ] dt = beta^2 d_AB / (2 pi),
  Q_A = A sqrt(rho) A,  d_AB = Tr( sqrt(rho) [B,[H,A]] sqrt(rho) A B ).

If no term of H touches both sites, d_AB = 0.
"""
import numpy as np

from bound_core import contact_derivative, otoc, spectrum
from check_inequality import random_hamiltonian, site_op, X, Y, Z


def pair(H, A, B, beta, h_frac=4e-3, cut=30.0):
    E, V, R = spectrum(H, beta)
    lam = 2 * np.pi / beta
    a, b = V.conj().T @ A @ V, V.conj().T @ B @ V
    QA, QB = a @ (R[:, None] * a), b @ (R[:, None] * b)
    w = E[:, None] - E[None, :]
    dt = h_frac / lam
    total = scale = corr = 0.0
    for t in (np.arange(int(cut / h_frac)) + 0.5) * dt:
        ph = np.exp(1j * w * t) - 1
        q = float(np.real(np.sum((QA * ph) * np.conj(QB * ph))))
        # the integrand is not even for one pair: average t and -t
        c = 0.5 * (otoc(E, R, a, b, t) + otoc(E, R, a, b, -t))
        k = np.cosh(lam * t) / np.sinh(lam * t) ** 2
        total += k * (c + q)
        corr += k * q
        scale += k * c
    lhs = 2 * total * dt
    rhs = beta ** 2 * contact_derivative(E, R, a, b) / (2 * np.pi)
    return lhs, rhs, 2 * scale * dt, 2 * corr * dt


def chain(rng, n):
    """Random nearest-neighbour open chain of qubits plus random fields."""
    paulis = [X, Y, Z]
    H = 0
    for i in range(n):
        for p in paulis:
            H = H + rng.standard_normal() * site_op(p, i, n)
    for i in range(n - 1):
        for p in paulis:
            for q in paulis:
                H = H + 0.6 * rng.standard_normal() * site_op(p, i, n) @ site_op(q, i + 1, n)
    return H


def main():
    rng = np.random.default_rng(11)
    for beta in (0.5, 2.0):
        for label, H, i, j, n in [("all-to-all n=3, sites 0,1", random_hamiltonian(3, 2, rng, "all"), 0, 1, 3),
                                  ("chain n=3, sites 0,2", chain(rng, 3), 0, 2, 3),
                                  ("chain n=4, sites 0,3", chain(rng, 4), 0, 3, 4)]:
            lhs, rhs, cint, qint = pair(H, site_op(X, i, n), site_op(Y, j, n), beta)
            print(f"beta={beta} {label:26s} LHS={lhs:+.8f} RHS={rhs:+.8f} |diff|={abs(lhs - rhs):.1e} "
                  f"int C={cint:.6f} int corr={qint:+.6f}", flush=True)


if __name__ == "__main__":
    main()
