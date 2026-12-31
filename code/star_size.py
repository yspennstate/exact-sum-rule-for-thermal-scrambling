"""Operator size in a star with one field:  H = Z_0 (Z_1 + ... + Z_n) + X_0  (J = 1).

The Z_a of the outer spins are conserved, so with U_m = exp(it(m Z + X)) on the centre
    X_1(t) = |up><down|_1 (x) V(M') + h.c.,   V(m) = U_{m+1} U_{m-1}^dagger,
where M' is the sum of Z_2..Z_n.  Mean size = 1 + weight on non-identity at the centre
+ total influence of the outer spins 2..n.  The formula is compared with brute force for
small n and then evaluated for large n.
"""
import itertools
from math import lgamma, log, exp, sqrt
import numpy as np

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
I = np.eye(2, dtype=complex)


def U(m, t):
    w = sqrt(m * m + 1.0)
    return np.cos(w * t) * I + 1j * np.sin(w * t) * (m * Z + X) / w


def V(m, t):
    return U(m + 1, t) @ U(m - 1, t).conj().T


def weights(k):
    """Probability of M = 2j - k for k fair signs."""
    return [(2 * j - k, exp(lgamma(k + 1) - lgamma(j + 1) - lgamma(k - j + 1) - k * log(2))) for j in range(k + 1)]


def size_formula(n, t):
    centre = 0.0
    for m, p in weights(n - 1):
        v = V(m, t)
        centre += p * (1 - abs(np.trace(v) / 2) ** 2)
    infl = 0.0
    for m, p in weights(n - 2):
        if p > 1e-16:
            d = (V(m + 1, t) - V(m - 1, t)) / 2
            infl += p * np.trace(d.conj().T @ d).real / 2
    return 1 + centre + (n - 1) * infl


def size_brute(n, t):
    def op(site, a):
        out = np.eye(1)
        for s in range(n + 1):
            out = np.kron(out, a if s == site else I)
        return out
    H = sum(op(0, Z) @ op(a, Z) for a in range(1, n + 1)) + op(0, X)
    w, v = np.linalg.eigh(H)
    Ut = (v * np.exp(1j * w * t)) @ v.conj().T
    O = Ut @ op(1, X) @ Ut.conj().T
    total = 0.0
    for string in itertools.product(range(4), repeat=n + 1):
        P = np.eye(1)
        for a in string:
            P = np.kron(P, (I, X, Y, Z)[a])
        c = np.trace(P @ O) / 2 ** (n + 1)
        total += abs(c) ** 2 * sum(1 for a in string if a)
    return total


if __name__ == "__main__":
    for n in (2, 3, 4, 5):
        for t in (0.7, 1.0, 2.3):
            print("n=%d t=%.1f  formula %.10f  brute %.10f" % (n, t, size_formula(n, t), size_brute(n, t)))
    for t in (0.5, 1.0, 2.0, 5.0):
        row = ["t=%.1f" % t]
        for n in (100, 400, 1600, 6400, 25600):
            row.append("n=%d: size/sqrt n = %.4f" % (n, size_formula(n, t) / sqrt(n)))
        d = (V(1, t) - V(-1, t)) / 2
        row.append("delta^2=%.4f" % (np.trace(d.conj().T @ d).real / 2))
        print("  ".join(row))
