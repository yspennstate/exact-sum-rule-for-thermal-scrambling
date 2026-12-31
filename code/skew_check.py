"""Check the bound on the physical commutator against the regularized one, on three qubits.

For X = [A(t),B] and C_s = Tr(rho^(1-s) X' rho^s X):
  C_0 - C_{1/2} = ||[R,X]||^2 / 2,  R = rho^(1/2),
  C_{1/2} <= C_s <= C_0 <= C_{1/2} + 2 (||[R,A]|| + ||[R,B]||)^2   (Hilbert-Schmidt norms).
"""
import numpy as np

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)


def site(p, i, n=3):
    return np.kron(np.kron(np.eye(2 ** i), p), np.eye(2 ** (n - i - 1)))


def run(seed):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    H = (M + M.conj().T) / 2
    beta = float(rng.uniform(0.05, 4))
    w, V = np.linalg.eigh(H)
    p = np.exp(-beta * (w - w.min()))
    p /= p.sum()
    A = V.conj().T @ site((X, Y, Z)[rng.integers(3)], 0) @ V
    B = V.conj().T @ site((X, Y, Z)[rng.integers(3)], 2) @ V
    P = lambda s: np.diag(p ** s).astype(complex)
    R = P(0.5)
    hs = np.linalg.norm
    static = 2 * (hs(R @ A - A @ R) + hs(R @ B - B @ R)) ** 2
    ident = order = 0.0
    ratio = 0.0
    for t in rng.uniform(-20, 20, 40):
        ph = np.exp(1j * t * w)
        At = ph[:, None] * A * ph.conj()[None, :]
        K = At @ B - B @ At
        C = lambda s: np.trace(P(1 - s) @ K.conj().T @ P(s) @ K).real
        c0, ch, cs = C(0), C(0.5), C(float(rng.uniform(0, 1)))
        ident = max(ident, abs(c0 - ch - hs(R @ K - K @ R) ** 2 / 2))
        order = max(order, ch - cs, cs - c0)
        ratio = max(ratio, (c0 - ch) / static)
    return ident, order, ratio


res = [run(s) for s in range(200)]
print("largest identity error %.1e" % max(r[0] for r in res))
print("largest ordering violation %.1e" % max(r[1] for r in res))
print("largest (C0 - C_half) / static bound %.3f" % max(r[2] for r in res))
