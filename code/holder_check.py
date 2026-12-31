"""Check the three inequalities behind the one-probe-chooses-the-time bound, on three qubits.

For Hermitian unitaries A, B on different sites, R = rho^(1/2), y = rho^(1/4), M = A B(-t):
  (1) m(M) <= Tr(M rho M' H) - Tr(rho H) + 2/(e beta),   m(M) = sum p_s |M_rs|^2 |E_r - E_s|
  (2) ||(A(t+h) - A(t)) B R|| <= sqrt(2h) (sqrt m(B) + sqrt m(M))
  (3) ||y ([A(t+h),B] - [A(t),B]) y||^2 <= 8 h sqrt m(A) (sqrt m(B) + sqrt m(M))
"""
import numpy as np

X = np.array([[0, 1], [1, 0]], complex)
Z = np.diag([1.0, -1.0]).astype(complex)
Y = 1j * X @ Z


def site(p, i, n=3):
    return np.kron(np.kron(np.eye(2 ** i), p), np.eye(2 ** (n - i - 1)))


def reflection(rng, i):
    v = rng.standard_normal(3)
    v /= np.linalg.norm(v)
    return site(v[0] * X + v[1] * Y + v[2] * Z, i)


def run(seed):
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    H = (G + G.conj().T) / 2 * float(rng.uniform(0.1, 5))
    beta = float(rng.uniform(0.05, 5))
    w, V = np.linalg.eigh(H)
    p = np.exp(-beta * (w - w.min()))
    p /= p.sum()
    A = V.conj().T @ reflection(rng, 0) @ V
    B = V.conj().T @ reflection(rng, 2) @ V
    R, y = np.diag(p ** 0.5), np.diag(p ** 0.25)
    gap = np.abs(w[:, None] - w[None, :])
    moment = lambda M: float(np.sum(np.abs(M) ** 2 * gap * p[None, :]))
    at = lambda O, t: np.exp(1j * t * w)[:, None] * O * np.exp(-1j * t * w)[None, :]
    worst = np.zeros(3)
    for _ in range(100):
        t = rng.uniform(-10, 10)
        h = float(10 ** rng.uniform(-5, 1))
        M = A @ at(B, -t)
        signed = float(np.sum(np.abs(M) ** 2 * (w[:, None] - w[None, :]) * p[None, :]))
        mM, mA, mB = moment(M), moment(A), moment(B)
        worst[0] = max(worst[0], mM / (signed + 2 / (np.e * beta)))
        q = np.linalg.norm((at(A, t + h) - at(A, t)) @ B @ R)
        worst[1] = max(worst[1], q / (np.sqrt(2 * h) * (np.sqrt(mB) + np.sqrt(mM))))
        D = at(A, t + h) - at(A, t)
        lhs = np.linalg.norm(y @ (D @ B - B @ D) @ y) ** 2
        worst[2] = max(worst[2], lhs / (8 * h * np.sqrt(mA) * (np.sqrt(mB) + np.sqrt(mM))))
    return worst


worst = np.max([run(s) for s in range(300)], axis=0)
print("largest left/right for (1), (2), (3): %.3f %.3f %.3f" % tuple(worst))
