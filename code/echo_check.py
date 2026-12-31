"""Check the one-kick identity, the circuit form and the two numerical bounds on 3 qubits."""
import numpy as np

X = np.array([[0, 1], [1, 0]], float)
Z = np.diag([1.0, -1.0])
I = np.eye(2)


def site(op, i, n=3):
    out = np.eye(1)
    for j in range(n):
        out = np.kron(out, op if j == i else I)
    return out


H = sum(-site(Z, i) @ site(Z, i + 1) for i in range(2)) + sum(-1.05 * site(X, i) - 0.5 * site(Z, i) for i in range(3))
E, V = np.linalg.eigh(H)
beta = 1.0
lam = 2 * np.pi / beta
p = np.exp(-beta * E)
p /= p.sum()
R = (V * np.sqrt(p)) @ V.T
rho = R @ R


def evo(t):
    return (V * np.exp(1j * t * E)) @ V.T


for B in (site(X, 0), site(Z, 1)):
    W = np.trace(rho @ B @ H @ B) - np.trace(rho @ H)

    def G(t):
        U = evo(t) @ B @ evo(-t) @ B
        return np.trace(R @ U @ R @ U).real

    def circuit(t):
        left = evo(t) @ B @ evo(-t) @ B
        right = B @ evo(-t) @ B @ evo(t)
        tfd = R.reshape(-1)
        return (tfd @ np.kron(left, right) @ tfd).real

    print("G against circuit", max(abs(G(t) - circuit(t)) for t in (0.3, 1.1, 2.7)))
    ts = np.linspace(1e-4, 7.0, 70001)
    f = np.array([np.cosh(lam * t) / np.sinh(lam * t) ** 2 * (1 - G(t)) for t in ts[::10]])
    tt = ts[::10]
    full = 2 * (f[0] * tt[0] + np.sum((f[1:] + f[:-1]) * np.diff(tt)) / 2)
    print("left", full, "right", beta ** 2 * W / (2 * np.pi), "W", W.real)
    for h in (0.1, 0.05):
        J = int(round(beta / h))
        f = [np.cosh(lam * j * h) / np.sinh(lam * j * h) ** 2 * (1 - G(j * h)) for j in range(1, J + 1)]
        est = h * (1 - G(h)) / (lam * h) ** 2 + 2 * h * sum(f[:-1]) + h * f[-1]
        print("  step", h, "estimate with T = beta", est)

u = np.linspace(0.01, 10, 100000)
print("max u^2 K(u)", np.max(u ** 2 * np.cosh(u) / np.sinh(u) ** 2))
h = beta / 10
coef = np.array([2 * h * np.cosh(lam * j * h) / np.sinh(lam * j * h) ** 2 for j in range(1, 11)])
coef[-1] /= 2
coef[0] += h / (lam * h) ** 2
print("noise factor times lam^2 h", np.sqrt(np.sum(coef ** 2)) * lam ** 2 * h)
print("tail at T = beta", 4 / (lam * np.sinh(2 * np.pi)))
