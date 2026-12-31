"""Exact largest growth rate of mean operator size, over all operators.

Sites of dimension d, traceless basis l_a with tr(l_a l_b)/d = delta_ab, two-body
H = sum_{a<b} h_ab^{mu nu} l_mu(a) l_nu(b), g = norm of the (d^2-1)n coupling matrix.
In the product basis L = i[H, .] is a real antisymmetric matrix and size is diagonal,
so max d<N>/dt / <N> is the top eigenvalue of N^-1/2 (N L - L N) N^-1/2.
Claim: it is at most 2 sqrt2 d g.
"""
import itertools
import numpy as np

rng = np.random.default_rng(5)


def basis(d):
    out = [np.eye(d, dtype=complex)]
    for i in range(d):
        for j in range(i + 1, d):
            m = np.zeros((d, d), complex)
            m[i, j] = m[j, i] = 1
            out.append(m * np.sqrt(d / 2))
            m = np.zeros((d, d), complex)
            m[i, j], m[j, i] = -1j, 1j
            out.append(m * np.sqrt(d / 2))
    for k in range(1, d):
        diag = np.array([1] * k + [-k] + [0] * (d - k - 1), float)
        out.append(np.diag(diag).astype(complex) * np.sqrt(d / (k * (k + 1))))
    return out


def run(d, n, kind):
    lam = basis(d)
    q = d * d
    strings = list(itertools.product(range(q), repeat=n))
    mats = []
    for s in strings:
        m = np.eye(1)
        for a in s:
            m = np.kron(m, lam[a])
        mats.append(m)
    dim = d ** n
    vec = np.array([m.reshape(-1) for m in mats]) / np.sqrt(dim)   # orthonormal rows

    h = np.zeros((n, n, q - 1, q - 1))
    for a in range(n):
        for b in range(a + 1, n):
            if kind == "random":
                c = rng.standard_normal((q - 1, q - 1))
            elif kind == "star":
                c = rng.standard_normal((q - 1, q - 1)) * (a == 0)
            else:                                                   # one rank-one channel, all pairs
                c = np.zeros((q - 1, q - 1))
                c[0, 0] = 1.0
            h[a, b] = c
            h[b, a] = c.T
    big = h.transpose(0, 2, 1, 3).reshape(n * (q - 1), n * (q - 1))
    g = np.linalg.norm(big, 2)

    def embed(ops):
        m = np.eye(1)
        for s in range(n):
            m = np.kron(m, lam[ops.get(s, 0)])
        return m

    ham = sum(h[a, b, mu, nu] * embed({a: mu + 1, b: nu + 1})
              for a in range(n) for b in range(a + 1, n)
              for mu in range(q - 1) for nu in range(q - 1))
    images = np.array([(1j * (ham @ m - m @ ham)).reshape(-1) for m in mats]) / np.sqrt(dim)
    L = (vec.conj() @ images.T).real
    size = np.array([sum(1 for a in s if a) for s in strings], float)
    S = size[:, None] * L - L * size[None, :]
    keep = size > 0
    w = 1 / np.sqrt(size[keep])
    top = np.linalg.eigvalsh(w[:, None] * S[np.ix_(keep, keep)] * w[None, :])[-1]
    bound = 2 * np.sqrt(2) * d * g
    print("d=%d n=%d %-6s skew %.1e  top rate %.3f  bound %.3f  ratio %.3f"
          % (d, n, kind, np.abs(L + L.T).max(), top, bound, top / bound), flush=True)


for d, n in [(2, 3), (2, 4), (2, 5), (3, 2), (3, 3), (4, 2)]:
    for kind in ("random", "star", "rank1"):
        run(d, n, kind)
