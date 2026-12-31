"""Check the operator-size bound for two-body spin Hamiltonians on a few qubits.

H = sum_{a<b} h[a,x,b,y] s_a^x s_b^y + fields, g = operator norm of the 3n x 3n matrix h.
L_+ is the part of O -> i[H,O] that raises the number of occupied sites. Claims:
  (1) the norm of L_+ from size s to size s+1 is at most 2 sqrt(2) g sqrt(s (s+1));
  (2) <size>(t) <= <size>(0) exp(4 sqrt(2) g t).
"""
import itertools

import numpy as np

EPS = {(1, 2): (3, 1), (2, 3): (1, 1), (3, 1): (2, 1),
       (2, 1): (3, -1), (3, 2): (1, -1), (1, 3): (2, -1)}


def liouvillian(n, h, f):
    strings = list(itertools.product(range(4), repeat=n))
    index = {s: k for k, s in enumerate(strings)}
    L = np.zeros((4 ** n, 4 ** n))
    for k, S in enumerate(strings):
        for a in range(n):
            mu = S[a]
            if not mu:
                continue
            for al in range(1, 4):
                if al == mu:
                    continue
                nu, sign = EPS[(al, mu)]
                T = list(S)
                T[a] = nu
                L[index[tuple(T)], k] += -2 * sign * f[a, al - 1]
                for b in range(n):
                    if b == a:
                        continue
                    for be in range(1, 4):
                        c = h[a, al - 1, b, be - 1]
                        if S[b] == 0:
                            U = list(T)
                            U[b] = be
                            L[index[tuple(U)], k] += -2 * sign * c
                        elif S[b] == be:
                            U = list(T)
                            U[b] = 0
                            L[index[tuple(U)], k] += -2 * sign * c
    size = np.array([sum(1 for v in s if v) for s in strings])
    return L, size


def run(n, seed, kind):
    rng = np.random.default_rng(seed)
    M = rng.standard_normal((3 * n, 3 * n)) if kind == "random" else np.ones((3 * n, 3 * n))
    M = M + M.T
    for a in range(n):
        M[3 * a:3 * a + 3, 3 * a:3 * a + 3] = 0
    M /= np.linalg.norm(M, 2)
    h = M.reshape(n, 3, n, 3)
    f = rng.standard_normal((n, 3))
    L, size = liouvillian(n, h, f)
    skew = np.abs(L + L.T).max()
    step = 0.0
    for s in range(1, n):
        block = L[np.ix_(size == s + 1, size == s)]
        step = max(step, np.linalg.norm(block, 2) / (2 * np.sqrt(2) * np.sqrt(s * (s + 1))))
    w, V = np.linalg.eigh(1j * L)
    O = np.zeros(4 ** n)
    start = np.flatnonzero(size == 1)
    O[start] = rng.standard_normal(len(start))
    O /= np.linalg.norm(O)
    c = V.conj().T @ O
    worst = 0.0
    for t in np.linspace(0.02, 12, 120):
        Ot = V @ (np.exp(-1j * w * t) * c)
        mean = float(size @ np.abs(Ot) ** 2)
        worst = max(worst, np.log(mean) / (4 * np.sqrt(2) * t))
    return skew, step, worst


for kind in ("random", "uniform"):
    for n in (3, 4, 5):
        res = np.array([run(n, s, kind) for s in range(6 if n < 5 else 2)])
        print("%-7s n=%d  skew %.0e  step ratio %.3f  growth-rate ratio %.3f"
              % (kind, n, res[:, 0].max(), res[:, 1].max(), res[:, 2].max()), flush=True)
