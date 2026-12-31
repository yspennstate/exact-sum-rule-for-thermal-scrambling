"""Data figures for the thermal sum rule paper. numpy + matplotlib only.

  python figures.py            full run, out/fig_d01.pdf ... out/fig_d16.pdf and out/checks.txt
  python figures.py --quick    very small sizes, a smoke test

Exact diagonalisation throughout. The weighted time integrals use the closed forms of the paper;
figure d01 tests them against direct time quadrature.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

QUICK = "--quick" in sys.argv
OUT = "out"
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "checks.txt"), "w")

I2 = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG.write(line + "\n")
    LOG.flush()


def site(op, i, n):
    return np.kron(np.kron(np.eye(2 ** i), op), np.eye(2 ** (n - i - 1)))


def all_to_all(n, seed):
    """Random two-body couplings of size 1/sqrt(n) between all sites, plus fields."""
    rng = np.random.default_rng(seed)
    P = [[site(p, i, n) for p in (X, Y, Z)] for i in range(n)]
    H = np.zeros((2 ** n, 2 ** n), complex)
    for i in range(n):
        for p in range(3):
            H += 0.3 * rng.standard_normal() * P[i][p]
        for j in range(i + 1, n):
            for p in range(3):
                for q in range(3):
                    H += 0.3 / np.sqrt(n) * rng.standard_normal() * (P[i][p] @ P[j][q])
    return H


def chain(n, seed=0):
    """Mixed-field Ising chain, open ends."""
    H = sum(site(Z, i, n) @ site(Z, i + 1, n) for i in range(n - 1))
    return H + sum(0.9045 * site(X, i, n) + 0.809 * site(Z, i, n) for i in range(n))


def majoranas(N):
    n = N // 2
    out = []
    for i in range(n):
        s = np.eye(1)
        for _ in range(i):
            s = np.kron(s, Z)
        for p in (X, Y):
            out.append(np.kron(np.kron(s, p), np.eye(2 ** (n - i - 1))))
    return out


def syk(N, seed, J=1.0):
    rng = np.random.default_rng(seed)
    g = majoranas(N)
    D = g[0].shape[0]
    H = np.zeros((D, D), complex)
    sig = np.sqrt(6.0 * J ** 2 / N ** 3) / 4.0      # chi = gamma / sqrt 2
    for a in range(N):
        for b in range(a + 1, N):
            ab = g[a] @ g[b]
            for c in range(b + 1, N):
                abc = ab @ g[c]
                for d in range(c + 1, N):
                    H += sig * rng.standard_normal() * (abc @ g[d])
    return H


class System:
    """Eigenbasis data for one Hamiltonian and probe family; fermion=True uses anticommutators."""

    def __init__(self, H, probes, beta, fermion=False):
        E, V = np.linalg.eigh(H)
        p = np.exp(-beta * (E - E.min()))
        p /= p.sum()
        self.E, self.beta, self.fermion = E, beta, fermion
        self.rho, self.R, self.y = p, np.sqrt(p), p ** 0.25
        self.B = [V.conj().T @ b @ V for b in probes]
        self.n = len(self.B)
        self.w = E[:, None] - E[None, :]
        self.lam = 2 * np.pi / beta
        self.kw = self.w * np.tanh(beta * self.w / 4)

    def Q(self, i):
        return self.B[i] @ (self.R[:, None] * self.B[i])

    def d(self, i, j):
        A, B = self.B[i], self.B[j]
        KA = self.w * A
        M = (self.R[:, None] * (KA @ B) * self.R[None, :])
        val = np.sum(M * (A @ B).T)
        sign = -1.0 if (self.fermion and i != j) else 1.0
        return float(-2 * np.real(sign * val))

    def pair_integral(self, i, j, dij=None, Qi=None, Qj=None):
        dij = self.d(i, j) if dij is None else dij
        Qi = self.Q(i) if Qi is None else Qi
        Qj = self.Q(j) if Qj is None else Qj
        corr = float(np.real(np.sum(Qi * Qj.conj() * self.kw)))
        return self.beta ** 2 / (2 * np.pi) * (dij - corr)

    def averaged(self):
        """(d, integral of K Cbar) for the uniform family, all pairs."""
        Q = sum(self.Q(i) for i in range(self.n)) / self.n
        d = sum(self.d(i, j) for i in range(self.n) for j in range(self.n)) / self.n ** 2
        sub = float(np.sum(np.abs(Q) ** 2 * self.kw))
        return d, self.beta ** 2 / (2 * np.pi) * (d - sub)

    def C(self, i, j, t):
        ph = np.exp(1j * self.E * t)
        At = ph[:, None] * self.B[i] * ph.conj()[None, :]
        sign = 1.0 if (self.fermion and i != j) else -1.0
        M = At @ self.B[j] + sign * (self.B[j] @ At)
        M = self.y[:, None] * M * self.y[None, :]
        return float(np.vdot(M, M).real)

    def Cbar(self, t, pairs=None):
        pairs = pairs or [(i, j) for i in range(self.n) for j in range(self.n)]
        return sum(self.C(i, j, t) for i, j in pairs) / len(pairs)

    def defect(self):
        Q = sum(self.Q(i) for i in range(self.n)) / self.n
        M = float(np.real(np.sum(Q * Q.T)))
        F0 = 0.0
        for i in range(self.n):
            for j in range(self.n):
                A = self.y[:, None] * self.B[i] * self.y[None, :]
                Bm = self.B[j]
                P = A @ Bm
                sign = -1.0 if (self.fermion and i != j) else 1.0
                F0 += sign * float(np.real(np.sum(P * P.T)))
        return M - F0 / self.n ** 2

    def L(self):
        return sum(np.linalg.norm(self.w * B * self.R[None, :]) for B in self.B) / self.n


def width(H):
    E = np.linalg.eigvalsh(H)
    return 0.5 * (E.max() - E.min())


def spin_probes(n):
    return [site([X, Y, Z][i % 3], i, n) for i in range(n)]


def save(name, xlabel, ylabel, logy=False, logx=False, legend=True, title=None):
    if xlabel:
        plt.xlabel(xlabel)
    if ylabel:
        plt.ylabel(ylabel)
    if logy:
        plt.yscale("log")
    if logx:
        plt.xscale("log")
    if legend:
        plt.legend(frameon=False, fontsize=8)
    if title:
        plt.title(title, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close()
    say("wrote", name)


def new():
    plt.figure(figsize=(5.2, 3.4))


def d01():
    """Closed form against time quadrature."""
    xs, ys = [], []
    rng = np.random.default_rng(1)
    for k in range(3 if QUICK else 24):
        n = 2 + k % 3 if not QUICK else 2
        beta = float(rng.uniform(0.3, 4.0))
        S = System(all_to_all(n, 100 + k), spin_probes(n), beta)
        _, exact = S.averaged()
        h = 0.01
        ts = (np.arange(int(30 / h)) + 0.5) * h / S.lam
        vals = [np.cosh(S.lam * t) / np.sinh(S.lam * t) ** 2 * S.Cbar(t) for t in ts]
        quad = 2 * sum(vals) * h / S.lam
        xs.append(exact)
        ys.append(quad)
        say(f"d01 n={n} beta={beta:.3f} closed={exact:.8f} quadrature={quad:.8f} gap={abs(exact - quad) / exact:.1e}")
    new()
    m = max(xs) * 1.3
    plt.plot([min(xs) / 2, m], [min(xs) / 2, m], color="0.6", lw=1)
    plt.plot(xs, ys, "o", ms=4)
    save("fig_d01", "closed form (equilibrium data)", "time integral", logy=True, logx=True, legend=False)


def curves(name, sizes, make, fermion=False, beta=1.0, k=2):
    new()
    for n, style in zip(sizes, ["-", "--", ":"]):
        H, probes = make(n)
        S = System(H, probes, beta, fermion)
        delta, L = S.defect(), S.L()
        xs = np.linspace(0, 10, 11 if QUICK else 81)
        c = [S.Cbar(x / S.lam) for x in xs]
        env = 4 * np.sqrt(beta * L * delta * np.cosh(xs)) + 8 * delta * np.cosh(xs)
        line, = plt.plot(xs, c, style, label=f"{len(probes)} probes")
        plt.plot(xs, env, style, color=line.get_color(), alpha=0.4)
        say(f"{name} probes={len(probes)} Delta={delta:.5f} L={L:.4f} max C/envelope={max(np.array(c) / env):.4f}")
    plt.ylim(1e-3, 30)
    save(name, r"$2\pi t/\beta$", r"$\overline{C}(t)$ (dark), envelope (light)", logy=True)


def family():
    """Static data against size for the three models."""
    beta = 1.0
    sizes = [3, 4] if QUICK else [3, 4, 5, 6, 7, 8, 9, 10]
    Ns = [6, 8] if QUICK else [8, 10, 12, 14, 16, 18, 20]
    res = {}
    for label, k, items in [("all-to-all", 2, sizes), ("chain", 2, sizes), ("SYK", 4, Ns)]:
        rows = []
        for n in items:
            seeds = range(1 if label == "chain" or QUICK else 4)
            vals = []
            for s in seeds:
                if label == "SYK":
                    H, probes = syk(n, s), majoranas(n)
                else:
                    H = all_to_all(n, s) if label == "all-to-all" else chain(n)
                    probes = spin_probes(n)
                S = System(H, probes, beta, label == "SYK")
                d, integ = S.averaged()
                J = width(H) / len(probes)
                delta = S.defect()
                vals.append((n * d / (4 * k * k * J), n * integ / (2 * beta ** 2 * k * k * J / np.pi),
                             n * delta / (2 * k * k * beta * J / np.pi)))
                say(f"family {label} n={n} seed={s} d={d:.6f} integral={integ:.6f} Delta={delta:.6f} J={J:.4f}")
            rows.append((n,) + tuple(np.mean(vals, axis=0)))
        res[label] = np.array(rows)
    for idx, name, ylab in [(1, "fig_d05", r"$n\,d\,/\,4k^2J$"), (2, "fig_d06", r"$n\int K\overline{C}\;/\;(2\beta^2k^2J/\pi)$"),
                            (3, "fig_d07", r"$n\,\Delta\,/\,(2k^2\beta J/\pi)$")]:
        new()
        for label, a in res.items():
            plt.plot(a[:, 0], a[:, idx], "o-", label=label)
        plt.axhline(1.0, color="0.6", lw=1)
        save(name, "number of probes", ylab + "  (the theorem: at most 1)", logy=True)


def d08_d12():
    n = 3 if QUICK else 7
    H = all_to_all(n, 0)
    betas = np.logspace(-1.3, 1.2, 4 if QUICK else 30)
    a, b, c = [], [], []
    for beta in betas:
        S = System(H, spin_probes(n), beta)
        d, integ = S.averaged()
        top = beta ** 2 * d / (2 * np.pi)
        a.append(integ)
        b.append(top)
        c.append(1 - integ / top)
    new()
    plt.plot(betas, a, label=r"$\int K\overline{C}\,dt$")
    plt.plot(betas, b, "--", label=r"$\beta^2 d/2\pi$")
    save("fig_d08", r"$\beta$", "", logy=True, logx=True)
    new()
    plt.plot(betas, c)
    save("fig_d12", r"$\beta$", "subtracted fraction of $d$", logx=True, legend=False)


def d09():
    n = 4 if QUICK else 9
    new()
    for beta, mark in [(0.5, "o"), (2.0, "s")]:
        S = System(chain(n), [site(X, i, n) for i in range(n)], beta)
        r, val = [], []
        for j in range(2, n):
            v = S.pair_integral(0, j)
            say(f"d09 beta={beta} distance={j} d={S.d(0, j):.2e} integral={v:.6e}")
            r.append(j)
            val.append(v)
        plt.plot(r, val, mark + "-", label=rf"$\beta={beta}$")
    save("fig_d09", "distance between the two probes", r"$\int K\,C\,dt=-\int K\,\mathrm{Tr}\,\delta_A\delta_B\,dt$", logy=True)


def d10():
    n = 3 if QUICK else 7
    H = all_to_all(n, 2)
    new()
    for beta, mark in [(0.3, "o"), (1.0, "s"), (3.0, "^")]:
        S = System(H, spin_probes(n), beta)
        xs, ys = [], []
        for i in range(n):
            kick = S.d(i, i) * beta / 2                  # relative entropy of the kick
            xs.append(beta * kick / np.pi)
            ys.append(S.pair_integral(i, i))
        plt.plot(xs, ys, mark, label=rf"$\beta={beta}$")
    lim = plt.xlim()
    plt.plot(lim, lim, color="0.6", lw=1)
    save("fig_d10", r"$\beta S_B/\pi$", r"$\int K\,C(B,B,t)\,dt$", logy=True, logx=True)


def d11():
    Ns = [6, 8] if QUICK else [8, 10, 12, 14, 16, 18, 20]
    new()
    for beta, mark in [(1.0, "o"), (4.0, "s")]:
        means, maxes = [], []
        for N in Ns:
            vals = []
            for s in range(1 if QUICK else 6):
                S = System(syk(N, 10 + s), majoranas(N), beta, True)
                for j in (1, N // 2, N - 1):
                    vals.append(S.pair_integral(0, j) * (N - 1) / beta ** 2)
            means.append(np.mean(vals))
            maxes.append(np.max(vals))
            say(f"d11 beta={beta} N={N} mean={means[-1]:.5f} max={maxes[-1]:.5f} (theorem: mean <= 1.6)")
        plt.plot(Ns, means, mark + "-", label=rf"mean, $\beta J={beta}$")
        plt.plot(Ns, maxes, mark + ":", label=rf"largest, $\beta J={beta}$")
    plt.axhline(1.6, color="0.6", lw=1)
    plt.legend(frameon=False, fontsize=8, loc="center right")
    save("fig_d11", "number of Majorana modes $N$", r"$(N-1)\int K\,C_{ij}\,/\,\beta^2J$", logy=True,
         legend=False)


def d13():
    n = 4 if QUICK else 8
    S = System(chain(n), [site(X, i, n) for i in range(n)], 0.25)
    ts = np.linspace(0, 3.0, 8 if QUICK else 90)
    M = np.array([[S.C(0, j, t) for t in ts] for j in range(n)])
    new()
    plt.imshow(M, aspect="auto", origin="lower", extent=[0, ts[-1], -0.5, n - 0.5])
    plt.colorbar(label=r"$C(X_0,X_j,t)$")
    save("fig_d13", "time", "site $j$", legend=False)


def d14():
    n = 4 if QUICK else 8
    rng = np.random.default_rng(4)
    edges = [(i, (i + 1) % n) for i in range(n)] + [(0, n // 2)]
    H = sum(rng.standard_normal() * site(p, i, n) @ site(q, j, n) for i, j in edges for p in (X, Y, Z) for q in (X, Z))
    H = H + sum(0.7 * site(X, i, n) + 0.4 * site(Z, i, n) for i in range(n))
    S = System(H, [site(Y, i, n) for i in range(n)], 1.0)
    D = np.array([[S.d(i, j) for j in range(n)] for i in range(n)])
    I = np.array([[S.pair_integral(i, j) for j in range(n)] for i in range(n)])
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for a, M, t in [(ax[0], np.abs(D), r"$|d(A_i,B_j)|$"), (ax[1], I, r"$\int K\,C_{ij}\,dt$")]:
        im = a.imshow(M)
        a.set_title(t, fontsize=9)
        fig.colorbar(im, ax=a, shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_d14.pdf"))
    plt.close()
    say("wrote fig_d14; largest |d| off the graph:",
        max(abs(D[i, j]) for i in range(n) for j in range(n) if i != j and (i, j) not in edges and (j, i) not in edges))


def d15():
    n = 3 if QUICK else 6
    beta = 1.0
    S = System(all_to_all(n, 1), spin_probes(n), beta)
    ts = np.linspace(-0.6, 0.6, 9 if QUICK else 81)
    vs = np.linspace(-beta / 4, beta / 4, 7 if QUICK else 41)
    Q = sum(S.Q(i) for i in range(n)) / n
    M = float(np.real(np.sum(Q * Q.T)))
    Ys = [S.y[:, None] * B for B in S.B]
    g = np.zeros((len(vs), len(ts)))
    for a, v in enumerate(vs):
        for b, t in enumerate(ts):
            ph = np.exp(1j * (t + 1j * v) * S.w)
            acc = 0.0
            As = [S.y[:, None] * (ph * B) * S.y[None, :] for B in S.B]
            for i in range(n):
                for j in range(n):
                    P = As[i] @ S.B[j]
                    acc += np.sum(P * P.T)
            g[a, b] = M - float(np.real(acc)) / n ** 2
    say("d15 smallest value of g on the strip:", g.min())
    new()
    plt.contourf(ts, vs, g, 24)
    plt.colorbar(label=r"$M-\mathrm{Re}\,F$")
    save("fig_d15", r"$t$", r"$\mathrm{Im}\,z$", legend=False)


def d16():
    sizes = [3, 4] if QUICK else [3, 4, 5, 6, 7, 8]
    beta = 4.0
    new()
    for theta, mark in [(0.05, "o"), (0.1, "s"), (0.2, "^")]:
        ns, tx = [], []
        for n in sizes:
            times = []
            for s in range(1 if QUICK else 3):
                S = System(all_to_all(n, s), spin_probes(n), beta)
                pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
                for x in np.linspace(0.05, 12, 30 if QUICK else 240):
                    if S.Cbar(x / S.lam, pairs) >= theta:
                        times.append(x)
                        break
            if times:
                ns.append(n)
                tx.append(np.mean(times))
                say(f"d16 threshold={theta} n={n} mean first crossing 2 pi t/beta={tx[-1]:.3f}")
        plt.plot(np.log(ns), tx, mark + "-", label=rf"threshold {theta}")
    save("fig_d16", r"$\log n$", r"first crossing, $2\pi t/\beta$")


if __name__ == "__main__":
    d01()
    curves("fig_d02", [3, 4] if QUICK else [4, 6, 8], lambda n: (all_to_all(n, 0), spin_probes(n)))
    curves("fig_d03", [3, 4] if QUICK else [4, 6, 8], lambda n: (chain(n), spin_probes(n)))
    curves("fig_d04", [6, 8] if QUICK else [8, 12, 16], lambda N: (syk(N, 0), majoranas(N)), fermion=True, k=4)
    family()
    d08_d12()
    d09()
    d10()
    d11()
    d13()
    d14()
    d15()
    d16()
    say("done")
