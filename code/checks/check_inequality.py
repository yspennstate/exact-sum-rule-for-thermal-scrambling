"""Exact test of the pair-averaged thermal bound on small spin systems.

LHS = avg_{i,j} int_R exp(-2 pi |t| / beta) C_r(B_i, B_j, t) dt     (closed form in the energy basis)
MID = beta^2 d_star / (4 pi)                                        (contact lemma)
RHS = beta^2 k^2 J / (pi n)                                         (Bernstein step), J = half width / n
Claim: LHS <= MID <= RHS.  Small dimensions only (n <= 6), a check, not a sweep.
"""
import itertools
import sys

import numpy as np

X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)
I2 = np.eye(2, dtype=complex)


def site_op(op, i, n):
    out = np.array([[1.0 + 0j]])
    for s in range(n):
        out = np.kron(out, op if s == i else I2)
    return out


def random_hamiltonian(n, k, rng, kind):
    H = np.zeros((2 ** n, 2 ** n), complex)
    paulis = [X, Y, Z]
    supports = list(itertools.combinations(range(n), k))
    if kind == "chain":
        supports = [tuple((s + a) % n for a in range(k)) for s in range(n)]
    for Zs in supports:
        term = np.zeros_like(H)
        for letters in itertools.product(range(3), repeat=k):
            m = np.eye(2 ** n, dtype=complex)
            for site, a in zip(Zs, letters):
                m = m @ site_op(paulis[a], site, n)
            term += rng.standard_normal() * m
        H += term
    return (H + H.conj().T) / 2


def evaluate(H, probes, beta):
    E, V = np.linalg.eigh(H)
    p = np.exp(-beta * (E - E.min()))
    p /= p.sum()
    R = np.sqrt(p)
    lam = 2 * np.pi / beta
    Bs = [V.conj().T @ B @ V for B in probes]
    d = len(E)
    n = len(Bs)
    w = E[:, None] - E[None, :]                      # w[r,u] = E_r - E_u
    weight = np.sqrt(np.outer(p, p))                 # sqrt(rho_r rho_s)
    lhs = 0.0
    dstar = 0.0
    K = [H_e @ B - B @ H_e for B in Bs for H_e in [np.diag(E)]]
    for i in range(n):
        for j in range(n):
            A, B = Bs[i], Bs[j]
            # [A(t),B]_{rs} = sum_u A_ru B_us e^{i w_ru t} - B_ru A_us e^{i w_us t}
            T1 = np.einsum("ru,us->rus", A, B)
            T2 = -np.einsum("ru,us->rus", B, A)
            for r in range(d):
                for s in range(d):
                    amp = np.concatenate([T1[r, :, s], T2[r, :, s]])
                    freq = np.concatenate([w[r, :], w[:, s]])
                    ker = 2 * lam / (lam ** 2 + (freq[:, None] - freq[None, :]) ** 2)
                    lhs += weight[r, s] * np.real(amp @ ker @ amp.conj())
            # d_star term: Tr(R [B_b, [H, B_a]] R B_a B_b) with a = i, b = j
            Ka = K[i]
            M = B @ Ka - Ka @ B
            dstar += np.trace((R[:, None] * M * R[None, :]) @ (A @ B)).real
    lhs /= n * n
    dstar /= n * n
    half_width = (E.max() - E.min()) / 2
    return lhs, beta ** 2 * dstar / (4 * np.pi), half_width


def main():
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
    rows = []
    worst1 = worst2 = 0.0
    for n, k, kind in [(3, 2, "all"), (4, 2, "all"), (4, 2, "chain"), (4, 3, "all"), (5, 2, "chain")]:
        for beta in (0.1, 0.5, 1.0, 3.0, 10.0):
            for trial in range(2):
                H = random_hamiltonian(n, k, rng, kind)
                axis = [X, Y, Z][trial % 3]
                probes = [site_op(axis, i, n) for i in range(n)]
                lhs, mid, hw = evaluate(H, probes, beta)
                rhs = beta ** 2 * k ** 2 * (hw / n) / (np.pi * n)
                r1, r2 = lhs / mid, mid / rhs
                worst1, worst2 = max(worst1, r1), max(worst2, r2)
                rows.append((n, k, kind, beta, trial, lhs, mid, rhs))
                print(f"n={n} k={k} {kind:5s} beta={beta:5.1f}  LHS={lhs:.4e}  MID={mid:.4e}  RHS={rhs:.4e}"
                      f"  LHS/MID={r1:.3f}  MID/RHS={r2:.3f}")
    print(f"largest LHS/MID = {worst1:.4f}   largest MID/RHS = {worst2:.4f}   cases = {len(rows)}")


if __name__ == "__main__":
    main()
