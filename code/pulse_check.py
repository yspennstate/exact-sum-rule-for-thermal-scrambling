"""Two Ising star pulses with one rotation of the central spin between them
turn X on a leaf into a Pauli string on every site, while ||H|| stays n J."""
import numpy as np

I = np.eye(2)
X = np.array([[0, 1], [1, 0]], complex)
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1.0, -1.0]).astype(complex)


def on(n_sites, ops):
    m = np.eye(1)
    for a in range(n_sites):
        m = np.kron(m, ops.get(a, I))
    return m


def expm_h(h, t):
    w, v = np.linalg.eigh(h)
    return (v * np.exp(1j * w * t)) @ v.conj().T


for n in (2, 3, 4, 5, 6, 7):
    N = n + 1                      # spin 0 is the centre
    H = sum(on(N, {0: Z, a: Z}) for a in range(1, N))
    pulse = expm_h(H, np.pi / 4)
    turn = expm_h(on(N, {0: Y}), np.pi / 4)
    O = on(N, {1: X})
    for U in (pulse, turn, pulse):
        O = U @ O @ U.conj().T
    # weight of O on strings that are the identity at site a
    worst = 0.0
    for a in range(N):
        keep = sum(on(N, {a: P}) @ O @ on(N, {a: P}) for P in (I, X, Y, Z)) / 4
        worst = max(worst, np.linalg.norm(keep) ** 2 / 2 ** N)
    print(n, "width", round(float(np.abs(np.linalg.eigvalsh(H)).max()), 6),
          "max identity weight over sites %.2e" % worst)
