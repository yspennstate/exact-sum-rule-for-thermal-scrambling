"""Core routines for the pair-averaged thermal bound (exact, energy basis, numpy).

C_r(t) = || rho^{1/4} [A(t), B] rho^{1/4} ||_2^2 = 2 Tr(A(t) R A(t) B R B) - 2 Re Tr(R A(t) B R A(t) B),
R = rho^{1/2}.  Every time integral against exp(-lam |t|) is done in closed form, lam = 2 pi / beta.
"""
import numpy as np


def spectrum(H, beta):
    E, V = np.linalg.eigh(H)
    p = np.exp(-beta * (E - E.min()))
    p /= p.sum()
    return E, V, np.sqrt(p)


def laplace_kernel(freq, lam):
    """int_R exp(-lam |t|) exp(i freq t) dt."""
    return 2 * lam / (lam * lam + freq * freq)


def pair_integral(E, R, A, B, lam, w=None, k1=None):
    """int_R exp(-lam |t|) C_r(A, B, t) dt for A, B given in the energy basis."""
    if w is None:
        w = E[:, None] - E[None, :]
    if k1 is None:
        k1 = laplace_kernel(w, lam)
    ARA = A @ (R[:, None] * A)
    BRB = B @ (R[:, None] * B)
    norm_term = np.sum(ARA * BRB.T * k1)
    F = R[:, None] * A
    cross = 0.0
    for r in range(len(E)):                          # one r at a time: d^3 memory
        left = F[r, :, None] * B                     # [u,s] = R_r A_ru B_us
        right = F * B[:, r][None, :]                 # [s,v] = R_s A_sv B_vr
        freq = w[r, :, None, None] + w[None, :, :]   # [u,s,v] = w_ru + w_sv
        cross = cross + np.sum(left[:, :, None] * right[None, :, :] * laplace_kernel(freq, lam))
    return float(2 * norm_term.real - 2 * cross.real)


def otoc(E, R, A, B, t):
    """C_r(A, B, t) at one time, A, B in the energy basis."""
    ph = np.exp(1j * E * t)
    At = ph[:, None] * A * ph.conj()[None, :]
    C = At @ B - B @ At
    s = np.sqrt(R)
    M = s[:, None] * C * s[None, :]
    return float(np.vdot(M, M).real)


def contact_derivative(E, R, A, B):
    """Tr(R [B, [H, A]] R A B), the static derivative entering d_star."""
    Ka = E[:, None] * A - A * E[None, :]
    M = B @ Ka - Ka @ B
    return float(np.trace((R[:, None] * M * R[None, :]) @ (A @ B)).real)


def evaluate(H, probes, beta):
    """Return (LHS, contact bound, half width) for the pair average over all probes."""
    E, V, R = spectrum(H, beta)
    lam = 2 * np.pi / beta
    Bs = [V.conj().T @ B @ V for B in probes]
    n = len(Bs)
    w = E[:, None] - E[None, :]
    k1 = laplace_kernel(w, lam)
    lhs = sum(pair_integral(E, R, Bs[i], Bs[j], lam, w, k1) for i in range(n) for j in range(n)) / n ** 2
    dstar = sum(contact_derivative(E, R, Bs[i], Bs[j]) for i in range(n) for j in range(n)) / n ** 2
    half_width = (E.max() - E.min()) / 2
    return lhs, beta ** 2 * dstar / (4 * np.pi), half_width
