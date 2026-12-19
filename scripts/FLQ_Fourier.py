"""Recover the electronic periodic modes from the nine phase samples."""

import numpy as np


def periodic_modes(C, t, omega):
    # Fit the one-period map L. The last row checks four periods independently.
    C0, CT, C4 = C[0], C[9], C[10]
    adj = C0.conj().swapaxes(-1, -2)
    gram = adj @ C0
    if np.max(np.linalg.cond(gram)) > 1e12:
        raise ValueError("Ill-conditioned occupied orbitals.")
    L = np.linalg.solve(gram, adj @ CT)
    L4 = np.linalg.solve(gram, adj @ C4)
    power = np.linalg.matrix_power(L, 4)
    error = 0.
    for prediction, target in ((C0 @ L, CT), (C0 @ L4, C4), (power, L4), (C0 @ power, C4)):
        relative = np.linalg.norm(prediction-target, axis=(1, 2)) / np.linalg.norm(target, axis=(1, 2))
        error = max(error, relative.max())
    if error > 1e-6:
        raise ValueError(f"T or 4T closure failed ({error:.3g}).")

    mu, V = np.linalg.eig(L)
    if np.min(abs(mu)) < 1e-300 or np.max(np.linalg.cond(V)) > 1e12:
        raise ValueError("Singular electronic mode basis.")
    eps = (-np.angle(mu) + 1j*np.log(abs(mu))) * omega / (2*np.pi)
    V /= np.sqrt(np.sum(V.conj() * (gram @ V), axis=1).real)[:, None, :]
    modes = C[:9] @ V

    # Choose the integer shift that minimizes the weight at harmonics -4 and +4.
    tau = t[:9] - t[0]
    h = np.arange(-4, 5)
    dft = np.exp(-1j * np.outer(h*omega, tau)) / 9
    best = np.full(eps.shape, np.inf)
    moment = best.copy()
    shift = np.zeros(eps.shape, int)
    coeff = np.empty((len(L), 4, 9, 8), complex)   # k, mode, harmonic, band
    for m in (0, -1, 1, -2, 2, -3, 3, -4, 4):
        phase = np.exp(1j * tau[:, None, None] * (eps + m*omega))
        trial = np.einsum("ht,tkba->kahb", dft, modes * phase[:, :, None, :], optimize=True)
        weight = np.sum(abs(trial)**2, axis=-1)
        weight /= weight.sum(axis=-1, keepdims=True)
        edge = weight[..., 0] + weight[..., -1]
        spread = weight @ ((h/4)**2)
        use = (edge < best) | ((edge == best) & (spread < moment))
        coeff[use], shift[use] = trial[use], m
        best[use], moment[use] = edge[use], spread[use]

    # Replay all eleven native samples before using a finer angular grid.
    tau = t - t[0]
    phase = np.exp(1j * np.outer(tau, h*omega))
    psi = np.einsum("th,kahb->tkba", phase, coeff, optimize=True)
    psi *= np.exp(-1j * tau[:, None, None, None] * (eps + shift*omega)[:, None, :])
    delta = (psi @ np.linalg.inv(V) - C).reshape(len(t), -1)
    replay = np.max(np.linalg.norm(delta, axis=1) / np.linalg.norm(C.reshape(len(t), -1), axis=1))
    if not np.isfinite(replay) or replay > 1e-6:
        raise ValueError(f"Electronic Floquet reconstruction failed ({replay:.3g}).")
    return coeff, dict(period_error=error, orbitals_error=replay, max_edge_weight=best.max())
