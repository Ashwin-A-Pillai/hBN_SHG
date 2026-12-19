"""Norm of the signed density harmonics within each equilibrium multiplet."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

data = np.load("LOG/spectrum.npz", allow_pickle=False)
energy = data["pump_eV"]
labels = data["group_labels"]
plus, minus = data["X_plus_norm"], data["X_minus_norm"]
peak = max(plus.max(), minus.max(), 1e-30)
scale = LogNorm(peak*1e-6, peak)  # Shared color range, display only.
fig, axes = plt.subplots(1, 2, figsize=(10.3, 5.8), sharey=True, layout="constrained")
for ax, matrix, sign in zip(axes, (plus, minus), ("+2", "−2")):
    # The incident energies are unequally spaced.
    plot = ax.pcolormesh(energy, np.arange(len(labels)), np.maximum(matrix.T, peak*1e-6),
                         shading="nearest", norm=scale, cmap="magma")
    ax.set_title(f"Harmonic {sign}", loc="left")
    ax.set_xlabel(r"Incident photon energy $\hbar\omega$ (eV)")
axes[0].set_yticks(np.arange(len(labels)), labels, fontsize=8)
axes[0].set_ylabel("Equilibrium exciton IDs")
axes[0].invert_yaxis()
fig.colorbar(plot, ax=axes, label=r"Coherence norm $\|X_G^{(\pm 2)}\|$")
fig.savefig("X.png", dpi=220)
plt.close(fig)
