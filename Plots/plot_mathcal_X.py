"""Show the strongest coherent multiplets in each optical channel."""

import numpy as np
import matplotlib.pyplot as plt

data = np.load("LOG/spectrum.npz", allow_pickle=False)
energy = data["pump_eV"]
labels = data["group_labels"]
colors = ["#154c79", "#d0632c", "#008679", "#874d98"]
fig, axes = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True, layout="constrained")

for ax, key, title in zip(axes, ("inter", "intra", "total"), ("Interband", "Intraband", "Total")):
    signal = abs(data["group_" + key])  # Already summed coherently.
    strongest = np.argsort(-signal.max(axis=0))[:4]
    for j, color in zip(strongest, colors):
        ax.plot(energy, signal[:, j], ".-", ms=3, color=color, label=labels[j])
    ax.plot(energy, abs(data[key][:, -1]), "--", color="0.4", label="Rest")
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_ylabel(r"$|\mathcal{X}^{(2)}_G|$ (a.u.)")
    ax.set_ylim(bottom=0)
    ax.margins(x=0.01)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="Exciton IDs", frameon=False, loc="upper left", bbox_to_anchor=(1, 1))

axes[-1].set_xlabel(r"Incident photon energy $\hbar\omega$ (eV)")
fig.savefig("mathcal_X.png", dpi=220)
plt.close(fig)
