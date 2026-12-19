"""Interband, intraband and total yyy susceptibility."""

from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

data = np.load("LOG/spectrum.npz", allow_pickle=False)
energy = data["pump_eV"]
chi = data["chi_total"]
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.2, 6.2), sharex=True, layout="constrained")

if Path("LOG/RT.csv").exists():
    rt = np.genfromtxt("LOG/RT.csv", names=True, delimiter=",")
    top.plot(rt["pump_eV"], rt["chi_abs"], color="#919ba7", lw=2.5, label="Real time")
for key, label, color in [("inter", "Interband", "#037d85"), ("intra", "Intraband", "#c46724"),
                          ("total", "Total", "#182e4c")]:
    top.plot(energy, abs(data["chi_" + key]), ".-", color=color, label=label)
top.set_title("Monolayer hBN   /   Second harmonic", loc="left")
top.set_ylabel(r"$|\chi^{(2)}_{yyy}|$ (a.u.)")
bottom.axhline(0, color="0.8", lw=0.8)
bottom.plot(energy, chi.real, ".-", color="#184e89", label="Real")
bottom.plot(energy, chi.imag, ".-", color="#ae4653", label="Imaginary")
bottom.set_ylabel(r"$\chi^{(2)}_{yyy}$ (a.u.)")
bottom.set_xlabel(r"Incident photon energy $\hbar\omega$ (eV)")
for ax in (top, bottom):
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=2)
    ax.margins(x=0.01)

fig.savefig("chi.png", dpi=220)
plt.close(fig)
