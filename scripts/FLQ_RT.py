"""Fit the native RT polarization at each of the 203 reference frequencies."""

from pathlib import Path

import numpy as np
from yambopy import YamboNLDB
from yambopy.units import speed_of_light
from FLQ_Read import HA_EV, Y

nl = YamboNLDB(folder="FS_TDSHF", calc="NL")
t = np.asarray(nl.IO_TIME_points, float).ravel()
if len(nl.Efield) != 203 or len(nl.Polarization) != 203 or not np.all(np.diff(t) > 0):
    raise ValueError("Incomplete 203-frequency real-time sweep.")

rows = []
for i, field in enumerate(nl.Efield):
    omega = float(np.ravel(field["freq_range"])[0])
    energy = HA_EV * omega
    if abs(energy - (0.5 + i*10/203)) > 1e-4 or not np.allclose(field["versor"], Y):
        raise ValueError(f"Unexpected pump or field at RT index {i}.")
    if field["name"].strip().upper() != "SOFTSIN" or not field["intensity"] > 0:
        raise ValueError("Expected the fixed SOFTSIN pump.")
    p = np.ma.asarray(nl.Polarization[i], dtype=float).filled(np.nan)
    if p.shape == (len(t), 3):
        p = p.T
    if p.shape != (3, len(t)) or t[-1]-t[0] < 2*np.pi/omega:
        raise ValueError("The real-time trace does not cover one period.")

    # Fit orders -4..4 over the last period, referenced to the field start.
    use = t > t[-1] - 2*np.pi/omega
    angle = omega * (t[use] - field["initial_time"])
    y = p[1, use]
    if not np.isfinite(y).all() or np.count_nonzero(y-y[0]) < 9:
        raise ValueError(f"Sparse RT polarization at {energy:.6f} eV.")
    matrix = np.exp(-1j * np.outer(angle, np.arange(-4, 5)))
    coeff, _, rank, _ = np.linalg.lstsq(matrix, y-y[0], rcond=None)
    if rank != 9:
        raise ValueError("Undersampled polarization.")
    F_plus = 0.5j * np.sqrt(4*np.pi * field["intensity"] / speed_of_light)
    chi = coeff[6] / F_plus**2   # Column 6 represents harmonic +2.
    rows.append([energy, chi.real, chi.imag, abs(chi)])

Path("LOG").mkdir(exist_ok=True)
np.savetxt("LOG/RT.csv", rows, delimiter=",", comments="",
           header="pump_eV,chi_real,chi_imag,chi_abs")
print("Wrote LOG/RT.csv in supercell atomic units.")
