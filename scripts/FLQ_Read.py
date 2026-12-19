"""Read the scalar hBN lattice, LUMEN checkpoints and forward Berry links."""

from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from yambopy import YamboLatticeDB, YamboNLDB
from yambopy.units import speed_of_light

HA_EV = 27.2113834   # LUMEN energy scale
Y = np.array([0., 1., 0.])
MESH = np.array([8, 8, 1])  # Full, unshifted QE mesh
NK = int(np.prod(MESH))


def lattice(save, driven=False):
    save = Path(save)
    lat = YamboLatticeDB.from_db_file(filename=str(save / "ns.db1"), Expand=True)
    with Dataset(save / "ns.db1") as db:
        spin = int(db["DIMENSIONS"][12])
        bands = db["EIGENVALUES"].shape[-1]
    if sorted(lat.atomic_numbers) != [5, 7] or lat.nelectrons != 8:
        raise ValueError(f"{save} needs one B, one N and eight electrons.")
    if spin != 1 or lat.spinor_components != 1 or lat.mag_syms or bands < 80:
        raise ValueError("Expected scalar, nonmagnetic hBN with at least 80 bands.")
    z = np.asarray(lat.car_atomic_positions) @ np.linalg.inv(lat.lat)
    dz = z[1, 2] - z[0, 2]
    if abs(dz - round(dz)) > 1e-5 or not np.allclose(lat.lat[:2, 2], 0, atol=1e-5):
        raise ValueError("Expected a planar monolayer in the xy plane.")

    k = np.asarray(lat.red_kpoints)
    scaled = k * MESH
    cells = np.rint(scaled).astype(int) % MESH
    if (len(k) != NK or len(np.unique(cells, axis=0)) != NK
            or not np.allclose(scaled, np.rint(scaled), rtol=0, atol=5e-5)):
        raise ValueError("Expected the unshifted 8 x 8 x 1 grid.")
    if driven and (lat.time_rev or not np.allclose(lat.sym_car @ Y, Y, atol=2e-6, rtol=0)):
        raise ValueError("Check FixSymm, the y field and RmTimeRev.")
    return lat


def read_record(folder, expected_eV, lat):
    """Return eleven required checkpoints, the pump, the links and the y trace."""
    nl = YamboNLDB(folder=str(folder.parent), calc=folder.name)
    if len(nl.Efield) != 1 or any(f["intensity"] > 0 for f in nl.Efield_general[1:]):
        raise ValueError("Each FLQ record needs exactly one active field.")
    field = nl.Efield[0]
    omega = float(np.ravel(field["freq_range"])[0])
    if not np.isclose(omega * HA_EV, expected_eV, rtol=0, atol=1e-4):
        raise ValueError(f"{folder} has the wrong frequency for this pump list.")
    direction = np.asarray(field["versor"], float)
    if (field["name"].strip().upper() != "SOFTSIN" or not field["intensity"] > 0
            or not np.allclose(direction, Y, atol=1e-7, rtol=0)):
        raise ValueError("Expected the fixed y-polarized SOFTSIN field.")

    # Original zero-based rows 1..9, 10 and 11 are the phase grid, T and 4T.
    with Dataset(folder / "ndb.RT_V_bands") as db:
        bands = np.ravel(db["RT_bands_kpts"][:])[:2]
        order = abs(int(np.ravel(db["IO_Floquet_order"][:])[0]))
        if list(bands) != [1, 8] or order != 4:
            raise ValueError("Expected NLBands 1..8 and FLOrder 4.")
        clock = db["IO_TIME_points"]
        t = np.ma.asarray(clock[:], dtype=float).filled(np.nan).ravel()[1:12]
        unit = str(getattr(clock, "units", "")).lower().strip()
        if unit in ("fs", "femtosecond", "femtoseconds"):
            t /= 0.024188843265857
        elif unit not in ("", "au", "a.u.", "a.u", "atomic units", "atomic_units"):
            raise ValueError(f"Unknown checkpoint time unit {unit}")
    fractions = np.r_[np.arange(9) / 9, 1., 4.]
    if len(t) != 11 or not np.allclose((t-t[0])*omega/(2*np.pi), fractions, atol=1e-8, rtol=0):
        raise ValueError("Missing or mistimed Floquet checkpoints.")

    with Dataset(folder / "ndb.RT_V_bands_K_section") as db:
        v = db["V_bands"]
        axes = ("V_bands_IO_time_step", "n_sp_pol", "QP_nk", "RT_nbands", "nb_full", "complex")
        order = [v.dimensions.index(name) for name in axes]
        selection = [slice(None)] * 6
        selection[order[0]] = slice(1, 12)
        a = np.ma.asarray(v[tuple(selection)], dtype=float).filled(np.nan).transpose(order)
        if a.shape[:4] != (11, 1, len(lat.ibz_kpoints), 8) or a.shape[-1] != 2:
            raise ValueError(f"Unexpected V_bands shape {a.shape}")
        C = a[:, 0, ..., 0] + 1j * a[:, 0, ..., 1]
    norms = np.linalg.norm(C[0], axis=1).max(axis=0)
    if not np.array_equal(np.flatnonzero(norms > 1e-10), np.arange(4)):
        raise ValueError("Expected occupied slots 1..4.")
    C = C[..., :4]

    with Dataset(folder / "ndb.Overlap") as db:
        d = db["DIP_S"]
        if d.shape[:3] != (1, NK, 6) or d.shape[3] != d.shape[4] or d.shape[3] < 8 or d.shape[5] != 2:
            raise ValueError(f"Unexpected DIP_S shape {d.shape}")
        if "Bands" in db.variables:
            bands = np.ravel(db["Bands"][:])
            if len(bands) == 2 and bands[1]-bands[0]+1 == d.shape[3] and bands[0] != 1:
                raise ValueError("Overlaps must start at band one.")
        a = np.ma.asarray(d[0, :, :2, :8, :8, :], dtype=float).filled(np.nan)
        # DIP_S stores the two band indices in reverse order.
        links = (a[..., 0] + 1j * a[..., 1]).swapaxes(-1, -2)
    if not np.isfinite(C).all() or not np.isfinite(links).all():
        raise ValueError("Masked or missing native data.")

    # F_plus multiplies exp(-i omega (t-t0)).
    delay = t[0] - field["initial_time"]
    if delay < 0:
        raise ValueError("Floquet samples start before the field.")
    amplitude = np.sqrt(4 * np.pi * field["intensity"] / speed_of_light)
    F_plus = 0.5j * amplitude * np.exp(-1j * omega * delay)
    return C, links, t, nl, omega, F_plus
