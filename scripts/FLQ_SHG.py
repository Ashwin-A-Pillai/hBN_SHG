"""Finite-field yyy second harmonic. Optical rows end with the residual field."""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from FLQ_Fourier import periodic_modes
from FLQ_Read import read_record, HA_EV, MESH


def graph(C, mapping):
    # Z = Cc Cv^-1. Right multiplication by a mode rotation cancels here.
    v = C[:, :4]
    if np.linalg.svd(v, compute_uv=False).min() < 1e-7:
        raise ValueError("The occupied graph is singular.")
    return (C[:, 4:] @ np.linalg.inv(v))[mapping]


def berry_rows(z, axes):
    """Euler allocation dG_p[Z]/p for degrees 1..6 and a direct determinant."""
    F = np.zeros((6, *z.shape), complex)
    exact = 0.
    bound = 0.
    zd = z.conj().swapaxes(-1, -2)
    for j, inv, vc, cv, cc, weight in axes:
        # Relative link at sZ is I + s a + s² b.
        a = inv @ (vc @ z[j] + zd @ cv)
        b = inv @ zd @ cc @ z[j]
        radius = np.linalg.norm(a, axis=(1, 2)) + np.linalg.norm(b, axis=(1, 2))
        bound = max(bound, radius.max())
        if bound >= 0.5:
            raise ValueError("Berry expansion exceeds the small-field range.")
        sign, _ = np.linalg.slogdet(np.eye(4) + a + b)
        exact += weight * np.angle(sign).sum()

        # Coefficients of the inverse link. Keep variations at both endpoints.
        R = [np.broadcast_to(np.eye(4), a.shape), -a]
        for p in range(2, 6):
            R.append(-R[-1] @ a - R[-2] @ b)
        D = np.stack(R) @ inv
        left = D @ vc
        right = cv @ D
        left[1:] += D[:-1] @ (zd @ cc)
        right[1:] += (cc @ z[j]) @ D[:-1]
        F[:, j] += weight * left
        F -= weight * right.conj().swapaxes(-1, -2)
    F /= np.arange(1, 7)[:, None, None, None]
    return F.swapaxes(-1, -2).reshape(6, -1), exact, bound


def harmonic(values, sign=1):
    """Second harmonic for a uniform, endpoint-excluded period."""
    phase = np.exp(sign * 4j * np.pi * np.arange(len(values)) / len(values))
    return phase @ (values - values[0]) / len(values)


def response(folder, energy, lat, projection):
    C, links, t, nl, omega, field = read_record(folder, energy, lat)
    coeff, checks = periodic_modes(C, t, omega)
    k = np.asarray(lat.red_kpoints)
    nk = len(k)
    sqrt_nk = np.sqrt(nk)
    mapping = np.asarray(lat.kpoints_indexes, int)
    volume = abs(np.linalg.det(np.asarray(lat.lat, float)))
    tree = cKDTree(k % 1 % 1, boxsize=1.)
    axes = []
    for axis in (0, 1):
        distance, j = tree.query((k + np.eye(3)[axis] / MESH[axis]) % 1 % 1)
        if distance.max() > 3e-6 or len(np.unique(j)) != nk:
            raise ValueError("Cannot identify the forward Berry links.")
        s = links[:, axis]
        vv, vc, cv, cc = s[:, :4, :4], s[:, :4, 4:], s[:, 4:, :4], s[:, 4:, 4:]
        if np.linalg.svd(vv, compute_uv=False).min() < 1e-10:
            raise ValueError("Singular valence link.")
        # Scalar spin factor two. Project each lattice vector onto y.
        weight = 2 * MESH[axis] * float(lat.lat[axis, 1]) / (2*np.pi * volume * nk)
        axes.append((j, np.linalg.inv(vv), vc, cv, cc, weight))

    # Replay the native y polarization at the saved orbital checkpoints.
    clock = np.asarray(nl.IO_TIME_points, float).ravel()
    trace = np.ma.asarray(nl.Polarization[0], dtype=float).filled(np.nan)
    if trace.shape == (len(clock), 3):
        trace = trace.T
    if (trace.shape != (3, len(clock)) or np.any(np.diff(clock) <= 0)
            or t[0] < clock[0]-1e-8 or t[-1] > clock[-1]+1e-8):
        raise ValueError("Invalid or incomplete nonlinear history.")
    native = CubicSpline(clock, trace[1])(np.clip(t, clock[0], clock[-1]))
    native -= native[0]
    direct = np.array([berry_rows(graph(row, mapping), axes)[1] for row in C])
    if np.linalg.norm(native) < 1e-14:
        raise ValueError("Empty native y trace.")
    replay = np.linalg.norm(direct - direct[0] - native) / np.linalg.norm(native)
    if not np.isfinite(replay) or replay > 0.002:
        raise ValueError(f"Native y-polarization replay failed ({replay:.3g}). Check SAVE and DIP_S.")

    # The periodic modes span the same occupied subspace as the full orbitals.
    theta = 2*np.pi * np.arange(96) / 96
    waves = np.exp(1j * np.outer(theta, np.arange(-4, 5)))
    modes = np.einsum("th,kahb->tkba", waves, coeff, optimize=True)
    A, dual, _ = projection
    X = np.empty((96, len(A)), complex)
    inter = np.empty((96, len(A)+1))
    geom = np.empty((96, 6, len(A)+1))
    berry = np.empty(96)
    series = np.empty(96)
    max_bound = 0.

    for i, occupied in enumerate(modes):
        z = graph(occupied, mapping)
        rho = z @ np.linalg.inv(np.eye(4) + z.conj().swapaxes(-1, -2) @ z)
        F, berry[i], radius = berry_rows(z, axes)
        max_bound = max(max_bound, radius)
        # Transition fields use the 1/sqrt(Nk) convention.
        Z = z.ravel() / sqrt_nk
        R = rho.ravel() / sqrt_nk
        F *= sqrt_nk
        x = dual @ Z
        X[i] = dual @ R
        optical = F @ A.T
        geom[i, :, :-1] = (optical * x).imag
        inter[i, :-1] = (optical[0] * X[i]).imag
        # Rest is the optical evaluation of the actual unprojected fields.
        geom[i, :, -1] = (F @ (Z - x @ A)).imag
        inter[i, -1] = (F[0] @ (R - X[i] @ A)).imag
        series[i] = (F @ Z).imag.sum()

    pieces = dict(inter=inter, norm=geom[:, 0]-inter, pair=geom[:, 1],
                  higher=geom[:, 2:].sum(axis=1))
    out = {name: harmonic(values)/field**2 for name, values in pieces.items()}
    out["intra"] = out["norm"] + out["pair"] + out["higher"]
    out["total"] = out["inter"] + out["intra"]
    for name in ("inter", "intra", "total"):
        out["chi_" + name] = out[name].sum()
    out["chi_berry"] = harmonic(berry)/field**2
    out["X_plus"] = harmonic(X)
    out["X_minus"] = harmonic(X, -1)

    # Independent projection, series and 48-to-96 sampling checks.
    scale = max(abs(out["chi_berry"]), abs(out["chi_inter"]), abs(out["chi_intra"]),
                1e-16 / abs(field)**2)
    closure = abs(out["chi_total"] - harmonic(series)/field**2) / scale
    truncation = abs(out["chi_total"] - out["chi_berry"]) / scale
    change = 0.
    for values in (*pieces.values(), berry):
        fine, coarse = harmonic(values), harmonic(values[::2])
        change = max(change, np.linalg.norm(fine-coarse) /
                     max(np.linalg.norm(fine), scale * abs(field)**2))
    if not all(np.isfinite(value).all() for value in out.values()):
        raise ValueError(f"{folder}: nonfinite result.")
    if max(closure, truncation, change) > 1e-3:
        raise ValueError(f"{folder}: closure={closure:.3g}, truncation={truncation:.3g}, sampling={change:.3g}")
    checks.update(trace_error=replay, link_bound=max_bound, closure=closure,
                  truncation=truncation, sampling=change)
    out.update(record=folder.name, pump_eV=omega*HA_EV, F_plus=field, t0_au=t[0])
    print(f"{folder.name}  {out['pump_eV']:.8f} eV  chi_yyy = {out['chi_total']:.8g} a.u.")
    return out, checks
