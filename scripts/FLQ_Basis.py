"""Put the optical Q1 excitons in the driven Bloch basis once per scan."""

from pathlib import Path

import numpy as np
from netCDF4 import Dataset
from scipy.spatial import cKDTree
from yambopy import YamboExcitonDB, YamboWFDB

from FLQ_Read import lattice, HA_EV, MESH, NK

N_STATES = 24       # Always finish the last multiplet.
GROUP_EV = 0.001


def rotated(wf, i):
    """Bloch coefficients and integer G vectors at full-zone point i."""
    lat = wf.ydb
    k, c, g = wf.rotate_wfc(int(lat.kpoints_indexes[i]), int(lat.symmetry_indexes[i]))
    shift = k - lat.red_kpoints[i]
    if not np.allclose(shift, np.rint(shift), atol=2e-6, rtol=0):
        raise ValueError("Symmetry rotation returned a different k point.")
    return k, np.asarray(c[0, :, 0], complex), np.asarray(g, int)


def basis(rt):
    eq = lattice("SAVE")
    for name in ("lat", "atomic_numbers", "car_atomic_positions"):
        if not np.allclose(getattr(eq, name), getattr(rt, name), atol=2e-6, rtol=0):
            raise ValueError(f"Inconsistent equilibrium and driven {name}.")

    # Select whole groups using a maximum span, without chaining gaps.
    path = Path("BSE/ndb.BS_diago_Q1")
    with Dataset(path) as db:
        if np.asarray(db["COUPLING"][:]).item() != 0:
            raise ValueError("Use the supplied resonant BSE.")
        for key in ("BS_Q", "Q-point"):
            if key in db.variables and np.max(abs(db[key][:])) > 2e-6:
                raise ValueError("The projection requires Q = Gamma.")
        raw = np.ma.asarray(db["BS_Energies"][:], dtype=float).filled(np.nan)
        if not np.isfinite(raw).all() or np.max(abs(raw[:, 1])) * HA_EV > 1e-6:
            raise ValueError("Expected finite real TDA energies.")
        energies = raw[:, 0] * HA_EV
    order = np.argsort(energies, kind="stable")
    groups = []
    for state in order:
        if not groups or energies[state] - energies[groups[-1][0]] > GROUP_EV:
            groups.append([])
        groups[-1].append(state)
    if len(order) < N_STATES:
        raise ValueError("Too few eigenstates in BSE Q1.")
    chosen = []
    group_ids = []
    for number, group in enumerate(groups, 1):
        chosen.extend(group)
        group_ids.extend([number] * len(group))
        if len(chosen) >= N_STATES:
            break
    chosen = np.array(chosen)
    exc = YamboExcitonDB.from_db_file(eq, folder="BSE", filename=path.name,
                                       Load_WF=True, neigs=int(chosen.max() + 1))
    if str(getattr(exc, "Lkind", "")).strip().lower() == "bar":
        raise ValueError("The fixed BSE input requires Lkind=full.")
    if exc.eigenvectors is None:
        raise ValueError("BSE needs WRbsWF.")
    table = np.asarray(exc.table)
    k, v, c = table[:, :3].T.astype(int)
    transitions = NK * 4 * 4
    if (len(np.unique(table[:, :3], axis=0)) != transitions or len(table) != transitions
            or k.min() != 1 or k.max() != NK or v.min() != 1 or v.max() != 4
            or c.min() != 5 or c.max() != 8):
        raise ValueError(f"Expected {NK} x 4 x 4 distinct (k,v,c) transitions.")
    A = np.empty((len(chosen), NK, 4, 4), complex)
    A[:, k-1, c-5, v-1] = exc.eigenvectors[chosen]

    # Match k points modulo reciprocal lattice translations.
    tree = cKDTree(eq.red_kpoints % 1 % 1, boxsize=1.)
    distance, perm = tree.query(rt.red_kpoints % 1 % 1, p=np.inf)
    if distance.max() > 2e-6 or len(np.unique(perm)) != NK:
        raise ValueError("The equilibrium and driven meshes differ.")
    we = YamboWFDB(path=".", bands_range=[0, 8], latdb=eq)
    wd = YamboWFDB(path="FS_TDSHF", bands_range=[0, 8], latdb=rt)
    U = np.zeros((NK, 8, 8), complex)
    worst = 0.
    for i, j in enumerate(perm):
        ke, ce, ge = rotated(we, j)
        kd, cd, gd = rotated(wd, i)
        # Equal physical momenta obey ke + Ge = kd + Gd.
        grid = np.vstack((ge, gd + np.rint(kd-ke).astype(int)))
        keys = np.ravel_multi_index((grid-grid.min(axis=0)).T, np.ptp(grid, axis=0)+1)
        _, a, b = np.intersect1d(keys[:len(ge)], keys[len(ge):], return_indices=True)
        overlap = ce[:, a].conj() @ cd[:, b].T
        for block in (slice(0, 4), slice(4, 8)):
            left, _, right = np.linalg.svd(overlap[block, block])
            U[i, block, block] = left @ right
        worst = max(worst, float(np.max(abs(U[i] - overlap))))
    if worst > 2e-5:
        raise ValueError(f"Bloch alignment failed ({worst:.3g}). Check both SAVE directories.")

    # A_driven = Uc† A_equilibrium Uv. Use a Gram-corrected dual.
    A = U[:, 4:, 4:].conj().swapaxes(-1, -2) @ A[:, perm] @ U[:, :4, :4]
    A = A.reshape(len(chosen), -1)
    gram = A.conj() @ A.T
    error = np.max(abs(gram - np.eye(len(A))))
    if not np.isfinite(error) or error > 2e-4:
        raise ValueError(f"Invalid Q1 Gram matrix ({error:.3g}).")
    dual = np.linalg.solve(gram, A.conj())
    info = dict(k_mesh=MESH, transition_count=transitions,
                states=chosen+1, energies_eV=energies[chosen], group=np.array(group_ids),
                gram_error=error, alignment_error=worst, family="BSE_Q1_full")
    print(f"BSE Q1: {len(chosen)} states, {group_ids[-1]} multiplets.")
    return A, dual, info
