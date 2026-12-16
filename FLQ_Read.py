"""Equilibrium Q1 exciton kets in the driven full-zone Berry-link basis.

Scope: spin-degenerate scalar wavefunctions, norm-conserving pure rotations,
a uniform mesh, and a Hermitian resonant BSE. Both SAVEs must come from the
same calculation and retain their original wavefunctions.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def _require_basis(ok, message):
    if not ok:
        raise ValueError(message)


def _basis_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_digest(*arrays):
    """Match the frame checksum in FLQ_Exc.py."""
    digest = hashlib.sha256()
    for value in arrays:
        a = np.ascontiguousarray(value)
        digest.update(str(a.dtype).encode())
        digest.update(str(a.shape).encode())
        digest.update(memoryview(a).cast("B"))
    return digest.hexdigest()


def _frame_digest(q):
    return _array_digest(
        *(
            q[key]
            for key in (
                "basis_bands",
                "active_bands",
                "nocc",
                "kpoints_red",
                "kpoints_full_red",
                "bz_to_ibz",
                "symmetry_indexes",
                "symmetry_cart",
                "symmetry_antiunitary",
                "lattice_bohr",
                "field_direction",
            )
        )
    )


def check_basis(basis, q):
    """Call before reusing the static basis at each subsequent frequency."""
    audit = basis["audit"]
    _require_basis(
        _frame_digest(q) == audit["driven_frame_sha256"],
        "Different driven mesh, bands, field, or symmetries across records",
    )
    meta = json.loads(str(q["metadata_json"]))
    stamps = [v.get("sha256") for k, v in meta["sources"].items() if Path(k).name == "ns.db1"]
    _require_basis(
        meta["passed"] is True and stamps == [audit["source_nsdb1_sha256"]],
        "Failed extraction or different driven SAVE for this record",
    )
    if basis.get("generations") is not None:
        _require_basis(
            basis["generations"].get(meta["calc"]) == str(q["generation"]),
            "Run FLQ_align.py --all-records on the current PyFLQ caches",
        )


def _lowest(energies, count, tol_eV):
    """Select energy-ranked states, completing the last maximal-span group."""
    e = np.asarray(energies)
    _require_basis(
        e.ndim == 1 and np.isfinite(e).all() and len(e) > 0 and np.max(abs(e.imag)) <= 1e-6,
        "Expected real finite TDA energies",
    )
    _require_basis(
        0 < count <= len(e) and np.isfinite(tol_eV) and tol_eV >= 0,
        f"Choose a positive count <= {len(e)} and a nonnegative group tolerance",
    )
    order = np.argsort(e.real, kind="stable")
    start = 0
    for end in range(1, len(e)):
        if e.real[order[end]] - e.real[order[start]] > tol_eV:
            if end >= count:
                return order[:end]
            start = end
    return order


def _match_k(query, reference):
    """For each driven k find its unique equilibrium partner, modulo G."""
    from scipy.spatial import cKDTree

    wrap = lambda k: np.mod(np.mod(k, 1.0), 1.0)
    distance, idx = cKDTree(wrap(reference), boxsize=1.0).query(wrap(query), p=np.inf)
    _require_basis(
        len(query) == len(reference) == len(np.unique(idx)) and distance.max() < 2e-6,
        "Incompatible full Brillouin-zone meshes",
    )
    return idx


def _rotated_wave(wf, i):
    """YamboPy applies time reversal only on the equilibrium side."""
    lat = wf.ydb
    s = int(lat.symmetry_indexes[i])
    k, coefficients, g = wf.rotate_wfc(int(lat.kpoints_indexes[i]), s)
    delta = k - lat.red_kpoints[i]
    _require_basis(np.max(abs(delta - np.rint(delta))) < 2e-6, "Wrong rotated k point")
    w = np.asarray(coefficients[0, :, 0], complex)
    _require_basis(
        np.max(abs(w.conj() @ w.T - np.eye(len(w)))) < 4e-5,
        "Nonorthonormal plane waves. Check SAVE, band cutoff and pseudopotential",
    )
    return k, w, np.asarray(g, int)


def _polar_map(equilibrium, driven, nv):
    """Return <equilibrium|driven> with only roundoff-level polar correction."""
    ke, we, ge = equilibrium
    kd, wd, gd = driven
    # The condition ke + Ge = kd + Gd aligns plane waves across zone boundaries.
    shifted = gd + np.rint(kd - ke).astype(int)
    grid = np.vstack((ge, shifted))
    keys = np.ravel_multi_index((grid - grid.min(axis=0)).T, np.ptp(grid, axis=0) + 1)
    _, ie, idr = np.intersect1d(keys[: len(ge)], keys[len(ge) :], return_indices=True)
    raw = we[:, ie].conj() @ wd[:, idr].T
    _require_basis(
        np.max(abs(np.linalg.svd(raw, compute_uv=False) - 1)) < 2e-5,
        "Wavefunction subspaces differ. Check SAVE lineage and boundary degeneracies",
    )
    U = np.zeros_like(raw)
    for block in (slice(None, nv), slice(nv, None)):
        left, _, right = np.linalg.svd(raw[block, block])
        U[block, block] = left @ right
    correction = float(np.max(abs(U - raw)))
    _require_basis(correction < 2e-5, "Valence/conduction mixing or excessive polar correction")
    return U, correction


def _read_wave_basis(save, bands):
    from yambopy import YamboLatticeDB, YamboWFDB

    lat = YamboLatticeDB.from_db_file(filename=str(save / "ns.db1"), Expand=True)
    _require_basis(not lat.mag_syms, "Magnetic symmetry needs a spin-aware phase map")
    inv_lat = np.linalg.inv(lat.lat)
    points = np.asarray(lat.car_atomic_positions)
    species = np.asarray(lat.atomic_numbers)
    for s in np.unique(lat.symmetry_indexes):
        rotation = lat.sym_car[s] * (-1 if lat.time_rev_list[s] else 1)
        for atom in np.unique(species):
            positions = points[species == atom]
            _match_k(positions @ rotation.T @ inv_lat, positions @ inv_lat)
    wf = YamboWFDB(
        path=str(save.parent),
        save=save.name,
        filename="ns.wf",
        latdb=lat,
        bands_range=[int(bands[0] - 1), int(bands[-1])],
    )
    _require_basis(
        wf.nspin == wf.nspinor == 1 and wf.nbands == len(bands) and wf.min_bnd == bands[0] - 1,
        "Expected scalar SAVE in the active band window",
    )
    return wf


def _fresh_basis(eq_save, rt_save, db, q, states, tol_eV):
    """Fresh-run path. Use native TDA eigenvectors and both wavefunction sets."""
    from netCDF4 import Dataset
    from yambopy import YamboExcitonDB
    from yambopy.units import ha2ev

    with Dataset(db) as nc:
        _require_basis(np.asarray(nc["COUPLING"][:]).item() == 0, "Only resonant/TDA BSE supported")
        for key in ("BS_Q", "Q-point"):
            if key in nc.variables:
                _require_basis(np.max(abs(nc[key][:])) < 2e-6, "Expected optical Q=Gamma")
        ev = np.ma.asarray(nc["BS_Energies"][:])
        _require_basis(
            not np.ma.is_masked(ev) and ev.ndim == 2 and ev.shape[1] == 2, "Incomplete BSE energies"
        )
        energy = (ev.data[:, 0] + 1j * ev.data[:, 1]) * ha2ev
    count = min(24, len(energy)) if states == "auto" else int(states)
    select = _lowest(energy, count, tol_eV)
    bands = np.asarray(q["basis_bands"], int)
    eq = _read_wave_basis(eq_save, bands)
    rt = _read_wave_basis(rt_save, bands)
    for name in ("lat", "atomic_numbers", "car_atomic_positions"):
        _require_basis(
            np.allclose(getattr(rt.ydb, name), getattr(eq.ydb, name), atol=2e-6, rtol=0),
            f"Inconsistent SAVE structures ({name})",
        )
    for source, key in (
        (rt.ydb.lat, "lattice_bohr"),
        (rt.kpts_iBZ, "kpoints_red"),
        (rt.ydb.red_kpoints, "kpoints_full_red"),
        (rt.ydb.sym_car, "symmetry_cart"),
        (rt.ydb.time_rev_list, "symmetry_antiunitary"),
        (rt.ydb.kpoints_indexes, "bz_to_ibz"),
        (rt.ydb.symmetry_indexes, "symmetry_indexes"),
    ):
        _require_basis(
            np.shape(source) == np.shape(q[key]) and np.allclose(source, q[key], atol=2e-6, rtol=0),
            f"Driven SAVE mismatch ({key})",
        )
    exc = YamboExcitonDB.from_db_file(
        eq.ydb, folder=str(db.parent), filename=db.name, Load_WF=True, neigs=int(select.max() + 1)
    )
    _require_basis(
        exc.eigenvectors is not None and exc.table is not None, "Missing BSE eigenvectors. Use WRbsWF"
    )
    perm = _match_k(rt.ydb.red_kpoints, eq.ydb.red_kpoints)
    U = np.empty((len(perm), len(bands), len(bands)), complex)
    worst = 0.0
    for i, j in enumerate(perm):
        U[j], error = _polar_map(_rotated_wave(eq, j), _rotated_wave(rt, i), len(q["active_bands"]))
        worst = max(worst, error)
    audit = dict(method="YamboWFDB plane-wave overlaps", max_polar_correction=worst)
    return (
        np.asarray(exc.eigenvectors)[select],
        select + 1,
        energy.real[select],
        np.asarray(exc.table),
        U,
        perm,
        None,
        audit,
    )


def _native_kets(A, table, U, perm, bands, nocc):
    """Convert a transition table of one-based (k,v,c,...) labels to native kets."""
    nk, nb = len(perm), len(bands)
    nv = nocc - int(bands[0]) + 1
    nc = nb - nv
    _require_basis(
        table.ndim == 2
        and table.shape[1] in (3, 4, 5)
        and np.array_equal(table, table.astype(int))
        and len(np.unique(table[:, :3], axis=0)) == len(table)
        and len(table) > 0
        and A.shape == (len(A), len(table))
        and np.isfinite(A).all(),
        "Invalid BSE transition table or eigenvectors",
    )
    if table.shape[1] > 3:
        _require_basis(
            len(np.unique(table[:, 3:], axis=0)) == 1
            and (table.shape[1] < 5 or table[0, 3] == table[0, 4]),
            "Multiple spin sectors or spin-flip excitons require a spin-aware map",
        )
    k, v, c = table[:, :3].astype(int).T
    _require_basis(
        1 <= k.min() <= k.max() <= nk
        and bands[0] <= v.min() <= v.max() <= nocc
        and nocc < c.min() <= c.max() <= bands[-1],
        "Transitions outside active bands or mesh",
    )
    _require_basis(
        U.shape == (nk, nb, nb)
        and np.max(abs(U[:, :nv, nv:])) < 1e-12
        and np.max(abs(U[:, nv:, :nv])) < 1e-12
        and np.max(abs(U.conj().swapaxes(1, 2) @ U - np.eye(nb))) < 2e-10,
        "Nonunitary or non-block-diagonal Bloch map",
    )
    equilibrium = np.zeros((len(A), nk, nc, nv), complex)
    equilibrium[:, k - 1, c - nocc - 1, v - bands[0]] = A
    # U maps RT orbitals into equilibrium coordinates. A_native = Uc† A_eq Uv.
    rotated = U[:, nv:, nv:].conj().swapaxes(1, 2) @ equilibrium @ U[:, :nv, :nv]
    native = np.zeros((len(A), nk, nc, nocc), complex)
    native[..., bands[0] - 1 :] = rotated[:, perm]
    return native


def load_basis(root, driven, q, states="auto", family="Bfull", tol_eV=0.001):
    """Return weighted A[state,k,c,v] and one-based state IDs in native full-k order.

    Apply the dual of A to the flattened field divided by sqrt(nk). Multiply
    the projected ket by sqrt(nk) when converting back to a physical field.
    Frozen occupied rows of the graph are preserved as zero columns here.
    """
    root = Path(root).resolve()
    driven = root / driven
    bands = np.asarray(q["basis_bands"], int)
    nocc = int(q["nocc"])
    _require_basis(
        1 <= bands[0] <= nocc < bands[-1]
        and np.array_equal(bands, np.arange(bands[0], bands[-1] + 1))
        and np.array_equal(q["active_bands"], np.arange(bands[0], nocc + 1)),
        "Expected contiguous occupied and empty bands",
    )
    used = np.unique(q["symmetry_indexes"])
    field = np.asarray(q["field_direction"], float)
    _require_basis(
        np.linalg.norm(field) > 0
        and not np.any(q["symmetry_antiunitary"][used])
        and np.max(abs(q["symmetry_cart"][used] @ field - field)) < 2e-6,
        "A driven symmetry reverses time or changes the applied field",
    )
    db = root / family / "ndb.BS_diago_Q1"
    eq_save, rt_save = root / "SAVE", driven / "SAVE"
    hashes = dict(
        source_nsdb1_sha256=_basis_sha(rt_save / "ns.db1"),
        target_nsdb1_sha256=_basis_sha(eq_save / "ns.db1"),
        bse_db_sha256=_basis_sha(db),
    )
    data = _fresh_basis(eq_save, rt_save, db, q, states, tol_eV)
    A, ids, energies, table, U, perm, generations, audit = data
    native = _native_kets(A, table, U, perm, bands, nocc)
    flat = native.reshape(len(A), -1)
    error = float(np.max(abs(flat.conj() @ flat.T - np.eye(len(A)))))
    _require_basis(error <= 2e-4, f"BSE Gram defect {error:.3g} exceeds tolerance")
    audit.update(hashes, family=family, gram_error=error, driven_frame_sha256=_frame_digest(q))
    basis = dict(A=native, states=ids, energies_eV=energies, audit=audit, generations=generations)
    check_basis(basis, q)
    return basis


def _hbn_orbitals(folder):
    """C[t,k,b,i] = <KS b | propagated i>, with the original record numbers."""
    from netCDF4 import Dataset

    with Dataset(folder / "ndb.RT_V_bands") as db:
        time = db["IO_TIME_points"]
        t = np.ma.asarray(time[:], dtype=float).filled(np.nan).ravel()
        unit = str(getattr(time, "units", "")).strip().lower()
        if unit in ("fs", "femtoseconds", "femtosecond"):
            t /= 0.024188843265857
        elif unit not in ("", "au", "a.u.", "a.u", "atomic units", "atomic_units"):
            raise ValueError(f"Unknown time unit {unit}")
        bands = np.asarray(db["RT_bands_kpts"][:]).ravel()[:2]
        nf = abs(int(np.asarray(db["IO_Floquet_order"][:]).ravel()[0]))
        if not np.array_equal(bands, [1, 8]) or nf != 4:
            raise ValueError("Expected the supplied NLBands=1..8 and FLOrder=4")

    with Dataset(folder / "ndb.RT_V_bands_K_section") as db:
        v = db["V_bands"]
        axes = ("V_bands_IO_time_step", "n_sp_pol", "QP_nk", "RT_nbands", "nb_full", "complex")
        if len(v.dimensions) != 6 or set(v.dimensions) != set(axes):
            raise ValueError(f"Unknown V_bands dimensions {v.dimensions}")
        data = np.ma.asarray(v[:], dtype=float).filled(np.nan)
        data = data.transpose([v.dimensions.index(name) for name in axes])
        if data.shape[:2] != (len(t), 1) or data.shape[3] != 8 or data.shape[5] != 2:
            raise ValueError(f"Expected a single spin and eight KS bands, got {data.shape}")
        C = data[:, 0, ..., 0] + 1j * data[:, 0, ..., 1]

    good = np.isfinite(t) & np.isfinite(C).all(axis=(1, 2, 3))
    raw = np.flatnonzero(good)
    t, C = t[raw], C[raw]
    # Only redundant trailing checkpoints can be discarded.
    duplicate = np.flatnonzero(np.diff(t) == 0) + 1
    for i in duplicate:
        if raw[i] <= 2 * nf + 3 or not np.allclose(C[i], C[i - 1], rtol=1e-10, atol=1e-13):
            raise ValueError("Ambiguous or duplicate required RT checkpoint")
    t, C, raw = (np.delete(x, duplicate, axis=0) for x in (t, C, raw))
    if np.any(np.diff(t) <= 0):
        raise ValueError("RT times must increase")
    return t, C, raw, nf


def _hbn_mesh(path, direction, nk):
    """Expand the field-fixed SAVE in the order used for the overlap links."""
    from yambopy import YamboLatticeDB
    from netCDF4 import Dataset

    ibz = YamboLatticeDB.from_db_file(filename=str(path), Expand=False)
    bz = YamboLatticeDB.from_db_file(filename=str(path), Expand=True)
    with Dataset(path) as db:
        eigen = db["EIGENVALUES"]
        energy = np.ma.asarray(eigen[:], dtype=float).filled(np.nan)
        unit = str(getattr(eigen, "units", "")).strip().lower()
    if energy.ndim == 3 and energy.shape[0] == 1:
        energy = energy[0]
    if (
        ibz.spinor_components != 1
        or ibz.nelectrons != 8
        or ibz.nbandsv != 4
        or energy.ndim != 2
        or energy.shape[0] != nk
        or energy.shape[1] < 8
        or not np.isfinite(energy[:, :8]).all()
    ):
        raise ValueError("Need spin-degenerate hBN with four occupied bands on the driven mesh")
    if unit in ("", "ha", "hartree", "au", "a.u."):
        energy *= 27.2113834
    elif unit != "ev":
        raise ValueError(f"Unknown KS energy unit {unit}")
    mapping = np.asarray(bz.BZ_to_IBZ_indexes, int)
    full = np.asarray(bz.red_kpoints, float)
    grid = np.array([18, 18, 1])
    scaled = (full - full[0]) * grid
    cells = np.rint(scaled).astype(int) % grid
    if (
        len(ibz.red_kpoints) != nk
        or len(full) != grid.prod()
        or mapping.shape != (len(full),)
        or mapping.min() < 0
        or mapping.max() >= nk
        or not np.allclose(scaled, np.rint(scaled), rtol=0, atol=5e-5)
        or len(np.unique(cells, axis=0)) != len(full)
    ):
        raise ValueError("Expected the hBN 18 x 18 x 1 mesh and matching V_bands")
    sym = np.asarray(bz.symmetry_indexes, int)
    anti = np.asarray(ibz.time_rev_list, bool)
    if anti[sym].any() or not np.allclose(ibz.sym_car[sym] @ direction, direction, atol=2e-6, rtol=0):
        raise ValueError("Use the driven FixSymm/SAVE with time reversal removed")
    lattice = np.asarray(ibz.lat, float)
    return dict(
        kpoints_red=np.asarray(ibz.red_kpoints, float),
        kpoints_full_red=full,
        bz_to_ibz=mapping,
        grid_shape=grid,
        varying_axes=np.array([0, 1]),
        symmetry_indexes=sym,
        symmetry_antiunitary=anti,
        symmetry_cart=np.asarray(ibz.sym_car, float),
        nocc=4,
        spin_factor=2.0,
        lattice_bohr=lattice,
        volume_bohr3=abs(np.linalg.det(lattice)),
        reciprocal_no2pi_bohr=np.asarray(ibz.rlat, float),
        ks_energies_eV=energy,
        ks_vbm_eV=energy[:, 3].max(),
    )


def _hbn_modes(C0, CT, C4, period):
    """Solve G L = C0† CT per k. Hold out C4 for a four-period check."""
    adjoint = C0.conj().swapaxes(-1, -2)
    gram = adjoint @ C0
    cond = np.linalg.cond(gram)
    if not np.all(cond < 1e12):
        raise ValueError("Singular occupied-state Gram matrix")
    L = np.linalg.solve(gram, adjoint @ CT)
    L4 = np.linalg.solve(gram, adjoint @ C4)
    z, V = np.linalg.eig(L)
    if np.any(np.abs(z) < 1e-300) or not np.all(np.linalg.cond(V) < 1e12):
        raise ValueError("Singular projected monodromy or mode basis")
    eps = (-np.angle(z) + 1j * np.log(np.abs(z))) / period
    order = np.argsort(eps.real, axis=1)
    eps = np.take_along_axis(eps, order, axis=1)
    z = np.take_along_axis(z, order, axis=1)
    V = np.take_along_axis(V, order[:, None, :], axis=2)
    V /= np.sqrt(np.sum(V.conj() * (gram @ V), axis=1).real)[:, None, :]

    def relative(a, b):
        return np.linalg.norm(a - b, axis=(1, 2)) / np.linalg.norm(b, axis=(1, 2))

    power = np.linalg.matrix_power(L, 4)
    errors = dict(
        closure_T=relative(C0 @ L, CT),
        closure_4T=relative(C0 @ L4, C4),
        semigroup_4T=relative(power, L4),
        predicted_4T=relative(C0 @ power, C4),
    )
    for key, error in errors.items():
        if not np.all(error <= 1e-6):
            raise ValueError(f"{key} failed, maximum relative error {error.max():.3g}")
    return dict(
        Gram=gram,
        L=L,
        L4=L4,
        Gamma=V,
        multipliers=z,
        epsilon_principal_au=eps,
        gram_condition=cond,
        eigenvector_condition=np.linalg.cond(V),
        xi_principal_eV=eps.real * 27.2113834,
        **errors,
    )


def _hbn_fourier(C, tau, q, omega, nf):
    """Select a compact integer representative separately for each (k, mode)."""
    h = np.arange(-nf, nf + 1)
    basis = np.exp(-1j * np.outer(h * omega, tau)) / len(h)
    modes = C @ q["Gamma"]
    eps = q["epsilon_principal_au"]
    best = np.full(eps.shape, np.inf)
    moment = best.copy()
    shift = np.zeros(eps.shape, int)
    coeff = np.empty((*eps.shape, len(h), C.shape[2]), complex)
    # Ties prefer small shifts, then the negative shift, as in FLQuasi.
    for m in sorted(h, key=abs):
        phase = np.exp(1j * tau[:, None, None] * (eps + m * omega))
        trial = np.einsum("ht,tkba->kahb", basis, modes * phase[:, :, None, :], optimize=True)
        power = np.sum(abs(trial) ** 2, axis=-1)
        power /= power.sum(axis=-1, keepdims=True)
        edge = power[..., 0] + power[..., -1]
        spread = power @ ((h / nf) ** 2)
        improve = (edge < best) | ((edge == best) & (spread < moment))
        best[improve], moment[improve] = edge[improve], spread[improve]
        coeff[improve], shift[improve] = trial[improve], m
    return dict(
        Lambda=coeff,
        epsilon_compact_au=eps + shift * omega,
        harmonics=h,
        gauge_shift_m=shift,
        edge_fraction=best,
        spectral_moment=moment,
    )


def extract_record(folder):
    """Return the in-memory FLQuasi pair (q, f) for one hBN FLQ directory."""
    from yambopy import YamboNLDB

    folder = Path(folder).resolve()
    save = folder.parent / "SAVE" / "ns.db1"
    nl = YamboNLDB(folder=str(folder.parent), calc=folder.name)
    if len(nl.Efield) != 1 or any(float(x["intensity"]) > 0 for x in nl.Efield_general[1:]):
        raise ValueError("Expected a single pump and one ndb.Nonlinear fragment")
    field = nl.Efield[0]
    omega = float(np.asarray(field["freq_range"]).ravel()[0])
    direction = np.asarray(field["versor"], float)
    if not (np.isfinite(omega) and omega > 0 and np.linalg.norm(direction) > 0):
        raise ValueError("Invalid pump energy or field direction")
    direction = direction / np.linalg.norm(direction)
    t, C, raw, nf = _hbn_orbitals(folder)
    period = 2 * np.pi / omega
    ns = 2 * nf + 1
    # Native zero-based record 1 is the origin after thermalization.
    required = np.arange(1, ns + 3)
    if not np.isin(required, raw).all():
        raise ValueError(f"Missing required checkpoints {np.setdiff1d(required, raw)}")
    records = np.searchsorted(raw, required)
    fit = records[:ns]
    iT, i4 = records[-2:]
    t0 = t[fit[0]]
    target = np.r_[np.arange(ns) / ns, 1.0, 4.0]
    if np.max(abs((t[records] - t0) / period - target)) > 1e-8:
        raise ValueError("Invalid phase samples or T / 4T checkpoint timing")
    norms = np.linalg.norm(C[fit[0]], axis=1).max(axis=0)
    if not np.array_equal(np.flatnonzero(norms > 1e-10 * max(norms.max(), 1.0)), np.arange(4)):
        raise ValueError("Expected occupied slots 1..4 at the first checkpoint")
    C = C[..., :4]
    q = _hbn_mesh(save, direction, C.shape[1])
    q.update(_hbn_modes(C[fit[0]], C[iT], C[i4], period))
    f = _hbn_fourier(C[fit], t[fit] - t0, q, omega, nf)

    idx = np.flatnonzero(t >= t0)
    tau = t[idx] - t0
    waves = np.exp(1j * np.outer(tau, omega * f["harmonics"]))
    psi = np.einsum("th,kahb->tkba", waves, f["Lambda"], optimize=True)
    psi *= np.exp(-1j * tau[:, None, None, None] * f["epsilon_compact_au"][:, None, :])
    delta = psi @ np.linalg.inv(q["Gamma"]) - C[idx]
    errors = np.linalg.norm(delta.reshape(len(idx), -1), axis=1)
    errors /= np.linalg.norm(C[idx].reshape(len(idx), -1), axis=1)
    if not np.all(errors <= 1e-6):
        raise ValueError(f"Occupied reconstruction failed, maximum error {errors.max():.3g}")
    f.update(
        raw_times_au=t,
        raw_indices=raw,
        C_raw=C,
        phase_sample_indices=fit,
        T_index=iT,
        fourT_index=i4,
        stored_reconstruction_indices=idx,
        stored_reconstruction_errors=errors,
    )

    sources = {}
    for path in [
        save,
        folder / "ndb.RT_V_bands",
        folder / "ndb.RT_V_bands_K_section",
        folder / "ndb.Nonlinear",
        folder / "ndb.Nonlinear_fragment_1",
    ]:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        sources[str(path)] = dict(
            sha256=digest.hexdigest(), size=path.stat().st_size, mtime_ns=path.stat().st_mtime_ns
        )
    meta = dict(
        passed=True,
        calc=folder.name,
        sources=sources,
        reconstruction_error_max=float(errors.max()),
        photon_energy_eV=omega * 27.2113834,
    )
    generation = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    for data in (q, f):
        data.update(
            generation=generation,
            metadata_json=json.dumps(meta),
            omega_au=omega,
            period_au=period,
            t0_au=t0,
            nf=nf,
            active_bands=np.arange(1, 5),
            basis_bands=np.arange(1, 9),
            active_raw_slots=np.arange(4),
            field_direction=direction,
            field_intensity=float(field["intensity"]),
        )
    return q, f
