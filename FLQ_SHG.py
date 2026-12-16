#!/usr/bin/env python3
#SBATCH --output=.diagnostics/%x.%j.log
"""Decompose a finite-field second harmonic in the native Berry-link convention.

The optical quantities use atomic units and the simulation cell volume.
The equilibrium BSE states are kets in the driven full-zone frame.
"""

from pathlib import Path
import argparse
import csv
import json
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def adj(matrix):
    return matrix.conj().swapaxes(-2, -1)


def axes_for(q, links, output):
    """Prepare forward links. output is the Cartesian readout after projection."""
    from scipy.spatial import cKDTree

    grid = np.asarray(q["grid_shape"], int)
    k = np.asarray(q["kpoints_full_red"])
    nv = int(q["nocc"])
    volume = float(q["volume_bohr3"])
    require(
        np.prod(grid) == len(k)
        and volume > 0
        and np.isclose(abs(np.linalg.det(q["lattice_bohr"])), volume, rtol=1e-7),
        "Invalid mesh or cell",
    )
    tree = cKDTree(k % 1 % 1, boxsize=1.0)
    axes = []
    for axis, count in enumerate(grid):
        if count == 1:
            continue
        distance, neighbor = tree.query((k + np.eye(3)[axis] / count) % 1 % 1)
        require(
            max(distance) < 3e-6 and len(np.unique(neighbor)) == len(k),
            "Cannot match forward Berry links",
        )
        s = links[:, axis]
        vv, vc, cv, cc = s[:, :nv, :nv], s[:, :nv, nv:], s[:, nv:, :nv], s[:, nv:, nv:]
        require(np.linalg.svd(vv, compute_uv=False).min() > 1e-10, "Singular occupied link")
        weight = (
            q["spin_factor"]
            * count
            * (q["lattice_bohr"][axis] @ output)
            / (2 * np.pi * volume * len(k))
        )
        axes.append((neighbor, np.linalg.inv(vv), vc, cv, cc, weight))
    require(axes and any(abs(a[-1]) > 1e-18 for a in axes), "No active link along this output")
    return axes


def graph(q, C):
    """Z=Cc Cv^-1. Embed stationary lower valence bands as zero graph columns."""
    first = int(q["basis_bands"][0]) - 1
    nv = int(q["nocc"]) - first
    vv, cv = C[:, :nv], C[:, nv:]
    require(
        vv.shape[-1] == nv and np.linalg.svd(vv, compute_uv=False).min() > 1e-7,
        "Occupied graph chart is singular or incomplete",
    )
    z = np.linalg.solve(vv.swapaxes(1, 2), cv.swapaxes(1, 2)).swapaxes(1, 2)
    if first:
        z = np.pad(z, ((0, 0), (0, 0), (first, 0)))
    return z[np.asarray(q["bz_to_ibz"], int)]


def geometric_derivatives(z, axes, degree=6):
    """Return Euler rows dG_p[Z]/p and an independent log determinant.

    Write the relative occupied link as I+s A+s² B. The coefficient R_m
    of its inverse obeys R_m = -R_(m-1) A - R_(m-2) B. Differentiating the
    trace log retains both endpoints and every mixed exciton contribution.
    """
    nk, nc, nv = z.shape
    F = np.zeros((degree, nk, nv, nc), complex)
    exact = bound = 0.0
    for j, inv, vc, cv, cc, weight in axes:
        a = inv @ (vc @ z[j] + adj(z) @ cv)
        b = inv @ adj(z) @ cc @ z[j]
        radius = np.linalg.norm(a, axis=(1, 2)) + np.linalg.norm(b, axis=(1, 2))
        require(np.all(radius < 0.9), "Berry expansion outside the certified convergence radius")
        bound = max(bound, float(radius.max()))
        # No wrapping of the sum of eigenphases across the branch cut.
        exact += weight * np.angle(np.linalg.eigvals(np.eye(nv) + a + b)).sum()
        R = [np.broadcast_to(np.eye(nv), a.shape)]
        for m in range(1, degree):
            R.append(-R[-1] @ a - (R[-2] @ b if m > 1 else 0.0))
        D = np.stack(R) @ inv
        left = D @ vc
        right = cv @ D
        left[1:] += D[:-1] @ (adj(z) @ cc)
        right[1:] += (cc @ z[j]) @ D[:-1]
        F[:, j] += weight * left
        F -= weight * adj(right)
    F /= np.arange(1, degree + 1)[:, None, None, None]
    return F.swapaxes(-1, -2).reshape(degree, -1), exact, bound


def analyze(q, f, links, output, field, basis=None, nodes=48, block=8, rtol=1.0e-3, reference=None):
    """Integrate over one period, including a nested half-grid accuracy check.

    The final optical row is the orthogonal complement. X and x contain only
    the retained coordinates. A single graph has no extra exciton called Rest.
    """
    require(nodes >= 16 and block >= 1 and 0 < rtol < 1, "Invalid quadrature or tolerance")
    require(np.isfinite(field) and abs(field) > 0, "Invalid positive-frequency field amplitude")
    axes = axes_for(q, links, output)
    nk = len(q["bz_to_ibz"])
    root_nk = np.sqrt(nk)
    nv = int(q["nocc"])
    dim = nk * nv * (int(q["basis_bands"][-1]) - nv)
    if basis is None:
        A = np.empty((0, dim), complex)
    else:
        A = basis["A"].reshape(len(basis["states"]), dim)
    gram = A.conj() @ A.T
    require(np.max(abs(gram - np.eye(len(A))), initial=0.0) <= 2e-4, "Invalid BSE Gram matrix")
    dual = np.linalg.solve(gram, A.conj()) if len(A) else A
    gamma_inv = np.linalg.inv(q["Gamma"])
    theta = np.arange(2 * nodes) * np.pi / nodes

    # Batch the large matrix products. Never form a time x state x k x c x v tensor.
    time_rows = []
    bound = 0.0
    for start in range(0, len(theta), block):
        angles = theta[start : start + block]
        zs, densities, gradients, determinants = [], [], [], []
        for angle in angles:
            modes = np.einsum(
                "kahb,h->kba", f["Lambda"], np.exp(1j * f["harmonics"] * angle), optimize=True
            )
            phase = np.exp(-1j * f["epsilon_compact_au"] * (angle / q["omega_au"]))
            occupied = (modes * phase[:, None, :]) @ gamma_inv
            z = graph(q, occupied)
            rho = z @ np.linalg.inv(np.eye(nv) + adj(z) @ z)
            F, exact, radius = geometric_derivatives(z, axes)
            zs.append(z.ravel() / root_nk)
            densities.append(rho.ravel() / root_nk)
            gradients.append(F * root_nk)
            determinants.append(exact)
            bound = max(bound, radius)
        Z, R, F = np.asarray(zs), np.asarray(densities), np.asarray(gradients)
        # Dual coordinates, then the two actual residual fields on the native mesh.
        x, X = Z @ dual.T, R @ dual.T
        z_rest, r_rest = Z - x @ A, R - X @ A
        optical = F @ A.T
        rows = (optical * x[:, None, :]).imag
        rest = np.einsum("bpd,bd->bp", F, z_rest).imag
        geom = np.concatenate((rows, rest[:, :, None]), axis=-1)
        inter = np.column_stack(((optical[:, 0] * X).imag, np.einsum("bd,bd->b", F[:, 0], r_rest).imag))
        direct = np.einsum("bpd,bd->bp", F, Z).imag
        require(
            np.allclose(geom.sum(axis=-1), direct, rtol=1e-8, atol=1e-15),
            "State and complement rows fail geometric closure",
        )
        time_rows.append(
            dict(
                X=X,
                x=x,
                inter=inter,
                norm=geom[:, 0] - inter,
                pair=geom[:, 1],
                higher=geom[:, 2:].sum(axis=1),
                direct=direct.sum(axis=1),
                berry=np.asarray(determinants),
            )
        )
    series = {k: np.concatenate([b[k] for b in time_rows]) for k in time_rows[0]}

    def harmonic(name, sign=1, step=1):
        phase = np.exp(2j * sign * theta[::step])
        values = series[name][::step]
        return phase @ (values - values[0]) / len(phase)

    result = {
        key + label: harmonic(key, s)
        for key in ("X", "x")
        for s, label in [(1, "_plus"), (-1, "_minus")]
    }
    for key in ("inter", "norm", "pair", "higher"):
        result[key] = harmonic(key) / field**2
    result["intra"] = result["norm"] + result["pair"] + result["higher"]
    result["total"] = result["inter"] + result["intra"]
    result["chi_inter"] = result["inter"].sum()
    result["chi_intra"] = result["intra"].sum()
    result["chi_total"] = result["total"].sum()
    result["chi_berry"] = harmonic("berry") / field**2
    result["F_plus"] = field
    require(all(np.isfinite(v).all() for v in result.values()), "Nonfinite output")
    ref = result["chi_berry"] if reference is None else reference
    scale = max(abs(ref), abs(result["chi_inter"]), abs(result["chi_intra"]), 1e-16 / abs(field) ** 2)
    checks = dict(
        max_link_bound=bound,
        samples=len(theta),
        closure=float(abs(result["chi_total"] - harmonic("direct") / field**2) / scale),
        truncation=float(abs(result["chi_total"] - result["chi_berry"]) / scale),
    )
    if reference is not None:
        checks["saved_harmonic_error"] = float(
            abs(ref - result["chi_berry"]) / max(abs(ref), 1e-15 / abs(field) ** 2)
        )
    checks["node_change"] = float(
        max(
            np.linalg.norm(harmonic(k) - harmonic(k, step=2))
            / max(np.linalg.norm(harmonic(k)), scale * abs(field) ** 2)
            for k in ("inter", "pair", "higher", "norm", "berry")
        )
    )
    for key in ("closure", "truncation", "saved_harmonic_error", "node_change"):
        if key in checks:
            require(
                checks[key] <= rtol,
                f"{key} = {checks[key]:.4g} exceeds {rtol:g}. Check sampling, field and basis.",
            )
    return result, checks


def field_coefficient(q, db):
    """Coefficient of exp(-i omega tau) on the SIN/SOFTSIN plateau."""
    from yambopy.units import speed_of_light

    require(len(db.Efield) == 1, "Expected one pump per trajectory")
    ef = db.Efield[0]
    require(
        ef["name"].strip().upper() in ("SIN", "SOFTSIN"), "Only linear sinusoidal pumps are supported"
    )
    omega = float(q["omega_au"])
    delay = float(q["t0_au"]) - float(ef["initial_time"])
    intensity = float(ef["intensity"])
    vec = np.asarray(ef["versor"], float)
    require(
        delay >= 0
        and intensity > 0
        and np.isclose(omega, np.ravel(ef["freq_range"])[0], rtol=1e-7, atol=1e-10)
        and np.isclose(intensity, q["field_intensity"], rtol=1e-7, atol=0)
        and np.allclose(vec / np.linalg.norm(vec), q["field_direction"], atol=1.0e-7, rtol=0),
        "Pump metadata and orbital trajectory disagree",
    )
    amplitude = np.sqrt(4 * np.pi * intensity / float(speed_of_light))
    return 0.5j * amplitude * np.exp(-1j * omega * delay)


COLUMNS = ("inter", "norm", "pair", "higher", "intra", "total")
CHANNELS = ("inter", "intra", "total")
COORDS = ("X_plus", "X_minus", "x_plus", "x_minus")


def parts(values):
    return [x for z in values for x in (z.real, z.imag, abs(z))]


def labels(names):
    return [f"{name}_{part}" for name in names for part in ("real", "imag", "abs")]


def summarize(out, img, records, basis, tolerance):
    """Keep complex sums in the tables. Group complete near-degenerate multiplets."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    img.mkdir(parents=True, exist_ok=True)
    energies = np.array([r["pump_eV"] for r in records])
    multiple = len(records) > 1
    with (out / "chi.csv").open("w", newline="") as file:
        w = csv.writer(file)
        w.writerow(["record", "pump_eV", *labels(["chi_" + c for c in CHANNELS] + ["chi_berry"])])
        for r in records:
            vals = [r["chi_" + k] for k in (*CHANNELS, "berry")]
            w.writerow([r["record"], r["pump_eV"], *parts(vals)])
    colors = ["#126b89", "#c34c28", "#202833"]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    for i, c in enumerate(CHANNELS):
        data = np.abs([r["chi_" + c] for r in records])
        if multiple:
            ax.plot(energies, data, ".-", color=colors[i], label=c)
        else:
            ax.bar(c, data[0], color=colors[i])
    if multiple:
        ax.set_xlabel("Incident energy (eV)")
        ax.legend(frameon=False)
    ax.set_title("Second harmonic" + ("" if multiple else f" at {energies[0]:.6f} eV"))
    ax.set_ylabel(r"$|\chi^{(2)}|$ (a.u.)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(img / "SHG_channels.png", dpi=175)
    plt.close(fig)
    if basis is None:
        return
    states, ev = basis["states"], basis["energies_eV"]
    groups = []
    for i in np.argsort(ev):
        if not groups or ev[i] - ev[groups[-1][0]] > tolerance:
            groups.append([])
        groups[-1].append(i)
    with (
        (out / "mathcal_X.csv").open("w", newline="") as file,
        (out / "X.csv").open("w", newline="") as raw,
        (out / "multiplets.csv").open("w", newline="") as multiplets,
    ):
        w, wr, wg = map(csv.writer, (file, raw, multiplets))
        w.writerow(["record", "pump_eV", "state", "exciton_eV", *labels(COLUMNS)])
        wr.writerow(["record", "pump_eV", "state", "exciton_eV", *labels(COORDS)])
        wg.writerow(["record", "pump_eV", "states", *labels(COLUMNS)])
        for r in records:
            for i, s in enumerate(states):
                ids = [r["record"], r["pump_eV"], s, ev[i]]
                w.writerow(ids + parts(r[c][i] for c in COLUMNS))
                wr.writerow(ids + parts(r[c][i] for c in COORDS))
            rest = [r["record"], r["pump_eV"], "Rest"]
            vals = parts(r[c][-1] for c in COLUMNS)
            w.writerow(rest + [""] + vals)
            wg.writerow(rest + vals)
            for group in groups:
                name = " ".join(str(states[i]) for i in group)
                wg.writerow(
                    [r["record"], r["pump_eV"], name] + parts(r[c][group].sum() for c in COLUMNS)
                )

    fig, axes = plt.subplots(3, 1, figsize=(8, 7), layout="constrained", sharex=True)
    for ax, c, color in zip(axes, CHANNELS, colors):
        if multiple:
            # Rank complete multiplets by maximum coherent signal across the scan.
            values = np.array([[abs(r[c][g].sum()) for g in groups] for r in records])
            for i in np.argsort(-values.max(axis=0))[:4]:
                ax.plot(energies, values[:, i], ".-", label=" ".join(str(states[n]) for n in groups[i]))
            ax.plot(energies, [abs(r[c][-1]) for r in records], color="0.4", ls="--", label="Rest")
            ax.legend(loc="upper left", bbox_to_anchor=(1, 1), frameon=False, title="State IDs")
        else:
            heights = [abs(records[0][c][g].sum()) for g in groups]
            ax.vlines([ev[g].mean() for g in groups], 0, heights, color=color, lw=2.5)
            ax.set_ylim(0, 1.15 * max(heights + [1e-20]))
            ax.text(
                0.99,
                0.92,
                f"Rest = {abs(records[0][c][-1]):.4g}",
                ha="right",
                va="top",
                transform=ax.transAxes,
            )
        ax.set_ylabel(c + " (a.u.)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title(r"Excitonic SHG  $|\mathcal{X}^{(2)}|$ by multiplet")
    axes[-1].set_xlabel("Incident energy (eV)" if multiple else "Equilibrium exciton energy (eV)")
    fig.savefig(img / "SHG_excitons.png", dpi=175)
    plt.close(fig)

    # The Fourier signs are independent for a complex transition coherence.
    fig, axes = plt.subplots(2, 1, figsize=(8, 5.8), layout="constrained", sharex=True)
    for ax, key in zip(axes, ("X", "x")):
        for sign, label, color in [("plus", "+2", colors[0]), ("minus", "−2", colors[1])]:
            values = np.stack([r[key + "_" + sign] for r in records])
            if multiple:
                ax.plot(energies, np.linalg.norm(values, axis=1), ".-", label=label, color=color)
            else:
                ax.plot(
                    [ev[g].mean() for g in groups],
                    [np.linalg.norm(values[0, g]) for g in groups],
                    "o",
                    ms=5,
                    mfc="none" if sign == "minus" else color,
                    color=color,
                    label=label,
                )
        ax.legend(frameon=False, ncol=2)
        ax.set_ylabel(key + " coordinate norm")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_title("Density coherence and occupied graph")
    axes[-1].set_xlabel("Incident energy (eV)" if multiple else "Equilibrium exciton energy (eV)")
    fig.savefig(img / "SHG_coordinates.png", dpi=175)
    plt.close(fig)


def self_test():
    """Small periodic two-band example with a known geometric readout."""
    rng = np.random.default_rng(924)
    n = 5
    k = np.zeros((n, 3))
    k[:, 0] = np.arange(n) / n
    q = dict(
        grid_shape=[n, 1, 1],
        kpoints_full_red=k,
        volume_bohr3=1.0,
        lattice_bohr=np.eye(3),
        nocc=1,
        spin_factor=2.0,
        bz_to_ibz=np.arange(n),
        basis_bands=np.array([1, 2]),
        Gamma=np.ones((n, 1, 1)),
        omega_au=0.25,
    )
    f = dict(
        harmonics=np.arange(-2, 3),
        epsilon_compact_au=np.zeros((n, 1)),
        Lambda=np.zeros((n, 1, 5, 2), complex),
    )
    f["Lambda"][:, 0, 2, 0] = 1
    f["Lambda"][:, 0, :, 1] = 0.001 * (rng.normal(size=(n, 5)) + 1j * rng.normal(size=(n, 5)))
    links = np.tile(np.eye(2, dtype=complex), (n, 3, 1, 1))
    links[:, 0, 0, 1] = 0.05j
    links[:, 0, 1, 0] = 0.05j
    ket = np.linalg.qr(rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2)))[0].T
    basis = dict(states=np.arange(1, 3), energies_eV=np.ones(2), A=ket)
    args = [q, f, links, np.array([1.0, 0.0, 0.0]), 0.1j]
    a, qa = analyze(*args, basis, nodes=24)
    require(np.linalg.norm(a["pair"]) > 1e-8 and abs(a["total"][-1]) > 1e-8, "Trivial geometry")
    # Independent BSE phase changes rotate X but preserve optical contributions.
    phase = np.exp(1j * np.array([0.7, -0.5]))
    basis["A"] = phase[:, None] * ket
    b, _ = analyze(*args, basis, nodes=24)
    np.testing.assert_allclose(a["X_plus"] * phase.conj(), b["X_plus"], atol=1.0e-14)
    for name in COLUMNS:
        np.testing.assert_allclose(a[name], b[name], atol=1.0e-14)
    c, _ = analyze(*args, nodes=24)
    np.testing.assert_allclose(c["chi_total"], a["chi_total"], atol=1.0e-14)
    # The code must also reproduce the directly evaluated Berry harmonic.
    np.testing.assert_allclose(a["chi_total"], a["chi_berry"], rtol=1.0e-9)
    print("PASS  synthetic Berry closure, nonzero complement, phase covariance and aggregate", qa)


def driven_links(folder):
    """The stored DIP_S band indices are reversed relative to the forward overlap."""
    from netCDF4 import Dataset

    with Dataset(folder / "ndb.Overlap") as db:
        d = db["DIP_S"]
        require(
            d.shape[:3] == (1, 324, 6) and d.shape[3] == d.shape[4] >= 8 and d.shape[5] == 2,
            f"Expected full-zone hBN links, found {d.shape}",
        )
        if "Bands" in db.variables:
            bands = np.ravel(db["Bands"][:])
            if len(bands) == 2 and bands[1] - bands[0] + 1 == d.shape[3]:
                require(int(bands[0]) == 1, "Wrong overlap band origin")
        s = np.ma.asarray(d[0, :, :3, :8, :8, :], dtype=float).filled(np.nan)
    require(np.isfinite(s).all(), "Incomplete links")
    return (s[..., 0] + 1j * s[..., 1]).swapaxes(-1, -2)


def check_native(q, f, db, links):
    """Direct occupied determinant vs the native y trace at the raw sample times."""
    from scipy.interpolate import CubicSpline

    axes = axes_for(q, links, np.array([0.0, 1.0, 0.0]))
    t = np.ravel(db.IO_TIME_points)
    p = np.asarray(db.Polarization[0])
    if p.shape == (3, len(t)):
        p = p.T
    require(p.shape == (len(t), 3) and (np.diff(t) > 0).all(), "Invalid YamboPy polarization")
    times = f["raw_times_au"]
    require(
        min(times) >= t[0] - 1e-8 and max(times) <= t[-1] + 1e-8, "Orbital times outside native history"
    )
    ref = CubicSpline(t, p[:, 1])(times)
    direct = []
    for C in f["C_raw"]:
        z = graph(q, C)
        value = 0.0
        for j, inv, vc, cv, cc, weight in axes:
            delta = inv @ (vc @ z[j] + adj(z) @ (cv + cc @ z[j]))
            sign, logabs = np.linalg.slogdet(np.eye(4) + delta)
            require(np.isfinite(logabs).all(), "Singular determinant")
            value += weight * np.angle(sign).sum()
        direct.append(value)
    ref -= ref[0]
    require(np.linalg.norm(ref) > 1e-14, "No measurable y polarization in native trace")
    error = np.linalg.norm(np.asarray(direct) - direct[0] - ref) / np.linalg.norm(ref)
    require(error <= 0.002, f"Native y replay failed ({error:.3g}). Check the driven links and SAVE.")
    return float(error)


def main():
    import os
    import sys

    sys.path.insert(0, os.environ.get("SLURM_SUBMIT_DIR", str(Path(__file__).resolve().parent)))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["TDHSEX", "IPA"])
    parser.add_argument(
        "--states", default="auto", help="Lowest TDHSEX excitons, default 24 plus boundary partners"
    )
    parser.add_argument("--nodes", type=int, default=48, help="Compare N and 2N samples")
    parser.add_argument(
        "--self-test", action="store_true", help="Run the numerical example without a material database"
    )
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    import FLQ_Read as reader
    from yambopy import YamboNLDB

    root = Path.cwd() / args.model
    interacting = args.model == "TDHSEX"
    branch = root / ("FS_TDSHF" if interacting else "FS_IPA")
    record = "FLQ_061" if interacting else "FLQ_064"
    folder = branch / record
    q, f = reader.extract_record(folder)
    energy = float(q["omega_au"]) * 27.2113834
    expected = 9.810344827586 if interacting else 10.450740009280
    require(
        abs(energy - expected) < 1e-4 and np.allclose(q["field_direction"], [0, 1, 0], atol=1e-7),
        "Frequency or polarization differs from supplied input",
    )
    db = YamboNLDB(folder=str(branch), calc=record)
    field = field_coefficient(q, db)
    links = driven_links(folder)
    replay = check_native(q, f, db, links)
    basis = reader.load_basis(root, branch, q, args.states) if interacting else None
    results, checks = analyze(q, f, links, np.array([0.0, 1.0, 0.0]), field, basis, nodes=args.nodes)
    results.update(pump_eV=energy, record=record)
    out = root / "Data"
    summarize(out, root / "Img", [results], basis, 0.001)
    if basis is not None:
        results.update(states=basis["states"], energies_eV=basis["energies_eV"])
        checks["basis"] = basis["audit"]
    np.savez_compressed(out / "SHG.npz", **results)
    checks.update(native_trace_relative_error=replay, metadata=json.loads(q["metadata_json"]))
    diagnostics = root / ".diagnostics"
    diagnostics.mkdir(exist_ok=True)
    (diagnostics / "SHG.json").write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n")
    print(f"{record}  {energy:.8f} eV  chi^(2)_yyy = {results['chi_total']:.8g} a.u.")
    print("Written", out, root / "Img", diagnostics)


if __name__ == "__main__":
    main()
