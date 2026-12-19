"""Compact complex arrays and human-readable tables. No graphics here."""

import csv
from pathlib import Path
import numpy as np


def export(folder, results, projection):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    rows, checks = zip(*results)
    data = {key: np.stack([r[key] for r in rows]) for key in rows[0]}
    data.update(projection[2])

    # Each complex column expands to three adjacent CSV columns.
    def table(filename, identifiers, columns, entries):
        with (folder / filename).open("w", newline="") as stream:
            writer = csv.writer(stream)
            labels = [f"{key}_{part}" for key in columns for part in ("real", "imag", "abs")]
            writer.writerow(["record", "pump_eV", *identifiers, *labels])
            for r, ids, values in entries:
                numbers = [x for v in values for x in (v.real, v.imag, abs(v))]
                writer.writerow([r["record"], r["pump_eV"], *ids, *numbers])

    chi = ("chi_inter", "chi_intra", "chi_total", "chi_berry")
    table("chi.csv", [], chi, ((r, [], [r[k] for k in chi]) for r in rows))
    with (folder / "checks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["record", "pump_eV", *checks[0]])
        for r, check in zip(rows, checks):
            writer.writerow([r["record"], r["pump_eV"], *check.values()])

    states = data["states"]
    ev = data["energies_eV"]
    group = data["group"]
    ids = [[s, e, g] for s, e, g in zip(states, ev, group)]
    columns = ("state", "exciton_eV", "group")
    table("X.csv", columns, ("X_plus", "X_minus"),
          ((r, label, [r["X_plus"][i], r["X_minus"][i]])
           for r in rows for i, label in enumerate(ids)))
    channels = ("inter", "norm", "pair", "higher", "intra", "total")
    ids.append(["Rest", "", ""])
    table("mathcal_X.csv", columns, channels,
          ((r, label, [r[k][i] for k in channels])
           for r in rows for i, label in enumerate(ids)))

    # Sum complex rows within a multiplet before taking magnitudes.
    members = []
    for g in np.unique(group):
        idx = np.flatnonzero(group == g)
        label = " ".join(map(str, states[idx]))
        members.append(([g, label, ev[idx].mean()], idx))
    # Prepare plot arrays here so local plotting only reads the archive.
    data["group_labels"] = np.array([label[1].replace(" ", ",") for label, _ in members])
    for sign in ("X_plus", "X_minus"):
        data[sign + "_norm"] = np.column_stack([
            np.linalg.norm(data[sign][:, idx], axis=1) for _, idx in members])
    for key in ("inter", "intra", "total"):
        data["group_" + key] = np.column_stack([
            data[key][:, idx].sum(axis=1) for _, idx in members])
    members.append((["", "Rest", ""], [-1]))
    table("multiplets.csv", ("group", "states", "mean_eV"), channels,
          ((r, label, [r[k][idx].sum() for k in channels])
           for r in rows for label, idx in members))

    np.savez_compressed(folder / "spectrum.npz", **data)
    print(f"Wrote {len(rows)} pump(s) to {folder}.")
