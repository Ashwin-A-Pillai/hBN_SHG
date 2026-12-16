#!/usr/bin/env python3
#SBATCH --output=.diagnostics/%x.%j.log
"""Run one hBN stage inside a manually requested allocation. Never submit jobs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess


# Slurm runs a spooled copy of this file, so locate inputs in the submission directory.
INPUTS = Path.cwd() / "hBN_Inputs"
if not INPUTS.is_dir():
    INPUTS = Path(__file__).resolve().parent / "hBN_Inputs"
STAGES = ("check", "full", "bar", "dip", "linear", "fix", "col", "nl", "flq", "ypp")


def require(path: Path) -> None:
    if not path.is_file() or not path.stat().st_size:
        raise SystemExit(f"Missing or empty file: {path}")


def check_save(save: Path, *, driven: bool = False) -> None:
    """Catch an incompatible SAVE before expensive runs on the fixed inputs."""
    require(save / "ns.db1")
    require(save / "ndb.kindx")
    if not any(p.is_file() for p in save.glob("ns.wf_fragments_*")):
        raise SystemExit(f"Missing wavefunction fragments in {save}")

    import numpy as np
    from netCDF4 import Dataset
    from yambopy import YamboLatticeDB

    lattice = YamboLatticeDB.from_db_file(filename=str(save / "ns.db1"), Expand=True)
    with Dataset(save / "ns.db1") as db:
        bands = db["EIGENVALUES"].shape[-1]
        spin = int(db["DIMENSIONS"][12])
    if (
        sorted(lattice.atomic_numbers) != [5, 7]
        or lattice.nelectrons != 8
        or lattice.spinor_components != 1
        or spin != 1
        or bands < 200
    ):
        raise SystemExit(f"{save} must contain scalar hBN with 8 electrons and >=200 bands.")
    k = np.asarray(lattice.red_kpoints)
    grid = np.array([18, 18, 1])
    points = (k - k[0]) * grid
    sites = np.rint(points)
    if (
        len(k) != 324
        or len(np.unique(sites % grid, axis=0)) != 324
        or not np.allclose(points, sites, atol=4e-5, rtol=0)
    ):
        raise SystemExit(f"Expected a full 18 x 18 x 1 mesh in {save}.")
    if driven and lattice.time_rev:
        raise SystemExit("Driven SAVE still contains time reversal. Check FSypp.in and ypp_nl.")
    print(f"{save} checked. {bands} bands, {len(k)} full-zone k points.")


def fresh(*paths: Path) -> None:
    for path in paths:
        if path.exists() or path.is_symlink():
            raise SystemExit(f"Already exists: {path}. Inspect it or use a fresh directory.")


def check_report(folder: Path, label: str) -> None:
    reports = list(folder.glob(f"r-{label}_*"))
    if len(reports) != 1:
        raise SystemExit(f"Expected one report for {label} in {folder}, found {len(reports)}.")
    report = reports[0]
    text = report.read_text(errors="replace")
    if "Game Over" not in text or "[ERROR]" in text or "I/O problems in reading QP database" in text:
        raise SystemExit(f"Check incomplete or failed native run in {report}.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["TDHSEX", "IPA"])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument(
        "--dry-run", action="store_true", help="Show commands without needing SAVE or running anything"
    )
    args = parser.parse_args()
    stage = args.stage
    interacting = args.model == "TDHSEX"
    if (interacting and stage == "linear") or (
        not interacting and stage in {"full", "bar", "dip", "col"}
    ):
        parser.error(f"{stage} does not apply to {args.model}")

    source = INPUTS / args.model
    root = Path.cwd() / args.model
    branch = root / ("FS_TDSHF" if interacting else "FS_IPA")
    record = "FLQ_061" if interacting else "FLQ_064"
    yambo = os.getenv("YAMBO", "yambo")
    nl = os.getenv("YNL", "yambo_nl")
    ypp = os.getenv("YPP_NL", "ypp_nl")
    os.environ["OMP_NUM_THREADS"] = os.getenv("SLURM_CPUS_PER_TASK", "1")
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"

    def run(folder: Path, *command: str, ranks: int = 1) -> None:
        cmd = list(command)
        if ranks > 1:
            cmd = ["srun", "--exact", "-N1", "-n", str(ranks), *cmd]
        print(f"Working directory {folder}\n{shlex.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, cwd=folder, stdin=subprocess.DEVNULL, check=True)

    if stage == "check":
        if not args.dry_run:
            check_save(root / "SAVE")
        print(f"Inputs in {source}. Calculations in {root}.")
        return

    if stage == "fix":
        # Preserve equilibrium wavefunctions for the later BSE projection.
        setup = root / "RT_setup"
        require(source / "FSypp.in")
        if not args.dry_run:
            check_save(root / "SAVE")
            fresh(setup, branch)
            shutil.copytree(root / "SAVE", setup / "SAVE")
            shutil.copyfile(source / "FSypp.in", setup / "FSypp.in")
        run(setup, ypp, "-F", "FSypp.in")
        if not args.dry_run:
            require(setup / "FixSymm/SAVE/ns.db1")
            (setup / "FixSymm").rename(branch)
        run(branch, nl)  # Initialize the reduced-symmetry database.
        if not args.dry_run:
            check_save(branch / "SAVE", driven=True)
        return

    # Input name, job search order (-J), report folder (-C), MPI ranks.
    col = ",COL" if interacting else ""
    jobs = {
        "full": ("Bfull.in", "Bfull", "Bfull_files", 16),
        "bar": ("Bbar.in", "Bbar,Bfull", "Bbar_files", 16),
        "dip": ("DIP.in", "DIP_IXT_ALL", "DIP_IXT_ALL", 1),
        "linear": ("IPA.in", "IPA", "IPA_files", 16),
        "col": ("COL.in", "COL", "COL", 16),
        "nl": ("YNL.in", "NL" + col, "NL", 16),
        "flq": (f"Y_{record}.in", record + col, record, 8),
        "ypp": ("anl.in", "DE2,NL" + col, "DE2", 1),
    }
    filename, job, reports, ranks = jobs[stage]
    label = job.split(",")[0]
    driven = stage in {"col", "nl", "flq", "ypp"}
    work = branch if driven else root
    executable = ypp if stage == "ypp" else nl if driven else yambo
    inp = Path(record) / filename if stage == "flq" else Path(filename)
    require(source / filename)

    if not args.dry_run:
        if ranks > 1 and int(os.getenv("SLURM_NTASKS", "0")) < ranks:
            raise SystemExit(f"Request a Slurm allocation of {ranks} tasks first.")
        check_save(work / "SAVE", driven=driven)
        if stage == "bar":
            require(root / "Bfull/ndb.em1s")
        if interacting and stage in {"nl", "flq", "ypp"}:
            require(branch / "COL/ndb.COLLISIONS_HXC_header")
            require(branch / "COL/ndb.em1s")
        if stage == "ypp":
            require(branch / "NL/ndb.Nonlinear")
        fresh(work / label, work / reports, work / inp)
        (work / inp).parent.mkdir(exist_ok=True)
        shutil.copyfile(source / filename, work / inp)

    run(work, executable, "-F", str(inp), "-J", job, "-C", reports, ranks=ranks)
    if args.dry_run:
        return
    check_report(work / reports, label)
    outputs = {
        "full": [f"ndb.BS_diago_Q{q}" for q in range(1, 38)],
        "bar": ["ndb.BS_diago_Q1"],
        "dip": ["ndb.dipoles", "ndb.Overlap"],
        "col": ["ndb.COLLISIONS_HXC_header", "ndb.em1s"],
        "nl": ["ndb.Nonlinear"],
        "flq": ["ndb.Nonlinear", "ndb.Overlap", "ndb.RT_V_bands", "ndb.RT_V_bands_K_section"],
    }
    for name in outputs.get(stage, []):
        require(work / label / name)
    if stage in {"full", "bar"}:
        from netCDF4 import Dataset

        with Dataset(work / label / "ndb.BS_diago_Q1") as db:
            missing = {"BS_EIGENSTATES", "BS_TABLE", "BS_Energies"} - set(db.variables)
            if missing:
                raise SystemExit(f"Missing Q1 projection data: {sorted(missing)}")
    print(f"{args.model} {stage} complete.")


if __name__ == "__main__":
    main()
