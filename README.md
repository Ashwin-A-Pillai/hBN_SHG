# Floquet Analysis of Second-Harmonic Generation in Monolayer hBN

This repository provides the computational workflow for the Floquet analysis of second-harmonic generation (SHG) in monolayer hexagonal boron nitride (hBN). The implementation combines ground-state DFT calculations, the Bethe–Salpeter equation (BSE), time-dependent Hartree plus screened-exchange (TD-HSEX) calculations and exciton-resolved Floquet analysis.

The calculations consider an electric field linearly polarized along the Cartesian $y$ direction and evaluate the following quantities:

| Quantity | Description |
| --- | --- |
| $\chi^{(2)}_{yyy}(2\omega;\omega,\omega)$ | Second-order optical susceptibility |
| $X_\lambda^{(\pm 2)}$ | Positive- and negative-frequency second-harmonic components of the excitonic coherence |
| $\mathcal{X}_\lambda^{(2)}$ | Exciton-resolved contribution to the second-order optical susceptibility |

The supplied inputs constitute an example calculation for monolayer hBN using an unshifted $8\times8\times1$ NSCF k-point mesh.

---

## 1. Requirements

| Software | Purpose |
| --- | --- |
| [Quantum ESPRESSO](https://www.quantum-espresso.org/) | SCF and NSCF calculations |
| [LUMEN](https://www.lumen-code.org/) | BSE, symmetry reduction, TD-HSEX and Floquet orbital sampling |
| [YamboPy](https://github.com/yambo-code/yambopy) | Reading the lattice, wavefunction, exciton and nonlinear-response databases |
| Python 3.10 or later | Numerical analysis |
| NumPy, SciPy and netCDF4 | Numerical operations and database access |
| Matplotlib | Plotting |
| SLURM and an MPI launcher | Submission and execution of the calculations |

The LUMEN executables required by the workflow are `p2y`, `yambo`, `ypp_nl` and `yambo_nl`. The supplied input files correspond to LUMEN 2.1.0. A compatible build must support the Floquet orbital sampling, nonlinear-response databases and Berry overlap databases required by the analysis scripts.

The Python environment must contain the YamboPy interfaces `YamboLatticeDB`, `YamboWFDB`, `YamboExcitonDB` and `YamboNLDB`, with support for the database format produced by the LUMEN build.

The SLURM scripts contain the module configuration, executable paths and MPI settings. These entries should be adapted to the local computing environment before submission. The supplied scripts use partition `c8` and the `prun` launcher. When modifying the number of MPI ranks, ensure that the input parallelization parameters, including `NL_CPU`, remain consistent with the requested resources.

---

## 2. Repository Structure

| File or directory | Description |
| --- | --- |
| [`Inputs/`](./Inputs/) | Quantum ESPRESSO and LUMEN input files |
| [`PS/`](./PS/) | Boron and nitrogen pseudopotentials |
| [`CSV/`](./CSV/) | High-symmetry path and incident photon energies |
| [`scripts/`](./scripts/) | Python scripts for Floquet and excitonic analysis |
| [`Plots/`](./Plots/) | Python scripts for plotting the numerical results |
| `LOG/` | SLURM logs and numerical output |
| [`BSE.job`](./BSE.job) | Equilibrium BSE and symmetry reduction |
| [`TDSHF.job`](./TDSHF.job) | Collision kernel and real-time nonlinear response |
| [`FrqArr.job`](./FrqArr.job) | Floquet frequency array |
| [`ExcANL.job`](./ExcANL.job) | Exciton-resolved analysis |
| [`Plots.job`](./Plots.job) | Generation of figures |

Clone the repository:

```bash
git clone https://github.com/Ashwin-A-Pillai/hBN_SHG.git
cd hBN_SHG
```

---

## 3. Monolayer hBN

### Calculation Parameters

| Parameter | Value |
| --- | ---: |
| Number of atoms | 2 |
| Number of valence electrons | 8 |
| In-plane lattice constant | 4.72431525 bohr |
| Ratio of cell height to in-plane lattice constant | 5.0 |
| SCF k-point mesh | $8\times8\times1$ (shifted) |
| NSCF k-point mesh | $8\times8\times1$ (unshifted) |
| Number of full-BZ k points | 64 |
| Number of equilibrium irreducible k points | 10 |
| Wavefunction cutoff | 70 Ry |
| Charge-density cutoff | 280 Ry |
| Number of SCF/NSCF bands | 80 |
| Valence bands in BSE and TD-HSEX | 1–4 |
| Conduction bands in BSE and TD-HSEX | 5–8 |
| Scissor correction | 3.64670676 eV |
| Screening cutoff | 5000 mHa |
| Coulomb cutoff | Slab along $z$ |

The calculation is nonmagnetic and scalar, without spin–orbit coupling. The input files and analysis scripts are configured for this lattice, band range and k-point mesh.

### Quantum ESPRESSO

The SCF and NSCF inputs are provided in [`Inputs/`](./Inputs/), with the norm-conserving pseudopotentials [`B.pz-vbc.UPF`](./PS/B.pz-vbc.UPF) and [`N.pz-vbc.UPF`](./PS/N.pz-vbc.UPF) in [`PS/`](./PS/).

| Calculation | Input file |
| --- | --- |
| SCF | [`hBN.scf.K8.E70.B80.in`](./Inputs/hBN.scf.K8.E70.B80.in) |
| NSCF | [`hBN.nscf.K8.E70.B80.in`](./Inputs/hBN.nscf.K8.E70.B80.in) |

Before execution, set `outdir = './qe'` and `pseudo_dir = './PS'` in both inputs. From the repository root, execute the SCF calculation followed by the NSCF calculation:

```bash
mkdir -p qe LOG
pw.x -in Inputs/hBN.scf.K8.E70.B80.in > LOG/hBN.scf.out
pw.x -in Inputs/hBN.nscf.K8.E70.B80.in > LOG/hBN.nscf.out
```

Use the local MPI launcher where required. The resulting `qe/hBN.save/` directory is the input for the subsequent LUMEN calculations.

### Preparation of the Working Directory

Copy the NSCF database and repository files into a common working directory. From the repository root:

```bash
mkdir -p work/hBN.save
cp -a qe/hBN.save/. work/hBN.save/
cp -R Inputs CSV scripts Plots *.job work/hBN.save/
cd work/hBN.save
mkdir -p LOG
```

The working directory must contain `data-file-schema.xml`, the charge-density file and all NSCF wavefunction files. All subsequent commands are executed from this directory. The `LOG/` directory must exist before submitting the SLURM jobs.

---

## 4. Running the Calculations

The five SLURM jobs are submitted in the order given below. Each stage must complete successfully before the next stage is submitted. In particular, all tasks in the frequency array must finish before the excitonic analysis is performed.

### 4.1. Equilibrium BSE

```bash
sbatch BSE.job
```

The job performs the following operations:

1. Conversion of the Quantum ESPRESSO data using `p2y`.
2. Initialization of the equilibrium `SAVE/` database.
3. Calculation of the BSE eigenvalues and eigenvectors at zero exciton momentum (Q-point index 1 in LUMEN), using [`Inputs/BSE.in`](./Inputs/BSE.in).
4. Reduction of the crystal symmetries using [`Inputs/FSypp.in`](./Inputs/FSypp.in), producing `FS_TDSHF/`.

The BSE uses `BSEmod = "resonant"`, `Lkind = "full"` and `WRbsWF`. The eigenvectors required for the excitonic analysis are stored in `BSE/ndb.BS_diago_Q1`.

Both the equilibrium `SAVE/` and the symmetry-reduced `FS_TDSHF/SAVE/` databases must be retained.

### 4.2. Time-Dependent Hartree Plus Screened Exchange

```bash
sbatch TDSHF.job
```

The job initializes the symmetry-reduced database and calculates the collision kernel and real-time nonlinear response.

| Input | Description | Output directory |
| --- | --- | --- |
| [`COL.in`](./Inputs/COL.in) | Hartree and screened-exchange collision kernel | `FS_TDSHF/COL/` |
| [`YNL.in`](./Inputs/YNL.in) | Nonlinear real-time frequency sweep | `FS_TDSHF/NL/` |

The principal nonlinear-response parameters are:

| Parameter | Value |
| --- | --- |
| `NLCorrelation` | `SEX` |
| `NLintegrator` | `CRANKNIC` |
| `NLstep` | 0.0025 fs |
| `NLDamping` | 0.2 eV |
| `Field1_kind` | `SOFTSIN` |
| `Field1_pol` | `linear` |
| `Field1_Dir` | `0.0 \| 1.0 \| 0.0` |
| `Field1_Int` | 1000.0 kWLm2 |
| `NLEnRange` | 0.5–10.5 eV |
| `NLEnSteps` | 203 |

The job also executes [`FLQ_RT.py`](./scripts/FLQ_RT.py) to extract $\chi^{(2)}_{yyy}$ from the real-time polarization. The results are written to `LOG/RT.csv`.

### 4.3. Floquet Frequency Array

```bash
sbatch FrqArr.job
```

The incident photon energies are specified in [`CSV/pump.csv`](./CSV/pump.csv). The frequency array consists of 64 individual calculations, identified as `FLQ_000` through `FLQ_063`. The array permits a maximum of eight concurrent tasks.

Each task uses [`FLQ_Input.py`](./scripts/FLQ_Input.py) to generate its individual input from the template [`Inputs/Y_FLQ.in`](./Inputs/Y_FLQ.in). The placeholder `@PUMP_EV@` is replaced by the corresponding photon energy in the CSV file.

For example:

| Record | Incident photon energy (eV) | Real-time index (zero-based) |
| --- | ---: | ---: |
| `FLQ_000` | 0.500000000000 | 0 |
| `FLQ_011` | 3.012315270936 | 51 |
| `FLQ_063` | 10.450738916256 | 202 |

The Floquet input uses the same field, scissor correction and active bands as the real-time calculation, with `FLOrder = 4` (Fourier modes from $-4$ to $+4$).

The directory structure generated by each task is:

```text
FS_TDSHF/
├── SAVE/
├── COL/
├── NL/
├── FLQ_000/
│   ├── Y_FLQ_000.in
│   ├── ndb.Nonlinear
│   ├── ndb.RT_V_bands
│   ├── ndb.RT_V_bands_K_section
│   └── ndb.Overlap
├── ...
└── FLQ_063/
```

Retain the nonlinear database fragments, all sampled wavefunction data, the overlap databases and the individual generated inputs. The analysis uses these files together with the original pump table and input template.

### 4.4. Exciton-Resolved Floquet Analysis

```bash
sbatch ExcANL.job
```

The job executes [`FLQ_Scan.py`](./scripts/FLQ_Scan.py) for all 64 Floquet calculations. The script reads the equilibrium excitons, aligns the equilibrium and driven Bloch bases, reconstructs the Floquet electronic states, and calculates $\chi^{(2)}$, $X_\lambda^{(\pm2)}$ and $\mathcal{X}_\lambda^{(2)}$.

The excitonic analysis retains the lowest 24 exciton states, including any additional states belonging to the final multiplet. Multiplets are defined using a maximum energy span of 1 meV. These parameters are specified by `N_STATES` and `GROUP_EV` in [`FLQ_Basis.py`](./scripts/FLQ_Basis.py).

### 4.5. Plotting

```bash
sbatch Plots.job
```

Alternatively, the plotting scripts may be executed directly using Python:

```bash
python3 Plots/plot_chi.py
python3 Plots/plot_X.py
python3 Plots/plot_mathcal_X.py
```

The plotting scripts require only NumPy, Matplotlib and the numerical output in `LOG/`. They may therefore be executed independently of the LUMEN calculation.

---

## 5. Python Scripts

| Script | Description |
| --- | --- |
| [`FLQ_Check.py`](./scripts/FLQ_Check.py) | Checks the converted lattice and required database files. |
| [`FLQ_Pumps.py`](./scripts/FLQ_Pumps.py) | Reads the frequency table and the common Floquet input template. |
| [`FLQ_Input.py`](./scripts/FLQ_Input.py) | Generates the input file corresponding to the current array task. |
| [`FLQ_Read.py`](./scripts/FLQ_Read.py) | Reads the lattice, Floquet orbital samples, optical field and Berry overlaps. |
| [`FLQ_RT.py`](./scripts/FLQ_RT.py) | Extracts the second harmonic from the real-time polarization. |
| [`FLQ_Fourier.py`](./scripts/FLQ_Fourier.py) | Reconstructs the periodic Floquet modes from the native orbital samples. |
| [`FLQ_Basis.py`](./scripts/FLQ_Basis.py) | Aligns the equilibrium and driven Bloch bases and constructs the excitonic projection. |
| [`FLQ_SHG.py`](./scripts/FLQ_SHG.py) | Calculates the susceptibility, excitonic coherences and exciton-resolved optical contributions. |
| [`FLQ_Export.py`](./scripts/FLQ_Export.py) | Exports the results in CSV and NPZ formats. |
| [`FLQ_Scan.py`](./scripts/FLQ_Scan.py) | Main script for the complete frequency-dependent excitonic analysis. |

The scripts `FLQ_RT.py` and `FLQ_Scan.py` may also be executed directly from the working directory after the corresponding LUMEN databases have been generated:

```bash
python3 scripts/FLQ_RT.py
python3 scripts/FLQ_Scan.py
```

---

## 6. Numerical Output

The numerical results are stored in `LOG/`:

| File | Contents |
| --- | --- |
| `RT.csv` | Real-time second-order susceptibility |
| `chi.csv` | Interband, intraband, total and direct Berry-polarization susceptibility |
| `X.csv` | Exciton-resolved coherences for harmonics $+2$ and $-2$ |
| `mathcal_X.csv` | Exciton-resolved optical contributions, including the residual |
| `multiplets.csv` | Optical contributions summed within each excitonic multiplet |
| `checks.csv` | Floquet reconstruction and numerical consistency diagnostics |
| `spectrum.npz` | Complex numerical arrays, exciton identifiers, energies and multiplet data |

The frequency axis denotes the incident photon energy $\hbar\omega$, and the emitted second-harmonic photon energy is $2\hbar\omega$.

The individual optical contributions and residual satisfy

$$
\chi^{(2)}_{yyy}
=
\sum_{\lambda\,\mathrm{retained}}\mathcal{X}^{(2)}_\lambda
+
\mathcal{X}^{(2)}_{\mathrm{Rest}}.
$$

The contributions are complex amplitudes and must be summed coherently before evaluating their magnitude.

### Figures

| Plotting script | Output | Description |
| --- | --- | --- |
| [`plot_chi.py`](./Plots/plot_chi.py) | `chi.png` | Interband, intraband and total SHG susceptibility, with real-time comparison if available |
| [`plot_X.py`](./Plots/plot_X.py) | `X.png` | Excitonic coherence norms for the positive and negative second harmonics |
| [`plot_mathcal_X.py`](./Plots/plot_mathcal_X.py) | `mathcal_X.png` | Interband, intraband and total contributions of the dominant excitonic multiplets and residual |

Figures are saved directly in the working directory. To reproduce the figures on a separate system, copy the `Plots/` directory and `LOG/spectrum.npz`, together with `LOG/RT.csv` for the real-time comparison.

---

## License

This project is licensed under the GNU General Public License, version 3 only (GPL-3.0-only). See the [`LICENSE`](./LICENSE) file for details.

Copyright © 2026 Ashwin Pillai, Claudio Attaccalite, Myrta Grüning and Ignazio M. Alliati.
