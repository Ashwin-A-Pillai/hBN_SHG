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

After completing the SCF and NSCF calculations using the supplied inputs, use the resulting `hBN.save/` directory as the working directory for Floquet analysis. Place the repository's SLURM jobs, `Inputs/`, `CSV/`, `scripts/` and `Plots/` directories in `hBN.save/`. Ensure that `LOG/` exists before submitting the jobs.

### Updating the Reciprocal-Space Parameters

For the supplied unshifted hBN mesh, the 10 irreducible k points correspond to 10 screening q points. The following Bash commands use this count for `QpntsRXs` and the dense-grid count (36,281 G-vectors) for the exchange and Hartree cutoffs. They edit the four inputs in place.

```bash
export FROM="/path/to/nscf.out"
export TO="/path/to/hBN.save/Inputs"

NK=$(grep -m1 'number of k points' "$FROM" | awk '{print $NF}')
NG=$(grep -m1 -E 'Dense +grid:' "$FROM" | awk '{print $3}')
sed -Ei "/^% QpntsRXs/{n;s/[0-9]+ *[|] *$/${NK:?} |/;}" "$TO/BSE.in"
sed -Ei "s/^(BSENGexx|HARRLvcs|EXXRLvcs)= *[0-9]+/\1= ${NG:?}/" "$TO"/{BSE,COL,YNL,Y_FLQ}.in
```

The optical BSE remains at Q1. For the first run, retain `FFTGvecs = 5733 RL` in all four inputs. LUMEN reports this value in `r_setup` after symmetry rotation. If a matching equilibrium report is available, the following commands extract the final value and update all four files.

```bash
FFT=$(awk '/WF G-vectors|Increasing wf_ng from/ {n=$NF} END {print n}' "$TO/../r_setup")
sed -Ei "s/^FFTGvecs= *[0-9]+/FFTGvecs= ${FFT:?}/" "$TO"/{BSE,COL,YNL,Y_FLQ}.in
```

---

## 4. Running the Calculations

The five SLURM jobs are submitted in the order given below. Each stage must complete successfully before the next stage is submitted. In particular, all tasks in the frequency array must finish before the excitonic analysis is performed.

### SLURM Resources

The supplied jobs use partition `c8`, with one node per job or array task.

| Job | MPI tasks | CPUs per task | Execution |
| --- | ---: | ---: | --- |
| `BSE.job` | 16 | 2 | Single job |
| `TDSHF.job` | 16 | 2 | Single job |
| `FrqArr.job` | 8 | 1 | 64 array tasks, up to 8 concurrent |
| `ExcANL.job` | 1 | 4 | Python analysis |
| `Plots.job` | 1 | 1 | Python plotting |

### 4.1. Equilibrium BSE

```bash
sbatch BSE.job
```

The job performs the following operations:

1. Conversion of the Quantum ESPRESSO data using `p2y`.
2. Initialization of the equilibrium `SAVE/` database.
3. Calculation of the BSE eigenvalues and eigenvectors at zero exciton momentum (Q-point index 1 in LUMEN), using [`Inputs/BSE.in`](./Inputs/BSE.in).
4. Reduction of the crystal symmetries using [`Inputs/FSypp.in`](./Inputs/FSypp.in), producing `FS_TDSHF/`.

The principal BSE and symmetry-reduction parameters are:

| Input | Parameter | Value | Description |
| --- | --- | --- | --- |
| `BSE.in` | `BSEQptR` | 1–1 | Optical excitons at zero total momentum |
| `BSE.in` | `BSEBands` | 1–8 | Four valence and four conduction bands |
| `BSE.in` | `BSEmod` | `resonant` | Resonant BSE |
| `BSE.in` | `Lkind` | `full` | Full electron–hole propagator |
| `BSE.in` | `BSKmod` | `SEX` | Screened-exchange kernel |
| `BSE.in` | `DipBands`, `BndsRnXs` | 1–80 | Dipoles and screening band ranges |
| `BSE.in` | `QpntsRXs` | 1–10 | Screening momentum transfers |
| `BSE.in` | `NGsBlkXs` | 5000 mHa | Screening cutoff |
| `BSE.in` | `KfnQP_E` | 3.64670676 eV, 1, 1 | Scissor and band-stretching parameters |
| `BSE.in` | `WRbsWF` | Enabled | Save BSE eigenvectors |
| `FSypp.in` | `Efield1` | (0, 1, 0) | Retain symmetries compatible with the applied field |
| `FSypp.in` | `RmTimeRev` | Enabled | Remove time-reversal symmetry |

The eigenvectors required for the excitonic analysis are stored in `BSE/ndb.BS_diago_Q1`.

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

The principal collision-kernel parameters in `COL.in` are:

| Parameter | Value | Description |
| --- | --- | --- |
| `COLLBands` | 1–8 | Active band range |
| `HXC_Potential` | `SEX+HARTREE` | Hartree and screened-exchange contributions |
| `HARRLvcs`, `EXXRLvcs` | 36281 RL | Hartree and exchange cutoffs |
| `CORRLvcs` | 5000 mHa | Screened interaction cutoff |
| `COLLCut` | 0.0005 | Collision kernel cutoff |

The principal nonlinear-response parameters in `YNL.in` are:

| Parameter | Value | Description |
| --- | --- | --- |
| `NLCorrelation` | `SEX` | Screened-exchange approximation |
| `NLBands` | 1–8 | Active band range |
| `NL_CPU`, `NL_ROLEs` | `16 1`, `w k` | Frequency and k-point parallelization |
| `NLintegrator` | `CRANKNIC` | Crank–Nicolson integrator |
| `NLstep` | 0.0025 fs | Time step |
| `NLDamping` | 0.2 eV | Damping |
| `GfnQP_E` | 3.64670676 eV, 1, 1 | Scissor and band-stretching parameters |
| `Field1_kind` | `SOFTSIN` | Driving field |
| `Field1_pol` | `linear` | Linear polarization |
| `Field1_Dir` | (0, 1, 0) | Cartesian y direction |
| `Field1_Int` | 1000.0 kWLm2 | Incident field intensity |
| `NLEnRange` | 0.5–10.5 eV | Incident photon energy range |
| `NLEnSteps` | 203 | Number of photon energies |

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

The Floquet input `Y_FLQ.in` uses the same field intensity, polarization, time step, damping, scissor correction and active bands as the real-time calculation. The parameters specific to the frequency array and Floquet sampling are:

| Parameter | Value | Description |
| --- | --- | --- |
| SLURM array | `0-63%8` | One calculation per pump energy, up to eight concurrent tasks |
| `Field1_Freq` | `@PUMP_EV@` | Incident photon energy supplied by the pump table |
| `FLOrder` | 4 | Nine Fourier modes from -4 to +4 |
| `NLStepDiv` | Enabled | Time-step subdivision for Floquet sampling |
| `NL_CPU` | `1 8` | One frequency group and eight k-point MPI ranks |
| `NL_ROLEs` | `w k` | Frequency and k-point parallelization |
| `IOtime` | 2, 5, 0.1 fs | Database output intervals |

The stored Floquet checkpoints comprise nine phases within one optical period, followed by samples at one and four periods from the first phase. These eleven samples are used to reconstruct the periodic electronic modes.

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

The principal analysis parameters are defined in the Python source files:

| Script | Parameter | Value | Description |
| --- | --- | --- | --- |
| `FLQ_Read.py` | `MESH` | `[8, 8, 1]` | Full Brillouin-zone mesh |
| `FLQ_Read.py` | `Y` | `[0., 1., 0.]` | Cartesian polarization direction |
| `FLQ_Basis.py` | `N_STATES` | 24 | Minimum number of retained low-energy excitons, including the complete final multiplet |
| `FLQ_Basis.py` | `GROUP_EV` | 0.001 eV | Maximum energy span of an excitonic multiplet |
| `FLQ_Fourier.py` | Fourier indices | -4 to +4 | Periodic orbital reconstruction |
| `FLQ_SHG.py` | `theta` grid | 96 phases | Integration over one optical period, with a 48-phase comparison |
| `FLQ_SHG.py` | Berry expansion | Degrees 1–6 | Optical contribution decomposition |
| `FLQ_SHG.py` | Harmonics | +2 and -2 | Second-harmonic coherence |

The scripts use the selected equilibrium exciton basis to generate individual optical contributions and the residual contribution outside that basis.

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

The plotting parameters are defined directly in the scripts:

| Script | Parameter / setting | Value or behavior |
| --- | --- | --- |
| `plot_chi.py` | `figsize` | 8.2 × 6.2 inches |
| `plot_chi.py` | Real-time comparison | Reads `LOG/RT.csv` if present |
| `plot_X.py` | `figsize` | 10.3 × 5.8 inches |
| `plot_X.py` | `LogNorm` | From the maximum coherence multiplied by 1e-6 to the maximum coherence, shared between both panels |
| `plot_mathcal_X.py` | `figsize` | 8.5 × 8 inches |
| `plot_mathcal_X.py` | `strongest` | Four multiplets with the largest peak contribution in each optical channel |
| All plotting scripts | `dpi` | 220 |

---

## 5. Python Scripts

The analysis scripts use the database paths and parameters defined in the source files. The following table summarizes their inputs, numerical operations and outputs.

| Script | Inputs and principal settings | Operation / output |
| --- | --- | --- |
| [`FLQ_Check.py`](./scripts/FLQ_Check.py) | `SAVE/`, including `ns.db1`, `ndb.kindx` and wavefunction fragments | Checks the lattice and database availability. |
| [`FLQ_Pumps.py`](./scripts/FLQ_Pumps.py) | `CSV/pump.csv`, `Inputs/Y_FLQ.in`, `@PUMP_EV@` | Reads incident photon energies and constructs the frequency-dependent input text. |
| [`FLQ_Input.py`](./scripts/FLQ_Input.py) | `FLQ_RECORD` supplied by `FrqArr.job` and the pump table | Writes `FS_TDSHF/FLQ_XXX/Y_FLQ_XXX.in` for the selected array task. |
| [`FLQ_Read.py`](./scripts/FLQ_Read.py) | Lattice, nonlinear, orbital and overlap databases; `MESH`, `NK`, `Y` and `HA_EV` (27.2113834 eV/Ha) | Reads the full lattice, eleven Floquet orbital checkpoints, Berry overlaps and field amplitude. |
| [`FLQ_RT.py`](./scripts/FLQ_RT.py) | `FS_TDSHF/NL/`; 203 frequencies, final optical period and Fourier orders -4 to +4 | Fits the real-time polarization and extracts harmonic +2; writes `LOG/RT.csv`. |
| [`FLQ_Fourier.py`](./scripts/FLQ_Fourier.py) | Orbital matrices `C`, sample times `t`, pump frequency `omega` | Fits the one-period map, extracts quasienergies and reconstructs nine Fourier coefficients for each component of a periodic mode. |
| [`FLQ_Basis.py`](./scripts/FLQ_Basis.py) | Equilibrium and driven `SAVE/` databases, `BSE/ndb.BS_diago_Q1`, `N_STATES`, `GROUP_EV` | Aligns Bloch wavefunctions and constructs the exciton projection and multiplet assignments. |
| [`FLQ_SHG.py`](./scripts/FLQ_SHG.py) | Floquet modes, Berry overlaps and exciton projection; 96 phase samples; expansion through degree 6 | Calculates the susceptibility, excitonic coherences, optical contributions and residual. |
| [`FLQ_Export.py`](./scripts/FLQ_Export.py) | Complex frequency-dependent results and exciton metadata | Stores individual and multiplet-resolved quantities in CSV and NPZ formats. |
| [`FLQ_Scan.py`](./scripts/FLQ_Scan.py) | `FS_TDSHF/FLQ_000/` through `FLQ_063/`, pump table and equilibrium exciton basis | Coordinates the complete frequency-dependent excitonic analysis and writes the output in `LOG/`. |

The `FLQ_Check.py` script provides an optional database inspection. Input generation is performed by the frequency array job, and the numerical modules are imported by the main analysis scripts. Reconstruction diagnostics are exported in `LOG/checks.csv`.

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

Let $S$ denote the set of retained exciton states. The individual optical contributions and residual satisfy:

```math
\chi_{yyy}^{(2)} = \sum_{\lambda \in S} \mathcal{X}_{\lambda}^{(2)} + \mathcal{X}_{\mathrm{Rest}}^{(2)}.
```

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
