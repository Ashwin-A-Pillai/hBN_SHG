# hBN_FX · Monolayer hBN · 8 × 8 × 1 · 70 Ry · 80 bands

This workflow computes the complex yyy response $\chi^{(2)}$, the density coherences $X^{(\pm2)}_\lambda$ and the optical contributions $\mathcal X^{(2)}_\lambda$ at 64 pump energies. The equilibrium exciton basis is Q1 ($\Gamma$) only. The calculation ends after the SHG decomposition.

## Working directory

Use the top level of your completed scalar QE NSCF `.save` directory as `$PWD`.
The supplied QE run has one B atom and one N atom, eight electrons, an
unshifted 8 × 8 × 1 mesh, 80 bands and 70/280 Ry wavefunction and charge
density cutoffs. Keep `data-file-schema.xml`, the UPFs, the charge
density and all `wfc*.hdf5` files together. These QE files come from your NSCF run.

For example, from the directory containing the ZIP and a clean `hBN.save`, run

```bash
unzip hBN_FX.zip
cd hBN.save
cp -a ../hBN_FX/. .
```

Use a fresh extraction and a clean QE directory to avoid mixing files from earlier runs.
Submit all jobs from this same `$PWD`. Keep `LOG/` in place before the first submission
because Slurm opens its output streams before the script starts.

| Path relative to `$PWD` | Contents |
| --- | --- |
| `CSV/hBN.csv` | The Γ–M–K–Γ high-symmetry path in reduced coordinates from the v3s IBZ table. Kept for reference. The optical BSE uses Q1 only. |
| `CSV/pump.csv` | 64 TD-HSEX records, pump energies in eV and corresponding zero-based RT indices. |
| `Inputs/` | `BSE.in`, `FSypp.in`, `COL.in`, `YNL.in` and one template, `Y_FLQ.in`. |
| `scripts/` | The `FLQ_*.py` input and analysis scripts. |
| `Plots/` | Three Python plotting scripts. Each writes its PNG to `$PWD`. |
| `LOG/` | Slurm streams, initialization output, BSE reports, exported CSV tables and NPZ spectra. |
| `FS_TDSHF/` | Created by `BSE.job`. Contains the field-reduced `SAVE/`, then `COL/`, `NL/` and the individual `FLQ_###/` calculations with their native reports. |

## Restart after the failed BSE run

The earlier dipole calculation tried to distribute 196 conduction bands.
This NSCF database contains four occupied and 76 empty bands. The inputs
now use all 80 available bands for dipoles and screening. The active
window for the exciton and time-dependent calculations remains 1–8.

Keep the failed run for reference. Start the corrected workflow from a clean
copy of the completed K8/E70/B80 QE files. The same NSCF output can be reused.
Replace both `Inputs/` and `scripts/` together. Keep the previous Yambo
`SAVE/`, `BSE/`, `RT_setup/` and `FS_TDSHF/` outside the new working directory.
Check that no earlier submissions are writing there. The first job runs
conversion, setup and the Q1 BSE again.

## Submit on c8

**Submit one line at a time. Wait for each job to finish successfully before entering the next line.** For the array, wait for all 64 tasks.

```bash
sbatch BSE.job
sbatch TDSHF.job
sbatch FrqArr.job
sbatch ExcANL.job
sbatch Plots.job
```

| Job | What it runs | What to look for |
| --- | --- | --- |
| `BSE.job` | Run `p2y`, initialize with `yambo`, solve the Q1 BSE, then run `ypp_nl` FixSymm on an independent copy. | `BSE/ndb.BS_diago_Q1`, original `SAVE/`, field-reduced `FS_TDSHF/SAVE/` |
| `TDSHF.job` | Initialize the reduced SAVE with `yambo_nl`, build COL, propagate NL using COL, then fit the 203 real-time traces. | `FS_TDSHF/COL/`, `FS_TDSHF/NL/`, `LOG/RT.csv` |
| `FrqArr.job` | Each task generates one monochromatic input and runs it with the COL kernel. Up to eight tasks run concurrently. | `FS_TDSHF/FLQ_000/` through `FLQ_063/` |
| `ExcANL.job` | Align the two Bloch bases once, reconstruct the electronic modes and project the response for every pump. | `LOG/spectrum.npz`, CSV tables and `LOG/checks.csv` |
| `Plots.job` | Read the saved files and draw the figures. | `chi.png`, `X.png`, `mathcal_X.png` |

All jobs use one node on `c8`. The MPI calculations use `prun` from the `prun/2.2` module. QE conversion, database initialization, symmetry reduction and each Python script run once directly. The parallel stages of `BSE.job` and `TDSHF.job` use 16 MPI ranks × 2 CPUs. Each Floquet task uses 8 ranks × 1 CPU. Analysis uses one process with 4 CPUs. Slurm applies the site's memory and wall-time defaults. Each job writes `LOG/%x.%j.out` and `LOG/%x.%j.err`, where `%x` is the job name and `%j` the job ID. Array tasks print their index and record name. The native initialization outputs are `LOG/p2y.out`, `LOG/setup.out` and `LOG/setup_nl.out`. No job submits another job.

If you use your separate personal launcher, copy it beside the five jobs and
run `bash submit_hBN_FX.sh` once in place of the five manual submissions.
That launcher selects your private LUMEN installation for the submitted jobs.

## How the frequency array works

`FrqArr.job` runs array indices 0–63, with up to eight running simultaneously.
It sets `FLQ_RECORD` and calls `scripts/FLQ_Input.py` before starting `prun`.
The script reads that record from `CSV/pump.csv` and substitutes its decimal
energy for `@PUMP_EV@` on the `Field1_Freq` line of `Inputs/Y_FLQ.in`.
Only the record directory receives a new file. The template stays unchanged.

| Array index | Energy (eV) | Generated input |
| --- | ---: | --- |
| 0 | 0.500000000000 | `FS_TDSHF/FLQ_000/Y_FLQ_000.in` |
| 61 | 9.810344827586 | `FS_TDSHF/FLQ_061/Y_FLQ_061.in` |
| 63 | 10.450738916256 | `FS_TDSHF/FLQ_063/Y_FLQ_063.in` |

The pump selection samples the 203-point RT grid $0.5+10j/203$ eV,
with $j=0,\ldots,202$. Keep the template and pump table unchanged between
running the array and analyzing it. The analysis compares each saved input
with the template and checks the frequency in the native database.

## Environment and fixed inputs

The job headers use the Claudia modules from the hBN preset, PMIx, LUMEN executables in `/home/attaccalite/SOFTWARE/lumen/bin`, Python in `/home/pillai/miniconda3/envs/yambo-lelphc/bin` and YamboPy in `/home/pillai/my_codes/yambopy-fl-analysis`. Check those paths if moving to another installation. Use a LUMEN build compatible with the supplied 2.1.0 inputs, especially the sampled orbital and overlap databases. The calculation scripts require Python 3.10+, NumPy, SciPy, netCDF4 and YamboPy with `YamboLatticeDB`, `YamboWFDB`, `YamboExcitonDB` and `YamboNLDB`.

- `Inputs/BSE.in` sets `BSEQptR = 1 | 1`, `Lkind="full"`, `BSEmod="resonant"` and `WRbsWF`. The range `QpntsRXs = 1 | 10` covers the equilibrium irreducible screening momenta. Only the Q1 exciton problem is solved.
- The Coulomb cutoff is `slab z`. Both `DipBands` and `BndsRnXs` span bands 1–80 in BSE and COL. Screening retains the 5000 mHa cutoff. BSE, collisions and propagation use bands 1–8, comprising four occupied and four empty bands. The 3.64670676 eV scissor enters BSE and propagation. COL uses unshifted energies.
- `FSypp.in` preserves the y field and removes time reversal. `YNL.in` uses SEX, CRANKNIC, 0.0025 fs steps, 0.2 eV damping and a linearly polarized SOFTSIN field of 1000 kWLm2 in native input units.

## Grid and normalization

The 10 irreducible k points in the equilibrium database expand to 64 points.
FixSymm changes the symmetry reduction. The driven reader uses the stored
point count in its own database and checks the expanded grid. COL uses the
reduced-symmetry database for its momentum transfers. Only the equilibrium
BSE input sets the explicit range 1–10.

The setup report raises the wavefunction G-vector count from 5711 to 5733
for symmetry rotations. The four calculation inputs use `FFTGvecs = 5733 RL`.
The charge basis has 36281 G vectors, used for `BSENGexx` in the BSE and
`HARRLvcs` and `EXXRLvcs` in the COL, NL and Floquet inputs.

The Q1 transition table has 64 × 4 × 4 = 1024 entries. The Berry links
advance by 1/8 along either in-plane reciprocal vector. The transition
normalization uses √64 = 8. The 64 pump energies are an independent list
in `CSV/pump.csv`. The 203 real-time frequencies are unchanged.

This unshifted mesh misses the exact K point at (1/3, 1/3, 0). The path in
`CSV/hBN.csv` still identifies that high-symmetry point. Check the lowest
bright Q1 energy before assuming the retained scissor gives 6 eV on this grid.
The new mesh and screening window require a separate convergence check.

## Python scripts

Run these commands from the directory containing the jobs, with the corresponding environment loaded. The jobs already execute the necessary calculations. The direct commands are useful when only the analysis needs repeating.

| Command | Purpose |
| --- | --- |
| `scripts/FLQ_Input.py` | Called by `FrqArr.job` to write the selected input. No manual preparation is needed. |
| `python3 scripts/FLQ_Check.py` | Optional manual inspection of the local SAVE, species, spin, band count and full mesh. |
| `python3 scripts/FLQ_RT.py` | Fit harmonics −4 through +4 over the final period of each NL trace and export the yyy second harmonic. |
| `python3 scripts/FLQ_Scan.py` | Read all 64 records directly in pump order and write the SHG tables and arrays. |

The following files are imported by those scripts.

| Module | Role |
| --- | --- |
| `scripts/FLQ_Pumps.py` | Load the pump table and render the shared input template with the original decimal precision. |
| `scripts/FLQ_Read.py` | Read the lattice and nonlinear field with YamboPy and the sampled orbitals and forward links with netCDF4. |
| `scripts/FLQ_Basis.py` | Read the Q1 wavefunctions and eigenvectors, match k points modulo reciprocal translations, align valence and conduction states, and form the projection dual. |
| `scripts/FLQ_Fourier.py` | Recover the electronic periodic modes from nine phases, then check the stored one-period and four-period orbitals. |
| `scripts/FLQ_SHG.py` | Evaluate the Berry polarization, signed density harmonics and optical contributions, including the unprojected remainder. |
| `scripts/FLQ_Export.py` | Write complex NPZ arrays, real/imaginary/magnitude CSV columns and plot-ready multiplet sums. |

## Read and replot

From `$PWD`, run these commands with NumPy and Matplotlib installed.
To plot locally, copy `Plots/` and `LOG/spectrum.npz` with the same directory
layout. Include `LOG/RT.csv` for the real-time overlay. The PNGs appear
directly in the directory where you run the commands.

```bash
python3 Plots/plot_chi.py
python3 Plots/plot_X.py
python3 Plots/plot_mathcal_X.py
```

| Output under `LOG/` | Interpretation |
| --- | --- |
| `chi.csv` | Interband, intraband, total and directly evaluated Berry responses. The first plot overlays the RT magnitude when `RT.csv` is available. |
| `X.csv` | Complex density coordinates at both Fourier signs. The heatmaps show their norms within complete multiplets. |
| `mathcal_X.csv` | Individual optical rows, including the residual `Rest` and the intraband terms `norm`, `pair` and `higher`. |
| `multiplets.csv` | Coherent sums by multiplet. The third plot shows the four strongest groups per channel and the remainder. |
| `spectrum.npz` | Complex response arrays indexed by pump first, plus `k_mesh` and `transition_count`. The last column of each optical array is `Rest`. The coordinate arrays contain only the retained states. |
| `checks.csv` | Orbital replay, polarization replay, link expansion, projection closure and 48 versus 96 samples per cycle. |

```python
import numpy as np

d = np.load("LOG/spectrum.npz", allow_pickle=False)
energy = d["pump_eV"]
chi = d["chi_total"]
X = d["X_plus"]                # [pump, retained state]
mathcal_X = d["total"]         # [pump, retained state plus Rest]
np.testing.assert_allclose(mathcal_X.sum(axis=1), chi)

# Task 61 of the array already provides FLQ_061.
i = np.flatnonzero(d["record"] == "FLQ_061").item()
print(energy[i], chi[i])
```

The default keeps the lowest 24 states and completes the boundary multiplet within a 1 meV maximum energy span. `N_STATES` is near the top of `FLQ_Basis.py`. A larger retained basis redistributes the remainder. The total includes all transition fields. Sum complex optical rows before taking magnitudes.

For occupied columns $C$, the graph is $Z=C_c C_v^{-1}$ and the interband density is $R=Z(I+Z^\dagger Z)^{-1}$. The signed $X_\lambda$ are projections of $R/\sqrt{N_k}$ with Fourier weights $e^{\pm 2i\omega(t-t_0)}$. They are phase-dependent coherences. The interband optical term uses the linear Berry functional on $R$. The intraband term includes the correction on $Z-R$ and geometric terms of degrees 2–6. Each homogeneous term is shared using its directional derivative divided by its degree.

The optical normalization is $P_y(2\omega)/F_{y,+}^2$ in supercell atomic units. The vacuum height remains in this quantity. Extracting a sheet response or verifying the perturbative weak-field limit requires further information.

## Reruns and numerical checks

Every submission starts the listed stages from the beginning. Resubmitting `TDSHF.job` launches both COL and NL again. Resubmitting `FrqArr.job` launches all 64 tasks. To repeat just the Python analysis, use its command above.

All jobs use `set -euo pipefail` and `ulimit -l unlimited`. An unsuccessful command stops the job. If the cluster disallows unlimited locked memory, the job stops at that line. The jobs perform no report parsing or restart checks. Inspect the Slurm logs and native reports before submitting the next stage.

Keep the original and field-reduced SAVE directories, their wavefunction fragments and the matching `ndb.Overlap` for each pump. A native y-trace discrepancy above 0.002 or an optical closure, series or sampling error above 0.001 stops analysis. Check the input, frame and checkpoint history before interpreting results.

The fixed inputs and numerical conventions follow [hBN_SHG](https://github.com/Ashwin-A-Pillai/hBN_SHG/tree/f58e6d0726fdedbe3d6275a7978ffb10018e1cda). The pump selection comes from the archived hBN master spectrum. Local checks used the reported 10 k points and 24 symmetry operations for mesh expansion, plus synthetic 8 × 8 × 1 NetCDF data, YamboPy and stand-ins for the scheduler and native executables for the 64-pump scan. The production LUMEN calculation still requires the cluster.
