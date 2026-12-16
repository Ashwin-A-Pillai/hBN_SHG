# hBN at one pump energy

This example decomposes the y-polarized second harmonic into interband and
intraband contributions. TDHSEX adds a projection onto equilibrium excitons
at Q = Γ. IPA gives an independent-particle control. There is no FBSE solve,
phase scan, frequency array, input patching, or automated job submission.

## What the inputs actually provide

| Model | Single incident energy | Driven data | Equilibrium basis |
| --- | ---: | --- | --- |
| TDHSEX, `NLCorrelation="SEX"` | 9.810344827586 eV | `TDHSEX/FS_TDSHF/FLQ_061` | `TDHSEX/Bfull/ndb.BS_diago_Q1` |
| IPA | 10.450740009280 eV | `IPA/FS_IPA/FLQ_064` | None |

The two examples have different pump energies. Do not interpret their
difference as a same-frequency excitonic correction. The numerical suffixes
are record IDs. Each model has **one** supplied production Floquet input.
The optional `YNL.in` sweep gives a separate real-time reference over
0.50–10.5 eV, with `NLEnSteps=203`. It does not contain the single-frequency
wavefunctions for a decomposition at every energy.

Both drives use bands 1–8, a fixed scissor of 3.64670676 eV, a y-directed
linear field and `FLOrder=4` for the monochromatic record. No GW step is
required. The attached `Bfull.in` requests **all 37** Q points and saves
eigenvectors with `WRbsWF`. This can be expensive even though only Q1 is
used here. Reuse a matching completed run if available. The separate
`Bbar.in` changes the exchange convention and only requests Q1.

## Prepare once

1. Work in the extracted directory containing `run_hbn.py` and `hBN_Inputs/`.
   Run the commands below there. Keep one clean directory per experiment.
2. Load the MPI, HDF5, NetCDF and math libraries for your LUMEN build. Make
   `yambo`, `yambo_nl` and `ypp_nl` available in PATH, or set `YAMBO`, `YNL`
   and `YPP_NL` to their absolute paths in the submission environment. Use a
   LUMEN build compatible with the supplied 2.1.0 inputs and sampled
   `ndb.RT_V_bands` output. Activate Python 3.10+ with NumPy, SciPy,
   Matplotlib, netCDF4 and a compatible YamboPy installation, such as the
   `yambopy-fl-analysis` checkout used for these calculations. Make sure
   Slurm inherits this environment. If required by your MPI installation,
   set `SLURM_MPI_TYPE=pmix` in that environment.
3. Supply an initialized equilibrium `TDHSEX/SAVE/` and, for the optional
   IPA run, a separate initialized `IPA/SAVE/`. Use the same nonmagnetic
   hBN ground state and wavefunctions. The inputs assume 8 electrons, an
   18 × 18 × 1 grid and at least 200 bands. Starting from a matching QE NSCF
   calculation, run `p2y` followed by `yambo` in the QE save directory and
   copy the resulting entire `SAVE/` into each chosen model directory.
   The archive contains inputs only. Keep `ns.db1`, `ndb.kindx`,
   `ns.wf_fragments_*` and all companion files together. The equilibrium and
   driven wavefunctions are needed to align the Bloch bases.

Create the log directory before submitting any job. The dry run prints the
native command without launching or modifying anything. The check uses
YamboPy to expand the equilibrium mesh.

```console
mkdir -p .diagnostics
python3 run_hbn.py TDHSEX flq --dry-run
python3 run_hbn.py TDHSEX check
```

## Submit one stage at a time

Each line below is a **separate manual submission**. The Python file is
itself the Slurm job. Wait for a successful exit before entering the next
line. `--wait` keeps the terminal attached until that job ends. For
disconnected operation omit it and check the returned job ID with
`sacct -j JOBID --format=JobID,State,ExitCode`. Read `.diagnostics/<name>.<jobid>.log`
and the native report if a stage fails. The runner launches MPI through
`srun` inside the allocation. Submit the Python driver once per step.

The examples use c8. Adapt the partition, time, memory and account options
to your cluster. Keep 8 MPI ranks for `flq` and 16 for `nl` to match the
supplied `NL_CPU` values.

### TDHSEX

```console
sbatch --wait -p c8 -N1 -n16 -c2 -J BN-full run_hbn.py TDHSEX full
sbatch --wait -p c8 -N1 -n1  -c1 -J BN-fix  run_hbn.py TDHSEX fix
sbatch --wait -p c8 -N1 -n16 -c2 -J BN-col  run_hbn.py TDHSEX col
sbatch --wait -p c8 -N1 -n8  -c1 -J BN-flq  run_hbn.py TDHSEX flq
```

| Stage | Input | Result under `TDHSEX/` |
| --- | --- | --- |
| `full` | `Bfull.in` | Q1 energies, transition table and complex eigenvectors in `Bfull/ndb.BS_diago_Q1` |
| `dip` | `DIP.in` | Equilibrium `DIP_IXT_ALL/ndb.Overlap` and `ndb.dipoles` with `derk` and `DipBandsALL` |
| `fix` | `FSypp.in` | `ypp_nl` applies field-compatible symmetry reduction to an independent `RT_setup/SAVE` copy, then `yambo_nl` initializes `FS_TDSHF/SAVE` |
| `col` | `COL.in` | Static screening and collision kernel in `FS_TDSHF/COL` |
| `flq` | `Y_FLQ_061.in` | `ndb.Nonlinear`, `ndb.Overlap`, `ndb.RT_V_bands` and `ndb.RT_V_bands_K_section` in `FS_TDSHF/FLQ_061` |

The separate equilibrium dipoles are optional. To generate them, use
`sbatch --wait -p c8 -N1 -n1 -c2 -J BN-dip run_hbn.py TDHSEX dip`.
Keep the two overlap databases in their native locations. Substituting
equilibrium overlaps for the driven ones breaks the wavefunction conventions.
If desired, the separate transverse BSE can be run after `full` with
`sbatch --wait -p c8 -N1 -n16 -c2 -J BN-bar run_hbn.py TDHSEX bar`.

### Optional IPA control

```console
python3 run_hbn.py IPA check
sbatch --wait -p c8 -N1 -n1 -c1 -J IP-fix run_hbn.py IPA fix
sbatch --wait -p c8 -N1 -n8 -c1 -J IP-flq run_hbn.py IPA flq
```

IPA bypasses the collision and BSE stages. `IPA.in` is a separate linear
optics control, available via `sbatch --wait -p c8 -N1 -n16 -c2 -J IP-lin run_hbn.py IPA linear`.
The files `reference_RT.in` and `reference_FLOQUET.in` in the IPA inputs
actually select SEX. They are retained only for reference. `P2_preflight.in`
is an additional IPA test at another pump energy. None of these three files
is substituted for the production IPA inputs.

### Optional real-time reference

After `fix` and, for TDHSEX, `col`, run either pair. Each `nl` uses
`YNL.in` and writes `NL/ndb.Nonlinear` under that model's driven branch.
Then `ypp` uses `anl.in` for the native harmonic reference under `DE2/`.
These two stages are independent of the monochromatic `flq` calculation.

```console
sbatch --wait -p c8 -N1 -n16 -c2 -J BN-nl  run_hbn.py TDHSEX nl
sbatch --wait -p c8 -N1 -n1  -c1 -J BN-ypp run_hbn.py TDHSEX ypp
```

```console
sbatch --wait -p c8 -N1 -n16 -c2 -J IP-nl  run_hbn.py IPA nl
sbatch --wait -p c8 -N1 -n1  -c1 -J IP-ypp run_hbn.py IPA ypp
```

The driver preserves the original inputs and refuses to overwrite a previous
stage. If a job stops, inspect its report and archive that stage's failed
outputs and working input before a retry. If you already have matching
native results, retain the database fragments and reports and proceed to
the analysis in the corresponding layout.

## Calculate the SHG channels

From the same submission directory, first exercise the math on a tiny
constructed example. This takes no native files and writes no hBN results.

```console
python3 FLQ_SHG.py TDHSEX --self-test
```

After the four TDHSEX jobs above have succeeded, submit the analysis once.
For an existing calculation, use the same directory layout and keep both
the equilibrium and field-reduced SAVE directories.

```console
sbatch --wait -p c8 -N1 -n1 -c2 -J BN-shg FLQ_SHG.py TDHSEX
```

If you also ran IPA, submit its analysis separately.

```console
sbatch --wait -p c8 -N1 -n1 -c2 -J IP-shg FLQ_SHG.py IPA
```

Inside an existing allocation, the equivalent TDHSEX command with an
explicit state count and sampling grid is

```console
python3 FLQ_SHG.py TDHSEX --states 24 --nodes 48
```

The default keeps the lowest 24 available states and completes the
boundary multiplet within 1 meV. Increase `--states` to resolve more of
the complement. A larger calculation may need more memory. The analysis
regenerates the tables and plots in the same locations on each run.

### Read the results

Start with `TDHSEX/Data/chi.csv`. Each complex quantity has real, imaginary
and absolute-value columns. At this single pump the exciton plot uses the
**equilibrium exciton energy** on its horizontal axis.

| File under the model directory | Meaning |
| --- | --- |
| `Data/chi.csv` | Complex interband, intraband and total susceptibility, plus a direct Berry evaluation |
| `Data/mathcal_X.csv` | Optical contributions of each equilibrium exciton and the unprojected remainder `Rest` |
| `Data/multiplets.csv` | Complex optical sums for complete energy groups |
| `Data/X.csv` | Signed +2 and −2 Fourier coordinates of the density coherence X and occupied graph x |
| `Data/SHG.npz` | Complex arrays, pump energy, field coefficient and retained basis labels when available |
| `Img/SHG_channels.png` | Magnitudes of the three optical channels |
| `Img/SHG_excitons.png`, `Img/SHG_coordinates.png` | Excitonic optical contributions and coordinate norms by multiplet |
| `.diagnostics/SHG.json` | Native trace replay, projection, sampling and series checks |

IPA has no equilibrium exciton basis. It writes the aggregate table,
array archive, channel plot and diagnostic record only.

### Conventions and checks

`FLQ_Read.py` uses YamboPy for the native nonlinear, lattice, wavefunction
and exciton data and netCDF4 for the sampled occupied orbitals. It aligns
the equilibrium and driven Bloch bases using wavefunction overlaps. Keep
the two Python analysis files from this example together.

For occupied columns C in the equilibrium band basis, define
\(Z=C_c C_v^{-1}\) and \(R=Z(I+Z^\dagger Z)^{-1}\). The interband
polarization is the linear Berry-link functional applied to R. The
intraband part contains its normalization correction on Z − R, the
quadratic geometric term and orders three through six. Each higher order
is shared among the excitonic rows by its directional derivative divided
by that order. This keeps mixed contributions. `Rest` is computed from
the residual transition fields and has no single exciton energy.

Add **complex** optical rows, including `Rest`, before taking absolute
values. The interband and intraband sums must reproduce the corresponding
columns of `chi.csv`. The normalization is the finite-field polarization
at 2ω divided by the squared positive-frequency field coefficient, in
atomic units using the supercell volume. Converting to an intrinsic
two-dimensional sheet response requires a separate convention. Raw X
and x depend on the eigenvector phase and do not measure populations.

The script compares the reconstructed polarization with the native y
trace, and 48 with 96 integration points by default. It also compares the
channel sum to the direct occupied-link result. On a sampling failure,
try `--nodes 96`. On a frame or native replay failure, check the SAVE
pair, band range, input energy and overlap ordering before interpreting
the results. A missing database cannot be reconstructed from the inputs
or an aggregate optical spectrum.

The example was checked with synthetic YamboPy databases and the
original input files. No material data, executable or cluster account
is bundled.
