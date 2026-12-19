# Floquet analysis of second-harmonic generation in monolayer hBN

Shine linearly polarized light on a monolayer of hexagonal boron nitride (hBN). Part of the induced polarization oscillates twice per optical cycle. Which electronic excitations contribute to that signal, and do their contributions reinforce or cancel one another?

This tutorial follows a **toy calculation on an unshifted 8 × 8 × 1 mesh**. You will extract a second harmonic, reconstruct periodic electronic states, and project their response onto equilibrium excitons. The field and measured polarization both point along $y$, so the component is $\chi^{(2)}_{yyy}(2\omega;\omega,\omega)$.

| Start here | What you need | What you will learn |
| --- | --- | --- |
| [Extract a harmonic](#1-extract-a-harmonic) | Python and NumPy | How phase and field normalization enter the answer |
| [Run the hBN example](#3-prepare-monolayer-hbn) | Quantum ESPRESSO, LUMEN, YamboPy and a Slurm cluster | How to produce and analyze the electronic states |
| [Read the spectra](#6-read-the-spectra) | The saved data, NumPy and Matplotlib | How to distinguish a large exciton coherence from a large optical signal |

To use the repository scripts, clone the project and enter its top-level directory. If you downloaded a ZIP, open the extracted directory containing the five `.job` files instead.

```bash
git clone https://github.com/Ashwin-A-Pillai/hBN_SHG.git
cd hBN_SHG
```

## 1. Extract a harmonic

Write $\theta=\omega(t-t_0)$ for the phase of the pump. Define the complex amplitude of harmonic $n$ by

$$
f_n=\frac{1}{N}\sum_{j=0}^{N-1} f(\theta_j)e^{+in\theta_j},
\qquad \theta_j=\frac{2\pi j}{N}.
$$

The positive sign extracts the coefficient of $e^{-in\theta}$. Use one complete period and omit the repeated endpoint at $2\pi$.

Try a material with a prescribed response $P=0.6E+2E^2$. Since $\cos^2\theta=(1+\cos 2\theta)/2$, the quadratic term produces both a constant offset and a second harmonic. Run this example in a Python session with NumPy.

```python
import numpy as np

theta = 2 * np.pi * np.arange(96) / 96
for amplitude in (0.1, 0.05):
    E = amplitude * np.cos(theta)
    P = 0.6 * E + 2 * E**2
    F1 = np.mean(E * np.exp(1j * theta))
    P2 = np.mean(P * np.exp(2j * theta))
    chi = P2 / F1**2
    print(f"E0 = {amplitude:.2f}   P2 = {P2.real:.6f}   chi = {chi.real:.3f}")
```

```text
E0 = 0.10   P2 = 0.005000   chi = 2.000
E0 = 0.05   P2 = 0.001250   chi = 2.000
```

Halving the field reduces $P_2$ by four while the extracted coefficient stays at two. For a cosine, $F_1=E_0/2$. Dividing by the square of the peak field would give a result four times too small. The hBN calculation uses a sine drive and retains the complex phase of the field at the sampling origin.

## 2. From a periodic drive to a Floquet state

Fourier analysis gives the amplitude and phase of each harmonic of the polarization. To trace that response back to electronic states, use the periodicity of the drive. In units with $\hbar=1$, a Floquet solution has the form

$$
\psi_\alpha(t)=e^{-i\varepsilon_\alpha(t-t_0)}u_\alpha(t),
\qquad u_\alpha(t+T)=u_\alpha(t),\qquad T=\frac{2\pi}{\omega}.
$$

After one period the state acquires a factor $\mu_\alpha=e^{-i\varepsilon_\alpha T}$. The quasienergy $\varepsilon_\alpha$ is defined modulo $\omega$. Adding an integer multiple of $\omega$ shifts the Fourier labels of $u_\alpha$ while leaving $\psi_\alpha$ unchanged.

In this example, each k point has four occupied orbitals expressed in an eight-band basis. Collect them as the columns of an $8\times4$ matrix $C(t)$. The orbitals can mix over a cycle, so [FLQ_Fourier.py](scripts/FLQ_Fourier.py) fits a **four-dimensional one-period map** $L$.

$$
C_0=C(t_0),\qquad C_T=C(t_0+T),\qquad
L=(C_0^\dagger C_0)^{-1} C_0^\dagger C_T.
$$

Diagonalizing $L$ gives the one-period factors and the combinations of occupied orbitals that evolve as Floquet modes. The code checks $C_0L^4$ against a separate sample at $t_0+4T$.

| Samples | Purpose |
| --- | --- |
| Nine phases $t_0+jT/9$ with $j=0,\ldots,8$ | Fit the periodic modes using Fourier indices −4 through +4 |
| Two more samples at $t_0+T$ and $t_0+4T$ | Determine the one-period map and test its prediction |
| 96 phases reconstructed from the modes | Integrate the nonlinear response and compare it with a 48-phase estimate |

`FLOrder=4` gives nine Fourier coefficients per orbital component. The second harmonic is selected later from the polarization. Increasing the number of reconstructed phases improves the integration of nonlinear expressions but adds no new orbital data.

<details>
<summary>Try the Floquet routine on one artificial k point with NumPy</summary>

Run this from the project root. Give one valence orbital a small conduction-band component at twice the drive frequency. The three other occupied orbitals acquire phases but stay entirely in the valence space. Set $\omega=1$ in arbitrary units.

```python
import numpy as np
from scripts.FLQ_Fourier import periodic_modes

t = 2 * np.pi * np.r_[np.arange(9) / 9, 1.0, 4.0]
C = np.zeros((11, 1, 8, 4), complex)  # time, k, band, occupied orbital
C[:, 0, :4, :] = np.eye(4)

b = 0.1
C[:, 0, 0, 0] = np.sqrt(1 - b**2)
C[:, 0, 4, 0] = b * np.exp(-2j * t)
eps = np.array([0.1, 0.2, 0.3, 0.4])
C *= np.exp(-1j * t[:, None, None, None] * eps)

coeff, checks = periodic_modes(C, t, omega=1.0)
print(coeff.shape)               # (1, 4, 9, 8)
print(checks["orbitals_error"])  # close to zero

# Reconstruct the periodic modes and the density element between bands 5 and 1.
theta = 2 * np.pi * np.arange(96) / 96
waves = np.exp(1j * np.outer(theta, np.arange(-4, 5)))
u = np.einsum("th,ahb->tba", waves, coeff[0])
rho51 = (u[:, 4, :] * u[:, 0, :].conj()).sum(axis=1)
rho2 = np.mean(rho51 * np.exp(2j * theta))
np.testing.assert_allclose(rho2, b * np.sqrt(1 - b**2), atol=1e-12)
print(round(rho2.real, 6))       # 0.099499
```

The overall quasienergy phase cancels when an orbital is multiplied by its complex conjugate. The relative phase between bands 5 and 1 survives. That is why the density carries a second harmonic. This artificial example checks the algebra. A material calculation also needs the optical matrix elements and the full k mesh.

</details>

## 3. Prepare monolayer hBN

The model uses two atoms, eight valence electrons, no spin polarization and no spin–orbit coupling. It is deliberately small. The unshifted mesh misses the exact K point at $(1/3,1/3,0)$, so treat peak energies and amplitudes as teaching examples.

| Quantity | Value | Role |
| --- | --- | --- |
| Plane-wave and density cutoffs | 70 and 280 Ry | Quantum ESPRESSO basis |
| Equilibrium mesh | 10 irreducible points, 64 in the full zone | Brillouin-zone sampling |
| Dipoles and screening | Bands 1–80, screening cutoff 5000 mHa | Equilibrium and collision inputs |
| Active bands | Valence 1–4, conduction 5–8 | $64\times4\times4=1024$ electron–hole transitions |
| Exciton momentum | Q1, the $\Gamma$ point | Optical excitons at zero momentum |
| Drive | Linear $y$, `SOFTSIN`, `Field1_Int=1000.0 kWLm2` | One pump polarization throughout |
| Dynamics | 0.0025 fs time step, 0.2 eV damping | Time-dependent Hartree plus screened exchange (TD-HSEX) |

### Generate the QE data

If a matching non-self-consistent (NSCF) calculation is available, use its complete `hBN.save/` directory. Otherwise, the following example starts from the two norm-conserving pseudopotentials [B.pz-vbc.UPF](https://pseudopotentials.quantum-espresso.org/upf_files/B.pz-vbc.UPF) and [N.pz-vbc.UPF](https://pseudopotentials.quantum-espresso.org/upf_files/N.pz-vbc.UPF). Save both in `pseudo/` under the project root.

<details>
<summary>Example Quantum ESPRESSO input and commands</summary>

Save this as `hBN.scf.in`. The lattice constant is in bohr and `celldm(3)` is the ratio of the cell height to the in-plane lattice constant.

```text
&CONTROL
  calculation = 'scf'
  prefix = 'hBN'
  outdir = './qe'
  pseudo_dir = './pseudo'
/
&SYSTEM
  ibrav = 4
  celldm(1) = 4.72431525
  celldm(3) = 5.0
  nat = 2
  ntyp = 2
  ecutwfc = 70
  ecutrho = 280
  occupations = 'fixed'
/
&ELECTRONS
  conv_thr = 1.0d-10
/
ATOMIC_SPECIES
B  10.811  B.pz-vbc.UPF
N  14.006  N.pz-vbc.UPF
ATOMIC_POSITIONS crystal
B   0.6666666667   0.3333333333   0.0
N  -0.6666666667  -0.3333333333   0.0
K_POINTS automatic
8 8 1 0 0 0
```

Copy this input to `hBN.nscf.in`. Change `calculation` to `'nscf'` and add `nbnd = 80` inside `&SYSTEM`. Keep the same `prefix` and `outdir` so the second calculation reads the density from the first.

```bash
mkdir -p qe
pw.x -in hBN.scf.in  > hBN.scf.out
pw.x -in hBN.nscf.in > hBN.nscf.out
```

Run the commands where your system permits compute work. Check for `JOB DONE.` in both outputs. The NSCF summary should show eight electrons, 80 Kohn–Sham states and ten k points. See the [Quantum ESPRESSO input reference](https://www.quantum-espresso.org/Doc/INPUT_PW.html) for the field definitions.

</details>

### Create a working copy

Start in the project root. The commands below assume the QE files are in `qe/hBN.save/`. Use a fresh work directory so that all wavefunctions and databases belong to the same calculation.

```bash
mkdir -p work/hBN.save
cp -a qe/hBN.save/. work/hBN.save/
cp -R Inputs CSV scripts Plots *.job work/hBN.save/
cd work/hBN.save
mkdir -p LOG
```

From this point on, run commands in `work/hBN.save/`. You should see `data-file-schema.xml`, the charge density and wavefunctions alongside the five jobs. Slurm opens its log files before the job starts, so `LOG/` must already exist.

## 4. Run the five jobs

### Configure your cluster

Use a [LUMEN](https://www.lumen-code.org/wiki/index.php?title=Main_Page) build compatible with the 2.1.0 inputs. It must provide `p2y`, `yambo`, `ypp_nl` and `yambo_nl`, including the sampled Floquet orbitals and Berry-link databases. Analysis uses Python 3.10+, NumPy, SciPy, netCDF4 and YamboPy. Plotting uses NumPy and Matplotlib.

Before submitting, edit the environment blocks in the working copies of the jobs. Set the partition, module names, MPI launcher and executable paths for your system. The examples use `c8` and `prun`. Check `PATH`, `PYTHONPATH` and the separate `PYTHON` variable in `FrqArr.job`. The jobs request unlimited locked memory with `ulimit -l unlimited`. Adjust that line if your site enforces a lower limit.

Test the analysis environment with the same Python interpreter the jobs will use.

```bash
python3 -c 'import numpy, scipy, netCDF4, matplotlib'
python3 -c 'from yambopy import YamboLatticeDB, YamboWFDB, YamboExcitonDB, YamboNLDB'
```

**Submit one stage at a time.** The command `sbatch` returns a job ID immediately. Check that the job finished successfully before starting the next stage. Slurm writes standard output and errors to `LOG/`.

### 4.1 Build the optical exciton basis

```bash
sbatch BSE.job
```

The job converts the QE wavefunctions with `p2y` and initializes the equilibrium database. It then solves the resonant Bethe–Salpeter equation (BSE) and saves its eigenvectors in `BSE/ndb.BS_diago_Q1`.

[The BSE input](Inputs/BSE.in) uses `BSEQptR` from 1 to 1, `Lkind="full"` and `WRbsWF`. Here **Q1 is the optical limit**. The ten momenta in `QpntsRXs` are transfers used to construct screening. The exciton calculation itself has one total momentum.

Finally, `ypp_nl` applies [FixSymm](Inputs/FSypp.in) to a copy of the equilibrium database. It retains the symmetries compatible with the $y$ field and removes time reversal. Keep both `SAVE/` and `FS_TDSHF/SAVE/`. They can contain different numbers of irreducible k points while representing the same 64 full-zone points.

### 4.2 Obtain a real-time reference

```bash
sbatch TDSHF.job
```

[COL.in](Inputs/COL.in) builds the Hartree and screened-exchange kernel in `FS_TDSHF/COL/`. [YNL.in](Inputs/YNL.in) uses that kernel to propagate the electronic response at 203 pump energies in `FS_TDSHF/NL/`.

[FLQ_RT.py](scripts/FLQ_RT.py) fits harmonics −4 through +4 over the last complete period of each polarization trace. It writes the real part, imaginary part and magnitude of the second-harmonic response to `LOG/RT.csv`. This gives an independent way to extract the signal for comparison with the Floquet analysis.

### 4.3 Sample the driven orbitals

```bash
sbatch FrqArr.job
```

The array runs 64 selected pump energies, up to eight at once. **The number of pumps and the number of k points happen to coincide.** Each task drives the entire crystal at one frequency.

Follow task 11 through the calculation.

| Step | What to look for |
| --- | --- |
| Select the pump | [CSV/pump.csv](CSV/pump.csv) assigns `FLQ_011` to zero-based real-time index 51. |
| Set the frequency | [FLQ_Input.py](scripts/FLQ_Input.py) uses [FLQ_Pumps.py](scripts/FLQ_Pumps.py) to replace `@PUMP_EV@` in a copy of [Y_FLQ.in](Inputs/Y_FLQ.in). |
| Run the propagation | `FS_TDSHF/FLQ_011/Y_FLQ_011.in` sets the incident energy to 3.012315270936 eV. The second-harmonic photon has energy 6.024630541872 eV. |
| Inspect the data | The record directory contains `ndb.Nonlinear` and its fragments, `ndb.RT_V_bands`, `ndb.RT_V_bands_K_section` and `ndb.Overlap`. |

The real-time energy grid is $E_j=0.5+10j/203$ eV for $j=0,\ldots,202$. Array indices select a nonuniform subset of this grid. Use the CSV mapping when comparing the two calculations.

### 4.4 Project the response onto excitons

Wait for **all 64 tasks** to finish successfully before submitting the analysis job.

```bash
sbatch ExcANL.job
```

[FLQ_Scan.py](scripts/FLQ_Scan.py) reads each record, reconstructs its Floquet modes and writes the complex response to `LOG/spectrum.npz`. The CSV files preserve the real and imaginary parts as well as magnitudes. Keep the generated inputs, the template and the pump table together so the analysis can verify which field produced each record.

### 4.5 Plot the results

```bash
sbatch Plots.job
```

The three figures appear in the working directory. To redraw them on a laptop, copy `Plots/` and `LOG/spectrum.npz` under one directory, with `LOG/RT.csv` for the optional real-time overlay. Run these commands from that directory.

```bash
python3 Plots/plot_chi.py
python3 Plots/plot_X.py
python3 Plots/plot_mathcal_X.py
```

## 5. Understand the three observables

**Total response.** The calculation evaluates $P_y$ from Berry phases along strings of neighboring k points. With the Fourier convention in section 1, the reported finite-field response is

$$
\chi^{(2)}_{yyy}=\frac{[P_y]_{+2}}{F_{y,+1}^{\,2}}.
$$

**Exciton coherence.** At each k point, split the occupied orbitals into valence and conduction blocks $C_v$ and $C_c$. When $C_v$ is invertible, the following matrices describe the occupied subspace and its conduction–valence density block.

$$
Z=C_c C_v^{-1},\qquad R=Z(I+Z^\dagger Z)^{-1}.
$$

[FLQ_Basis.py](scripts/FLQ_Basis.py) aligns the equilibrium and driven Bloch bases. Stack the entries of $R$ over the full mesh into a vector $r$ and let the columns of $A$ be the retained exciton vectors in that same basis. The code projects onto their dual using $N_k=64$.

$$
x(t)=(A^\dagger A)^{-1} A^\dagger \frac{r(t)}{\sqrt{N_k}},
\qquad X_\lambda^{(\pm2)}=[x_\lambda]_{\pm2}.
$$

These complex amplitudes measure coherence. Their phases depend on the exciton basis. For a nearly degenerate group $G$, the plots show the norm $\big(\sum_{\lambda\in G}|X_\lambda^{(\pm2)}|^2\big)^{1/2}$, which is insensitive to unitary rotations within that group.

**Optical contribution.** [FLQ_SHG.py](scripts/FLQ_SHG.py) uses the Berry polarization to assign a complex contribution $\mathcal X_\lambda^{(2)}$ to each retained state. The interband part uses the linear polarization functional on $R$. The intraband part includes the correction from $Z-R$ and higher orders of the Berry expansion. The code keeps the lowest 24 states and completes the last group within a 1 meV energy span. The residual `Rest` accounts for the part outside the retained basis.

$$
\chi^{(2)}_{yyy}=\sum_{\lambda\ \mathrm{retained}}\mathcal X_\lambda^{(2)}
                     +\mathcal X_{\mathrm{Rest}}^{(2)}.
$$

Add the **complex** optical contributions before taking a magnitude. Two excitons can each have a large response and nearly cancel if their phases differ by $\pi$.

## 6. Read the spectra

Start at the **incident** energy 3.012315 eV on all three plots. This is the same task 11 used above. The doubled energy is useful for comparing with exciton energies, but the horizontal axes show the pump energy.

| Figure | What to inspect | Numerical data in `LOG/` |
| --- | --- | --- |
| `chi.png` · [script](Plots/plot_chi.py) | Compare the real-time curve with the Floquet points. Look for cancellation between the interband and intraband amplitudes. | `RT.csv` and `chi.csv` |
| `X.png` · [script](Plots/plot_X.py) | Read the +2 and −2 coherence norms for each group of excitons. The panels share a logarithmic scale. | `X.csv` and `spectrum.npz` |
| `mathcal_X.png` · [script](Plots/plot_mathcal_X.py) | Compare the four groups with the largest peak magnitude in each channel and the dashed residual. Other retained groups still enter the total. | `mathcal_X.csv` and `multiplets.csv` |

**Try it.** Which group has the largest coherence at this pump? Does it also have the largest optical contribution? Run the following from the directory containing `LOG/`.

```python
import numpy as np

d = np.load("LOG/spectrum.npz", allow_pickle=False)
i = np.flatnonzero(d["record"] == "FLQ_011").item()
groups = d["group_labels"]
coherence = d["X_plus_norm"][i]
optical = d["group_total"][i]
rest = d["total"][i, -1]
chi = d["chi_total"][i]

print("Pump (eV)", d["pump_eV"][i])
print("Largest +2 coherence", groups[coherence.argmax()])
print("Largest optical magnitude", groups[np.abs(optical).argmax()])
print("Complex response", chi)
print("Sum of magnitudes", np.abs(optical).sum() + abs(rest))
print("Magnitude of the sum", abs(chi))

np.testing.assert_allclose(optical.sum() + rest, chi, rtol=1e-9, atol=1e-12)
np.testing.assert_allclose(d["chi_inter"] + d["chi_intra"], d["chi_total"])
```

A large difference between the last two printed values signals cancellation. A bright region in the coherence map alone cannot establish which group dominates the emitted response. Change `FLQ_011` to a neighboring record and see whether the ranking changes.

## 7. Check the calculation

[FLQ_Export.py](scripts/FLQ_Export.py) writes one row per pump to `LOG/checks.csv`. Inspect the diagnostics before assigning a peak.

| Diagnostic | What it tests |
| --- | --- |
| `period_error` and `orbitals_error` | The one-period map and the replay of the eleven saved orbital samples. Each tolerance is $10^{-6}$. |
| `max_edge_weight` | Weight near Fourier indices ±4. Appreciable weight at the edges motivates a larger Fourier basis and more native samples. |
| `trace_error` | The reconstructed change in Berry polarization against the native $y$ trace. The tolerance is 0.002. |
| `closure`, `truncation` and `sampling` | The projected optical sum, the Berry expansion against the direct phase, and the 48 versus 96 sample estimates. Each tolerance is 0.001. |

To inspect a converted `SAVE/`, run `python3 scripts/FLQ_Check.py`. To repeat the numerical analysis from completed databases, run `python3 scripts/FLQ_RT.py` followed by `python3 scripts/FLQ_Scan.py`. These commands use the saved wavefunctions and do not launch new propagation jobs.

### Limits of the example

- The response is in **supercell atomic units**. Its normalization includes the vacuum height. A two-dimensional sheet susceptibility requires a separate conversion.
- The 3.64670676 eV scissor is a model parameter. Converge the mesh, band windows and screening before assigning experimental peak energies. [CSV/hBN.csv](CSV/hBN.csv) lists the high-symmetry path for reference.
- The calculation uses one field strength. As in section 1, repeat at weaker fields and check that the second harmonic scales quadratically before interpreting the ratio as a perturbative susceptibility.

## License

Copyright © 2026 Ashwin Pillai, Claudio Attaccalite, Myrta Grüning and Ignazio M. Alliati.

This project is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). External software and pseudopotentials retain their respective licenses.
