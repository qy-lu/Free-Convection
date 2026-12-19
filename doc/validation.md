# Validation of the legacy Stokes solver

For the candle and rotor see [CandleFlow](../README.md).

## A 300-step run

We ran 300 time steps of the bottom-heated case on a 96 × 48 × 48 grid at $Ra = 10^6$ on one RTX 5070 Ti.
The data are in `results/validation/`.

![Temperature at z = 0 and the evolution of heat flux and speed](figures/validation.png)

| Quantity | Value |
|---|---:|
| Physical time after 300 steps | 131 |
| Nusselt number at the end | 15.2 |
| Momentum residual and divergence | below 10⁻⁸ in every solve |
| Diffusive flux through the insulating walls | 0 |
| Failed Stokes solves | 0 of 300 |

The Nusselt number is the mean conductive flux through the top and bottom plates divided by the conductive flux
$\kappa\Delta T/H$. It starts high because the plate temperatures are imposed on a smooth initial field, then
stays between 15 and 17. The flow is still evolving after 300 steps, so this is not a steady-state value.
The Nu ≈ 16.3 in the [tolerance study](tolerance.md) comes from a different run with the single-device solver.

## Verification against the project benchmarks

The project description asks for two checks against known answers. Both scripts run on one rank and use a
thin box (6 cells in z, free slip on the z faces), so the flow is two-dimensional.

### Rayleigh–Taylor growth rate

A light layer (T = +ΔT/2) lies under a heavy one (T = −ΔT/2), each of thickness h = l_y/2, with the interface
$y = A \cos(2\pi x/\lambda)$, $A = 10^{-3} l_y$ and $\lambda = l_x$. Since A is smaller than a cell, the cells cut by
the interface get the volume fraction f below it, T = ΔT(f − 1/2). After the first Stokes solve the growth rate
$s = \max|v_y|/A$ is compared with linear theory for two layers between free-slip walls,

$$
s = \frac{\rho_0 g \alpha \Delta T h}{4\eta} \, \frac{\tanh(kh) - kh \, \mathrm{sech}^2(kh)}{kh}, \qquad k = \frac{2\pi}{\lambda}.
$$

![Growth rate against kh, and the error against resolution](figures/verification_rayleigh_taylor.png)

The growth rates follow the dispersion curve from kh = 0.25 to 8. The error halves with every doubling of the
resolution; at h/Δy = 64 it is between 0.5 % (near the fastest mode) and 4.5 % (shortest wave, 50 cells per wavelength).

### Blankenbach et al. (1989), case 1a

Square box, free slip everywhere, Ra = 10⁴, started from the conductive profile plus a small single-roll
perturbation and run to t = 0.3 l_y²/κ, where Nu and v_rms no longer change.

![Nu and v_rms against time, and the error against resolution](figures/verification_blankenbach.png)

| Grid | Nu (benchmark 4.8844) | v_rms l_y/κ (benchmark 42.865) |
|---|---:|---:|
| 32² | 4.614 (−5.5 %) | 39.44 (−8.0 %) |
| 48² | 4.785 (−2.0 %) | 40.47 (−5.6 %) |
| 64² | 4.848 (−0.75 %) | 41.03 (−4.3 %) |

Both quantities approach the benchmark values. The temperatures ±ΔT/2 are imposed on the first and last cell
centres rather than on the walls, which leaves a first-order error, most visible in v_rms.
The 32² run used an RTX 3090, the 48² and 64² runs one GH200 each on Daint.

### Onset of convection

Not part of the assignment: in a 2:1 box with free slip everywhere, the conductive profile plus the single-roll perturbation of the Blankenbach initial condition (amplitude $10^{-3}$) is run for $0.08\,l_y^2/\kappa$ at several Rayleigh numbers, the growth rate $\sigma$ is the slope of $\log v_{rms}$ over the second half of each run, and $\mathrm{Ra}_c$ is where $\sigma$ changes sign, interpolated linearly between neighbouring runs. Linear stability theory for free-slip plates gives $\mathrm{Ra}_c = (k^2+\pi^2)^3/k^2$ (Rayleigh 1916; Christensen 2006, Lecture 3), i.e. $125\pi^4/16 \approx 761.0$ for the roll at $k = \pi/2$ that fills this box.

![Growth rate against Ra and error of the measured onset against resolution](figures/verification_onset.png)

| Cells over the height | $\mathrm{Ra}_c$ | Error |
|---:|---:|---:|
| 32 | 863.2 | +13.4 % |
| 48 | 826.0 | +8.5 % |
| 64 | 808.6 | +6.3 % |
| 96 | 792.0 | +4.1 % |

Each resolution ran on one GH200 on Daint in 4 to 10 minutes.

The original kernel checks remain in [test/runtests.jl](../test/runtests.jl).

## Reproduce

```bash
USE_GPU=true NT=300 julia --project=. examples/validation.jl
python scripts/plotting/plot_validation.py --data out/validation
```

Without `--data`, the plotting script uses the archived run in `results/validation/`.

The two verifications (each run writes to `out/verification/`, the archived data are in `results/verification/`):

```bash
USE_GPU=true julia --project=. examples/verify_rayleigh_taylor.jl     # NY=32, 64, 128 for the three resolutions
USE_GPU=true julia --project=. examples/verify_blankenbach.jl         # NYS=32,48,64
USE_GPU=true julia --project=. examples/verify_onset.jl              # NY=32, 48, 64, 96
FIGURES_DIR=doc/figures julia --project=. scripts/plotting/plot_verification.jl
```
