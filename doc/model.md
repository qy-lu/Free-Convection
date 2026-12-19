# Legacy Stokes model and numerical method

For the candle and rotor see [CandleFlow](../README.md).

## Equations

A fluid with constant viscosity fills a 20 × 10 × 10 m box, with gravity along $-y$. We use the Boussinesq
approximation at infinite Prandtl number, so the velocity $\mathbf V$ and pressure $P$ follow instantaneously
from the current temperature anomaly $T$:

$$
\nabla\cdot\boldsymbol{\tau} - \nabla P + \rho g\alpha T\,\mathbf{e}_y = 0,
\qquad \nabla\cdot\mathbf V = 0,
\qquad \boldsymbol{\tau}=\eta\left(\nabla\mathbf V + (\nabla\mathbf V)^T\right),
$$

$$
\partial_t T + \nabla\cdot(T\mathbf V) = \kappa\nabla^2 T + H.
$$

In model units $\Delta T$, $\eta$ and $\rho g\alpha$ are 1, and $Ra=\rho g\alpha\Delta T L_y^3/(\eta\kappa)=10^6$
gives $\kappa=10^{-3}$. All walls are free-slip, the side walls are insulating and the top is held at $-\Delta T/2$.
The bottom depends on the heating mode:

| Mode | Bottom | Volumetric heating |
|---|---|---|
| `bottom` | $+\Delta T/2$ | none |
| `internal` | insulating | $H=H^*\kappa\Delta T/L_y^2$ |
| `mixed` | $+\Delta T/2$ | as `internal` |

The initial perturbation is a sum of 64 seeded plane waves evaluated in global coordinates, so it does not
depend on the number of MPI processes. For internal heating it is added to the conductive profile.

## Internal heating

The Earth's mantle is to a large part heated from within, by the decay of uranium, thorium and potassium and by the slow cooling of the planet, while only a smaller part of the heat enters from the core, which is why the `internal` and `mixed` modes add a uniform heat source

$$
H = H^\star\,\frac{\kappa\,\Delta T}{l_y^2},
$$

where $\kappa\Delta T/l_y^2$ is the rate at which conduction changes temperatures by $\Delta T$ across the box, so the dimensionless $H^\star$ compares the heat produced inside with the heat conduction can carry away. With an insulating bottom the run starts from the conductive steady state, which follows from the heat equation with $\partial T/\partial t = 0$ and no $x$ and $z$ dependence, since the bottom is insulating and the heating is uniform,

$$
\kappa\,\frac{d^2 T}{d y'^2} = -H,
$$

and integrating twice with $\partial T/\partial y' = 0$ at the insulating bottom $y' = 0$ and $T = -\Delta T/2$ at the cold top $y' = l_y$ gives the parabola

$$
T_\mathrm{cond}(y') = -\frac{\Delta T}{2} + \frac{H}{2\kappa}\left(l_y^2 - y'^2\right), \qquad y' = y + l_y/2 \in [0, l_y],
$$

hottest at the bottom with a top–bottom difference of $H^\star\Delta T/2$. Without a hot bottom plate there is no imposed temperature difference driving the flow, so the governing parameter is the internal-heating Rayleigh number

$$
\mathrm{Ra}_H = \frac{\rho_0 g\alpha\, H\, l_y^5}{\eta\,\kappa^2} = H^\star\,\mathrm{Ra},
$$

which is $2\cdot10^6$ for the internal run with $H^\star = 2$ and $1.5\cdot10^7$ for the mixed run with $H^\star = 15$. The flow then changes character and is driven by cold downwellings falling off the top boundary layer instead of hot plumes rising from below, as found in 3D simulations at infinite Prandtl number with a fixed-temperature top and an insulating bottom by Parmentier et al. (1994) for Rayleigh numbers of $3\cdot10^6$ to $3\cdot10^7$. The classic theory for internally heated layers is Roberts (1967), and Schubert, Turcotte and Olson (2001) and Goluskin (2016) give overviews.

- Roberts, P. H. (1967). Convection in horizontal layers with internal heat generation. Theory. *J. Fluid Mech.* 30, 33–49. [doi:10.1017/S0022112067001284](https://doi.org/10.1017/S0022112067001284)
- Parmentier, E. M., Sotin, C. and Travis, B. J. (1994). Turbulent 3-D thermal convection in an infinite Prandtl number, volumetrically heated fluid. *Geophys. J. Int.* 116, 241–251. [doi:10.1111/j.1365-246X.1994.tb01795.x](https://doi.org/10.1111/j.1365-246X.1994.tb01795.x)
- Schubert, G., Turcotte, D. L. and Olson, P. (2001). *Mantle Convection in the Earth and Planets.* Cambridge University Press. [doi:10.1017/CBO9780511612879](https://doi.org/10.1017/CBO9780511612879)
- Goluskin, D. (2016). *Internally Heated Convection and Rayleigh–Bénard Convection.* Springer. [doi:10.1007/978-3-319-23941-5](https://doi.org/10.1007/978-3-319-23941-5)

## One time step

Pressure and temperature live at cell centres and each velocity component on the faces normal to its axis.

1. **Stokes solve at fixed temperature.** Accelerated pseudo-transient iterations with a diagonal (Gershgorin)
   preconditioner and a damping factor that is updated every ten iterations. The incompressibility constraint is
   enforced with Powell–Hestenes pressure corrections, $P=P^0-8\eta\,\nabla\cdot\mathbf V$. The solve stops when
   the momentum residual and the divergence are both below $10^{-8}$.
2. **Halo exchange.** With communication hiding, the outer slabs are updated first and the velocity halos are
   exchanged while the interior is computed.
3. **Heat transport.** First-order upwind advection, a temperature halo exchange, then explicit diffusion and the
   heat source. The time step is

$$
\Delta t = \min\left(
\frac{0.9}{\max |V_x|/\Delta x + \max |V_y|/\Delta y + \max |V_z|/\Delta z},
\frac{\min(\Delta x,\Delta y,\Delta z)^2}{6.1\kappa}
\right).
$$

The inner iteration uses four fused kernels (stress, residual, search direction and velocity update, velocity
boundary conditions) in [src/kernels_3d.jl](../src/kernels_3d.jl).

## Solver versions

| File | Purpose |
|---|---|
| `src/solver_xpu.jl` | single device; used for the grid sweep, kernel fusion and tolerance study |
| `src/solver_mpi_baseline.jl` | first MPI version; used for the baseline weak scaling |
| `src/solver_mpi.jl` | final solver: smooth initial field, communication hiding, heating modes |

All three share the kernels in `src/kernels_3d.jl`.
