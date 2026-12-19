# Legacy Stokes solver GPU performance

All measurements use Float64 and were taken in early December 2026, before the final fixes to the time step,
the insulating boundaries and the damping update. The raw data are in `results/`.

We report the effective memory throughput $T_\mathrm{eff} = A_\mathrm{eff}/t_\mathrm{it}$ of one Stokes iteration,
where $A_\mathrm{eff} \approx 14 \times 8 n^3$ bytes counts each velocity and search-direction array twice and
`P0` and `T` once, following the course convention.

## Single GPU

Cubic grids on an RTX 5070 Ti (16 GB) and a GH200 (120 GB, Alps/Daint), Stokes tolerance 10⁻⁸.
`t_it` is the minimum BenchmarkTools time of one iteration; "total" is the wall time of two physical steps.

| n | iter / step | t_it 5070 Ti [s] | t_it GH200 [s] | T_eff 5070 Ti [GB/s] | T_eff GH200 [GB/s] | total 5070 Ti [s] | total GH200 [s] |
|---|---|---|---|---|---|---|---|
| 32 | 3216 | 4.9e-5 | 4.8e-5 | 71 | 73 | 0.70 | 0.52 |
| 64 | 5568 | 9.6e-5 | 6.7e-5 | 298 | 430 | 1.7 | 1.1 |
| 96 | 7440 | 3.3e-4 | 1.4e-4 | 299 | 689 | 6.3 | 2.7 |
| 128 | 8896 | 7.8e-4 | 2.8e-4 | 299 | 842 | 17 | 5.8 |
| 192 | 11520 | 2.6e-3 | 8.7e-4 | 307 | 905 | 71 | 23 |
| 256 | 14464 | 6.1e-3 | 2.0e-3 | 304 | 933 | 208 | 65 |
| 384 | 19392 | – | 6.7e-3 | – | 947 | – | 287 |

![Effective throughput for two GPUs across grid sizes](figures/scaling_T_eff.png)

![Time per inner iteration and for two physical time steps](figures/scaling_time.png)

Throughput levels off near 300 GB/s on the RTX 5070 Ti and 950 GB/s on the GH200. At 256³ the GH200 is about
three times faster.

For comparison, a 3D memory-copy kernel (`memcopy_kp_3d!`, 512³, block size 32 × 4 × 4) reaches
$T_\mathrm{peak} = 2897$ GB/s on one GH200 on Daint, measured in homework 5 of the course. At 256³ the solver's
$T_\mathrm{eff} = 933$–$957$ GB/s is therefore about 33 % of $T_\mathrm{peak}$. This fraction is low because $A_\mathrm{eff}$
only counts the minimal traffic of 14 values per cell: the fused kernels read and write about 38 values per cell and
iteration (see the fusion section below), so the real traffic is about $38/14 \approx 2.7$ times larger, roughly
2.6 TB/s or 90 % of $T_\mathrm{peak}$. The iteration is close to the memory limit, and a higher $T_\mathrm{eff}$ would
need fewer stored intermediate arrays, e.g. computing the stresses in registers instead of storing them.

## Kernel fusion

We compared the iteration before and after fusion on the GH200
([benchmark/benchmark_fusion.jl](../benchmark/benchmark_fusion.jl)). Before fusion it used six kernels and
twelve boundary broadcasts and stored the strain rates and preconditioned residuals in separate arrays. The fused
version computes strain rates inside the stress kernel and updates velocity together with the search direction,
in four kernels.

| n | t_it before [s] | t_it after [s] | speed-up | T_eff before [GB/s] | T_eff after [GB/s] |
|---|---|---|---|---|---|
| 128 | 4.2e-4 | 2.8e-4 | 1.53× | 550 | 842 |
| 256 | 2.7e-3 | 2.0e-3 | 1.40× | 685 | 956 |

![Fusion speed-up and effective throughput on the GH200](figures/fusion.png)

Counting array reads and writes per kernel gives about 60 n³ values per iteration before fusion and 38 n³ after,
a ratio of 1.6, close to the measured speed-up.

## Weak scaling on Daint

Each GH200 holds a local 256³ grid, with one MPI rank per GPU and up to four GPUs per node
([benchmark/weak_scaling_mpi.jl](../benchmark/weak_scaling_mpi.jl)). We time the Stokes iteration including the
velocity halo exchange; global reductions, temperature updates and I/O are not included.
The efficiency is $E(N) = t_\mathrm{it}(1)/t_\mathrm{it}(N)$.

| GPUs | nodes | E baseline | E smooth, no hiding | E smooth, hiding | t_it hiding [ms] |
|---|---|---|---|---|---|
| 1 | 1 | 1.00 | 1.00 | 1.00 | 2.04 |
| 2 | 1 | 0.94 | – | 0.98 | 2.09 |
| 4 | 1 | 0.91 | 0.91 | 0.96 | 2.13 |
| 8 | 2 | 0.85 | 0.86 | 0.97 | 2.11 |
| 16 | 4 | 0.79 | 0.82 | 0.96 | 2.12 |

![Weak scaling with and without communication hiding](figures/weak_scaling_hide_comm.png)

Without overlap the efficiency drops to about 0.8 on 16 GPUs. Hiding the velocity exchange behind the interior
update keeps it at 0.96 and reduces the 16-GPU iteration time from 2.40 to 2.12 ms. Each configuration was timed
once, so differences of one or two percent between the hidden runs are within noise. The 2-GPU run without hiding
is missing from the data.
