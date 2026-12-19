# Legacy Stokes solver tolerance and precision

This study measures the accuracy lost by stopping the Stokes iterations earlier or by storing the fields in
Float32. We ran the single-device solver ([benchmark/tolerance_study.jl](../benchmark/tolerance_study.jl)) on a 64³ grid
on one GH200 for 300 time steps, from the same initial field, and compared each run with the Float64 reference at
εtol = 10⁻⁸. The measurements predate the final solver fixes (see [performance.md](performance.md)).

The fields are compared after the same number of time steps. Because each run adapts its time step, the
physical times differ slightly, and this drift is included in the differences below. The reference run ends at
Nu ≈ 16.3.

| precision | εtol | iterations / step | wall time [s] | speed-up | ‖T−T_ref‖/‖T_ref‖ | ΔVrms (rel.) | ΔNu (rel.) |
|---|---|---|---|---|---|---|---|
| Float64 | 1e-8 | 3984 | 126 | 1.0× | reference | | |
| Float64 | 1e-7 | 2643 | 82 | 1.5× | 1.8e-5 | 2.3e-7 | 9.6e-7 |
| Float64 | 1e-6 | 1674 | 52 | 2.4× | 1.8e-4 | 2.7e-6 | 7.1e-6 |
| Float64 | 1e-5 | 890 | 27 | 4.6× | 1.3e-3 | 2.4e-4 | 9.1e-5 |
| Float64 | 1e-4 | 438 | 13 | 9.5× | 1.1e-2 | 2.7e-3 | 1.4e-3 |
| Float32 | 1e-4 | 577 | 17 | 7.3× | 1.1e-2 | 2.7e-3 | 1.5e-3 |
| Float32 | 1e-5 | 4240 | 125 | 1.0× | 6.2e-4 | 3.5e-5 | 9.6e-6 |
| Float32 | 1e-6 | 8714 | 257 | 0.5× | 2.5e-4 | 1.2e-5 | 2.5e-5 |

![Sensitivity to solver settings at equal numbers of temperature updates](figures/tolerance_error.png)

![Wall time between samples and final temperature difference against total loop time](figures/tolerance_cost.png)

In Float64, each decade of tolerance changes the temperature difference by about one decade. At 10⁻⁶ the run is
2.4× faster with a relative temperature difference of 2 × 10⁻⁴, which is a reasonable choice for exploratory runs
on this grid. Float32 does not help: the time per iteration is about the same (~100 µs), and below 10⁻⁴ it needs
many more iterations to converge, probably because of round-off. A grid refinement study at a common physical time
would be needed to compare these solver errors with the discretisation error.
