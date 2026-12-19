# Archived Stokes solver data

For the candle and rotor see [CandleFlow](../README.md).

| Folder | Content | Plot script in `scripts/plotting/` |
|---|---|---|
| `scaling/` | single-GPU grid sweep, RTX 5070 Ti and GH200 | `plot_scaling.jl` |
| `fusion/` | GH200, Stokes iteration before and after kernel fusion | `plot_fusion.jl` |
| `weak_scaling/` | GH200 on Daint, 256³ per GPU, 1–16 GPUs | `plot_weak_scaling.jl` |
| `tolerance/` | GH200, 64³, 300 steps per solver setting | `plot_tolerance.jl` |
| `validation/` | 300-step run: time history, summary and final temperature field | `plot_validation.py` |
| `verification/` | Rayleigh–Taylor growth rates (3 resolutions), Blankenbach case 1a (32², 48², 64²) and onset of convection (4 resolutions) | `plot_verification.jl` |
| `plumes/` | 1200-step run (RTX 5070 Ti, 13 min) used for the README figure | `plot_plumes.py` |

The performance data were measured before the final solver fixes, see [doc/performance.md](../doc/performance.md).
In the fusion CSV the launch count for the unfused version was hard-coded and is one too low.

## Rebuilding the figures

No GPU is needed. The Julia script writes the performance figures to `out/figures/`
(set `FIGURES_DIR=doc/figures` to overwrite the tracked ones).

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. scripts/plotting/plot_all.jl
python scripts/plotting/plot_validation.py
python scripts/plotting/plot_plumes.py results/plumes/temperature.vti doc/figures/plumes.png
```

The Python scripts need `numpy`, `matplotlib` and `pyvista`.

## Repeating the measurements

New measurements are written to `out/benchmarks/`. With the current solver the iteration counts and timings may
differ slightly from the archived data.

```sh
# single device
USE_GPU=true MACHINE=gh200 SIZES=32,64,96,128,192,256,384 NT=2 julia --project=. benchmark/benchmark_scaling.jl
USE_GPU=true MACHINE=gh200 SIZES=128,256 julia --project=. benchmark/benchmark_fusion.jl
# tolerance study: run the Float64 reference first
USE_GPU=true PRECISION=Float64 N=64 NT=300 julia --project=. benchmark/tolerance_study.jl
USE_GPU=true PRECISION=Float32 N=64 NT=300 julia --project=. benchmark/tolerance_study.jl
# weak scaling on Daint (submits 1-16 GPU jobs)
SOLVER=mpi LOCAL_N=256 NT=0 bash scripts/slurm/submit_weak_scaling.sh
SOLVER=smooth HIDE_COMM=false LOCAL_N=256 NT=0 bash scripts/slurm/submit_weak_scaling.sh
SOLVER=smooth HIDE_COMM=true LOCAL_N=256 NT=0 bash scripts/slurm/submit_weak_scaling.sh
RESULTS_DIR=out/benchmarks julia --project=. scripts/plotting/plot_weak_scaling.jl
```

The 1200-step run was made with `USE_GPU=true NT=1200 julia --project=. examples/validation.jl`, which writes to `out/validation/`.
