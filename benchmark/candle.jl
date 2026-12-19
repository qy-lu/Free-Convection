# Profile one prepared case, without touching its saved state or frames.
# julia --project=. benchmark/candle.jl JOB [steps]
ENV["CANDLE_DEVICE"] = "cuda"
include(joinpath(@__DIR__, "..", "src", "candle", "CandleFlow.jl"))
const C = CandleFlow
import CUDA
using Printf, Statistics

function time_group(f, name, count; steps_per_launch=1)
    f()
    CUDA.synchronize()
    graph = CUDA.instantiate(CUDA.capture(f))
    samples = map(1:5) do _
        CUDA.synchronize()
        t = time_ns()
        for _ in 1:count
            CUDA.launch(graph)
        end
        CUDA.synchronize()
        (time_ns()-t)*1e-6 / (count*steps_per_launch)
    end
    @printf("%-22s %.5f ms\n",name,median(samples))
    return median(samples)
end

function benchmark(dir, steps)
    dev = C.GPU()
    sim, _ = C.load_case(dev,dir)
    (; grid, air, rotor, U, B, state, markers, levels) = sim
    println(C.device_name(dev), "  ", grid.n, " cells, ",size(markers,1)," markers")
    # Use a timestep that remains safe over the short timing window.
    s = Array(state)
    s[C.DT] = min(s[C.DT],0.2*grid.h,C.stable_dt(dev,sim))
    copyto!(state,s)
    C.step!(dev,sim)
    other = C.swap_temperature(sim)
    exec = CUDA.instantiate(CUDA.capture(() -> C.step_pair!(dev,sim,other)))
    for _ in 1:150
        CUDA.launch(exec)
    end
    C.sync(dev)
    total = time_group("complete graph",cld(steps,2); steps_per_launch=2) do
        C.step_pair!(dev,sim,other)
    end
    @printf("Throughput             %.1f M cells/s\n",prod(grid.n)/total/1000)
    samples = map(1:3) do _
        C.sync(dev)
        start = time_ns()
        for _ in 1:cld(steps,2)
            C.step_pair!(dev,sim,other)
        end
        C.sync(dev)
        (time_ns()-start)*1e-6 / (2*cld(steps,2))
    end
    @printf("ordinary launches      %.5f ms\n",median(samples))
    time_group("advection + diffusion",steps) do
        C.launch1!(dev,C.fill_ghosts!,C.face_count(grid.n),U,grid)
        C.launch3!(dev,C.predict_cell!,grid.n,B,U,grid,air,state)
    end
    time_group("pressure correction",steps) do
        C.project!(dev,sim)
    end
    if !isempty(markers)
        time_group("immersed surfaces",steps) do
            C.launch1!(dev,C.force_marker!,size(markers,1),B,U,state,markers,rotor,grid,air.rho)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    benchmark(ARGS[1], length(ARGS)>1 ? parse(Int,ARGS[2]) : 300)
end
