# The scene editor (or python -m candle run) prepares a self-contained job.
# julia --project=. examples/run_candle.jl JOB [--resume] [--until seconds] [--cpu]
ENV["CANDLE_DEVICE"] = "--cpu" in ARGS ? "cpu" : "cuda"
include(joinpath(@__DIR__, "..", "src", "candle", "CandleFlow.jl"))
using .CandleFlow
using FileWatching.Pidfile

isempty(ARGS) && error("Expected a prepared job directory")
option = findfirst(==("--until"), ARGS)
until = isnothing(option) ? nothing : parse(Float64,ARGS[option+1])
device = "--cpu" in ARGS ? CandleFlow.CPU() : CandleFlow.GPU()
dir = abspath(ARGS[1])
lockpath = joinpath(dir,"solver.pid")
pid, host, _ = Pidfile.parse_pidfile(lockpath)
# Reject a second live writer, even if the first Julia process is compiling
# and has not had a chance to refresh its timer. Reclaim dead local locks.
stale = Pidfile.isvalidpid(host,pid) ? 0.0 : 1.0
mkpidlock(lockpath; wait=false, stale_age=stale, refresh=4) do
    CandleFlow.run_case(device,dir; resume="--resume" in ARGS, until)
end
