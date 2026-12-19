module CandleFlow

using TOML, SHA, Printf, CRC32c

# Coordinates are right handed, +z up. All quantities below are in SI.
const Dims = NTuple{3,Int32}
const OPEN = Int32(0)
const WALL = Int32(1)
const SLIP = Int32(2)
const INLET = Int32(3)

struct Face
    kind::Int32
    speed::Float32            # inward speed for an inlet
    temperature::Float32      # anomaly in K, NaN for insulating walls
end

struct Grid
    n::Dims
    h::Float32
    faces::NTuple{6,Face}     # -x, +x, -y, +y, -z, +z
end

struct Air
    nu::Float32
    alpha::Float32
    ambient::Float32          # K
    rho::Float32
    cp::Float32
    gravity::Float32
end

struct Rotor
    pivot::NTuple{3,Float32}
    inertia::Float64
    dry::Float64
    viscous::Float64
    drag::Float64
    grip::Float32             # surface impedance divided by density (m/s)
    locked::Bool
end

# Scalar integrator state is small and stays in Float64, even on the GPU.
const TIME, DT, ANGLE, OMEGA, IMPULSE, TOTAL_IMPULSE, PRESSURE_SCALE, COSINE, SINE = 1:9

struct CPU end
struct GPU end
device(::CPU, a) = a
device_name(::CPU) = "CPU"
sync(::CPU) = nothing
@inline function accumulate!(a::Array, i, v)
    @inbounds a[i] += v
    return
end

# The same cell and marker kernels run serially for reference checks.
function launch3!(::CPU, f::F, n, args::Vararg{Any,N}) where {F,N}
    for k in Int32(1):n[3], j in Int32(1):n[2], i in Int32(1):n[1]
        f(i, j, k, args...)
    end
end
function launch1!(::CPU, f::F, n, args::Vararg{Any,N}) where {F,N}
    for i in Int32(1):Int32(n)
        f(i, args...)
    end
end

@inline function strides3(n)
    sx = n[1] + Int32(4)
    return sx, sx * (n[2] + Int32(4))
end

# Two ghost layers support reconstruction at either face of a cell.
@inline function index3(i, j, k, sx, sz)
    return i + Int32(2) + (j + Int32(1)) * sx + (k + Int32(1)) * sz
end

include("transport.jl")
include("projection.jl")
include("surfaces.jl")
include("integrator.jl")
include("files.jl")

# Loading the CPU solver requires only the Julia standard library.
if get(ENV, "CANDLE_DEVICE", "cpu") == "cuda"
    include("cuda.jl")
end

end
