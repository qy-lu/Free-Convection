import CUDA

device(::GPU, a) = CUDA.CuArray(a)
device_name(::GPU) = CUDA.name(CUDA.device())
sync(::GPU) = CUDA.synchronize()

@inline function accumulate!(a::CUDA.CuDeviceArray, i, v)
    CUDA.atomic_add!(pointer(a, i), v)
    return
end

function kernel3(f::F, n, args...) where F
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    j = (CUDA.blockIdx().y - Int32(1)) * CUDA.blockDim().y + CUDA.threadIdx().y
    k = (CUDA.blockIdx().z - Int32(1)) * CUDA.blockDim().z + CUDA.threadIdx().z
    if i <= n[1] && j <= n[2] && k <= n[3]
        # Keep argument tuples in registers. An out-of-line call here can
        # spill hundreds of bytes of arguments to local memory per thread.
        @inline f(i, j, k, args...)
    end
    return
end

function bottom_kernel!(p, b, n, faces)
    i, j, k = CUDA.threadIdx().x, CUDA.threadIdx().y, CUDA.threadIdx().z
    l = lin(i,j,k,n)
    a = CUDA.CuStaticSharedArray(Float32,512)
    tmp = CUDA.CuStaticSharedArray(Float32,512)
    @inbounds a[l] = p[l]
    for _ in 1:8
        CUDA.sync_threads()
        @inline smooth!(i,j,k,tmp,b,a,n,faces)
        CUDA.sync_threads()
        @inline smooth!(i,j,k,a,b,tmp,n,faces)
    end
    @inbounds p[l] = a[l]
    return
end

function coarse_solve!(dev::GPU, level, faces)
    (; n, b, p) = level
    if prod(n) <= 512 && n[3] <= 64
        CUDA.@cuda threads=n blocks=1 bottom_kernel!(p,b,n,faces)
    else
        coarse_sweeps!(dev,level,faces)
    end
    return
end

function kernel1(f::F, n, args...) where F
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= n
        @inline f(i, args...)
    end
    return
end

function launch3!(::GPU, f::F, n, args::Vararg{Any,N}) where {F,N}
    threads = n[1] >= 32 ? (32, 4, 2) : (8, 8, 2)
    blocks = cld.(n, threads)
    CUDA.@cuda threads=threads blocks=blocks kernel3(f, n, args...)
    return
end

function launch1!(::GPU, f::F, n, args::Vararg{Any,N}) where {F,N}
    threads = n == 1 ? 1 : 256
    CUDA.@cuda threads=threads blocks=cld(n,threads) kernel1(f, Int32(n), args...)
    return
end

function record(dev::GPU, f::F) where F
    if get(ENV, "CANDLE_GRAPHS", "1") == "0"
        return f
    end
    # Called after a real step. All scratch arrays already exist and dt, time,
    # source schedules and rotor angle are read from device memory.
    sync(dev)
    exec = CUDA.instantiate(CUDA.capture(f))
    return () -> CUDA.launch(exec)
end
