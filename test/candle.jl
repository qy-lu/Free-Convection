using Test, TOML, Random

include(joinpath(@__DIR__, "..", "src", "candle", "CandleFlow.jl"))
const C = CandleFlow
const CPU = C.CPU()
const AIR = C.Air(1.54e-5, 2.19e-5, 295.15, 1.196, 1006, 9.81)
const OPEN = C.Face(C.OPEN, 0, 0)
const WALL = C.Face(C.WALL, 0, NaN)
const GRID = C.Grid((16, 16, 24), 0.0025, (OPEN, OPEN, OPEN, OPEN, WALL, OPEN))
const ROTOR = C.Rotor((0, 0, 0.03), 5.5e-6, 1.4e-8, 3e-9, 5e-10, 1.95, false)
const EMPTY = zeros(Float32, 0, 9)
const HEATER = Dict("sigma_m"=>[0.003, 0.003, 0.004],
                    "knots"=>[[0., 2., 0., 0., 0.015], [0.02, 4., 0.002, 0., 0.016]])

# An inclined patch at x > 0. Upward incident flow produces negative z torque.
function patch(; sign=-1, moving=1, skin=0)
    return Float32[0.006 0.001 0 0 sign*0.6 0.8 4e-6 moving skin]
end

function model(dev=CPU; grid=GRID, rotor=ROTOR, markers=EMPTY, heat=false, opts...)
    return C.simulation(dev, grid, AIR, rotor, markers, heat ? [HEATER] : []; opts...)
end

@testset "Cell-centred heat and staggered projection" begin
    sim = model(heat=true)
    source = only(sim.sources)
    @test size(source.weights) == (sum(GRID.n),2)
    for (t,power) in ((0.,2.),(0.01,3.),(0.02,4.),(0.04,4.))
        fill!(sim.U[4],0)
        sim.state[C.TIME] = t-0.0005
        sim.state[C.DT] = 0.001
        C.launch1!(CPU, C.add_heat!, source.count, sim.U[4], sim.state,
                   source.boxes, source.times, source.weights, GRID.n)
        @test sum(sim.U[4]) * AIR.rho * AIR.cp * GRID.h^3 ≈ 0.001power rtol=2e-6
    end

    for faces in (GRID.faces, ntuple(_ -> WALL, 6))
        grid = C.Grid(GRID.n, GRID.h, faces)
        s = model(grid=grid, cycles=4)
        rng = Xoshiro(1024)
        for a in s.B[1:3]
            randn!(rng, a)
        end
        C.launch1!(CPU, C.set_normal!, C.face_count(grid.n), s.B, grid, s.U, s.state)
        for i in 1:3
            copyto!(s.U[i], s.B[i])
        end
        before = C.divergence_rms(CPU, s)
        C.project!(CPU, s)
        @test C.divergence_rms(CPU, s) < 0.025 * before
    end
    inlet = C.Face(C.INLET, 0.125, 18)
    hot = C.Face(C.WALL, 0, 12)
    grid = C.Grid(GRID.n, GRID.h, (inlet, OPEN, WALL, WALL, hot, OPEN))
    s = model(grid=grid)
    C.launch1!(CPU, C.fill_ghosts!, C.face_count(grid.n), s.U, grid)
    sx, sz = C.strides3(grid.n)
    p = C.index3(1, 2, 1, sx, sz)
    @test s.U[1][p-1] == 0.125
    @test s.U[4][p-1] == 18
    @test s.U[4][p-sz] == 24 # Dirichlet average at the wall
    @test s.U[3][p-sz] == 0
end

@testset "Hydrostatic balance when the time step changes" begin
    grid = C.Grid(GRID.n, GRID.h, ntuple(_ -> WALL, 6))
    sim = model(grid=grid, dt_max=0.001)
    fill!(sim.U[4], 75)
    p = reshape(sim.levels[1].p, GRID.n)
    gravity = AIR.gravity * 75 / (AIR.ambient + 75)
    for k in axes(p,3)
        p[:,:,k] .= (k-12.5)*gravity*sim.state[C.DT]
    end
    for dt in (0.0002, 0.0002, 0.0008, 0.00045)
        C.set_timestep!(sim,sim.state,dt)
        C.step!(CPU,sim)
        @test maximum(abs,sim.U[3]) < 1e-7
        @test C.divergence_rms(CPU,sim) < 1e-5
        @test sim.state[C.PRESSURE_SCALE] == 1
    end
end

@testset "Surface drag, impulse, and bearing" begin
    torques = Float64[]
    for dt in (0.0001, 0.0002), side in (-1, 1), moving in (0, 1)
        m = patch(sign=side, moving=moving)
        moving == 0 && (m[1,3] += ROTOR.pivot[3])
        sim = model(markers=m, dt_max=dt, angle=0.37)
        fill!(sim.U[3], 1)
        C.force_marker!(1, sim.B, sim.U, sim.state, m, ROTOR, GRID, AIR.rho)
        mass = Float64(AIR.rho) * GRID.h^3
        expected = AIR.rho * ROTOR.grip * 4e-6 * dt
        @test sum(sim.B[3])*mass ≈ -expected*0.8^2 rtol=3e-6
        if moving == 1
            # Integrate the actual force spread on the grid, not the input.
            sx, sz = C.strides3(GRID.n)
            torque = 0.0
            for k in 1:GRID.n[3], j in 1:GRID.n[2], i in 1:GRID.n[1]
                q = C.index3(i,j,k,sx,sz)
                x, y = (i-8.5)*GRID.h, (j-8.5)*GRID.h
                torque += mass * (x*sim.B[2][q] - y*sim.B[1][q])
            end
            @test sim.state[C.IMPULSE] ≈ -torque rtol=3e-6
            @test sign(sim.state[C.IMPULSE]) == side
            push!(torques, sim.state[C.IMPULSE]/dt)
        else
            @test sim.state[C.IMPULSE] == 0
        end
    end
    @test torques[1:2] ≈ torques[3:4] rtol=1e-6
    @test C.advance_rotor(0., ROTOR.dry*0.0005, 0.001, ROTOR) == 0
    @test C.advance_rotor(1e-10, 0., 0.001, ROTOR) == 0
    @test 0 < C.advance_rotor(1., 0., 0.1, ROTOR) < 1
    @test -1 < C.advance_rotor(-1., 0., 0.1, ROTOR) < 0
    locked = C.Rotor(ROTOR.pivot, ROTOR.inertia, 0., 0., 0., ROTOR.grip, true)
    @test C.advance_rotor(1., 1., 0.1, locked) == 0
    bad = patch()
    bad[1,1] = 0.025
    @test_throws ErrorException model(markers=bad)
    fast = model(markers=patch(), omega=-500.0)
    @test C.stable_dt(CPU,fast)*fast.radius*500.0 <= GRID.h*fast.cfl + 1e-12
    light = C.Rotor(ROTOR.pivot, 1e-14, 0., 0., 0., ROTOR.grip, false)
    tiny = model(markers=patch(), rotor=light, omega=0.1)
    tiny.state[C.DT] = C.stable_dt(CPU,tiny)
    C.step!(CPU,tiny)
    @test tiny.state[C.OMEGA] ≈ 0.04 rtol=1e-5
end

@testset "Temperature buffer swapping and insulated energy balance" begin
    grid = C.Grid(GRID.n, GRID.h, ntuple(_ -> WALL, 6))
    a = model(grid=grid, markers=patch(), heat=true, dt_max=0.0005)
    b = model(grid=grid, markers=patch(), heat=true, dt_max=0.0005)
    batched = C.stepper(CPU,b)
    for count in (2, 3, 12)
        for _ in 1:count
            C.step!(CPU,a)
        end
        batched(count)
        @test a.state == b.state
        # The buffers can contain different stale temperature halos.
        # Only the physical cells are transported or saved for viewing.
        for (u,v) in zip(a.U,b.U)
            interior(q) = @view reshape(q, (grid.n .+ 4)...)[3:end-2,3:end-2,3:end-2]
            @test interior(u) == interior(v)
        end
    end
    t = a.state[C.TIME]
    temp = reshape(a.U[4], (grid.n .+ 4)...)[3:end-2,3:end-2,3:end-2]
    @test sum(temp)*AIR.rho*AIR.cp*grid.h^3 ≈ 2*t + 50*t^2 rtol=1e-5
end

function evolve(dev; heat, duration=0.16)
    s = model(dev; heat, markers=patch(), dt_max=0.0006, cycles=2)
    C.step!(dev, s)
    state, _ = C.advance_to!(dev, s, C.stepper(dev,s), duration)
    return s, state
end

@testset "Plume and rest" begin
    rest, a = evolve(CPU; heat=false, duration=0.01)
    @test all(q -> all(iszero, q), rest.U)
    @test a[C.OMEGA] == a[C.ANGLE] == 0
    s, b = evolve(CPU; heat=true)
    @test b[C.TIME] ≈ 0.16
    @test maximum(s.U[3]) > 0.05
    @test maximum(s.U[4]) > 15
    @test C.divergence_rms(CPU, s) < 0.02
    @test b[C.TOTAL_IMPULSE] < 0
    if isdefined(C, :CUDA)
        gpu, g = evolve(C.GPU(); heat=true)
        for (u, v) in zip(s.U, gpu.U)
            @test u ≈ Array(v) rtol=1e-4
        end
        @test b[C.TOTAL_IMPULSE] ≈ g[C.TOTAL_IMPULSE] rtol=2e-4
    end
end

@testset "Rolling, checksummed restarts" begin
    mktempdir() do dir
        mkdir(joinpath(dir, "frames"))
        cfg = Dict("version"=>1, "n"=>collect(GRID.n), "h"=>GRID.h,
                   "air"=>[AIR.nu, AIR.alpha, AIR.ambient, AIR.rho, AIR.cp, AIR.gravity],
                   "pivot"=>collect(ROTOR.pivot), "inertia"=>ROTOR.inertia,
                   "dry"=>0., "viscous"=>0., "drag"=>0., "grip"=>ROTOR.grip, "locked"=>false,
                   "omega"=>-0.1, "angle"=>0., "cfl"=>0.4, "dt_max"=>0.0005,
                   "cycles"=>1, "stride"=>2, "frame_s"=>0.01, "checkpoint_s"=>0.02,
                   "duration_s"=>0.045, "source"=>[HEATER],
                   "face"=>[Dict("kind"=>f.kind,"speed"=>f.speed,"temperature"=>f.temperature)
                            for f in GRID.faces])
        open(io -> TOML.print(io, cfg), joinpath(dir, "case.toml"), "w")
        write(joinpath(dir, "scene.candle"), "checksum fixture")
        write(joinpath(dir, "markers.f32"), patch())
        log = joinpath(dir,"history.csv")
        quiet(f) = redirect_stdout(f, devnull)
        @test quiet(() -> C.run_case(CPU, dir)) == :complete
        s, _ = C.load_case(CPU, dir)
        original = C.restore!(dir, s, C.case_id(dir))
        @test original.index == 5
        @test s.state[C.TIME] ≈ 0.045
        frame = read(C.frame_path(dir,5))
        @test length(frame) == 8*prod(GRID.n .÷ 2)
        @test_throws ErrorException quiet(() -> C.run_case(CPU, dir))
        open(original.path,"r+") do io
            seek(io, 84)
            byte = read(io, UInt8)
            seek(io, 84)
            write(io, byte ⊻ 0x10)
        end
        open(io -> write(io,"partial"), log, "a")
        @test C.restore!(dir,s,C.case_id(dir)).index == 4
        @test quiet(() -> C.run_case(CPU, dir; resume=true)) == :complete
        @test read(C.frame_path(dir,5)) == frame
        @test length(readlines(log)) == 7
        touch(joinpath(dir,"pause.request"))
        @test quiet(() -> C.run_case(CPU, dir; resume=true, until=0.075)) == :paused
        rm(joinpath(dir,"pause.request"); force=true)
        @test quiet(() -> C.run_case(CPU, dir; resume=true)) == :complete
        @test C.restore!(dir,s,C.case_id(dir)).index > 5
        @test s.state[C.TIME] ≈ 0.075
        write(joinpath(dir, "scene.candle"), "changed")
        @test_throws ErrorException C.restore!(dir,s,C.case_id(dir))
    end
end
