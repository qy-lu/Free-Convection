# A Gaussian separates into three 1-D factors. Store just those factors at
# each knot, even if a broad, moving source crosses the entire grid.
function heat_source(dev, grid, air, source)
    n, h = grid.n, Float64(grid.h)
    base_sigma = Tuple(Float64.(source["sigma_m"]))
    times = Float64[k[1] for k in source["knots"]]
    length(base_sigma) == 3 && minimum(base_sigma) > 0 && all(isfinite,base_sigma) ||
        error("Source widths must be positive")
    !isempty(times) && all(isfinite,times) && all(diff(times) .> 0) ||
        error("Source times must increase")
    origin = (-n[1]*h/2, -n[2]*h/2, 0.0)
    weights = zeros(Float32,sum(n),length(times))
    bounds = Tuple{Dims,Dims}[]
    for (a,knot) in enumerate(source["knots"])
        length(knot) in (5,7) || error("Invalid heat source knot")
        _, power, x, y, z = knot
        radial, axial = length(knot) == 7 ? (knot[6],knot[7]) : (1.0,1.0)
        sigma = base_sigma .* (radial, radial, axial)
        minimum(sigma) >= 0.34999*h || error("Heat source narrower than the grid")
        center = (x,y,z)
        all(isfinite, knot) && power >= 0 && all(origin .<= center .<= origin .+ n.*h) ||
            error("Invalid source position or power")
        lo = max.(1,ceil.(Int,(center .- origin .- 4 .* sigma)./h .+ 0.5))
        hi = min.(n,floor.(Int,(center .- origin .+ 4 .* sigma)./h .+ 0.5))
        push!(bounds,(lo,hi))
        offset = 0
        for d in 1:3
            cells = lo[d]:hi[d]
            r = (origin[d] .+ (cells .- 0.5).*h .- center[d]) ./ sigma[d]
            line = exp.(-0.5 .* r.^2)
            scale = d == 3 ? power/(air.rho * air.cp * h^3) : 1.0
            weights[offset .+ cells,a] .= line .* (scale/sum(line))
            offset += n[d]
        end
    end
    # The graph is captured once, so launch for the largest adjacent pair.
    # At run time only its current box is evaluated. Interpolate *power
    # densities*, preserving total heat through changes of width and position.
    boxes = Tuple{Dims,Dims}[]
    count = 0
    for a in eachindex(times)
        b = min(a+1,length(times))
        lo = min.(bounds[a][1],bounds[b][1])
        span = max.(bounds[a][2],bounds[b][2]) .- lo .+ Int32(1)
        push!(boxes,(lo,span))
        count = max(count,prod(span))
    end
    return (; count, boxes=device(dev,boxes), times=device(dev,times), weights=device(dev,weights))
end

@inline function gaussian(weights, i, j, k, a, n)
    @inbounds return weights[i,a]*weights[n[1]+j,a]*weights[n[1]+n[2]+k,a]
end

function add_heat!(q, T, state, boxes, times, weights, n)
    @inbounds begin
        t = state[TIME] + 0.5*state[DT]
        a, last = Int32(1), Int32(length(times))
        while a < last
            mid = (a+last+Int32(1)) >> 1
            if times[mid] <= t
                a = mid
            else
                last = mid-Int32(1)
            end
        end
        lo, span = boxes[a]
        q > span[1]*span[2]*span[3] && return
        yz, x = divrem(q-Int32(1),span[1])
        z, y = divrem(yz,span[2])
        i, j, k = x+lo[1], y+lo[2], z+lo[3]
        value = gaussian(weights,i,j,k,a,n)
        if a < length(times)
            b = a + Int32(1)
            f = Float32(clamp((t-times[a])/(times[b]-times[a]),0.0,1.0))
            value = blend(value,gaussian(weights,i,j,k,b,n),f)
        end
        sx, sz = strides3(n)
        T[index3(i,j,k,sx,sz)] += Float32(state[DT])*value
    end
    return
end

function simulation(dev, grid, air, rotor, markers, sources;
                    angle=0.0, omega=0.0, cycles=1, cfl=0.42, dt_max=0.001)
    radius, moment = validate_markers(markers,rotor,grid)
    rotor_limit = rotor.locked || iszero(moment) ? Inf : 0.6*rotor.inertia/(air.rho*rotor.grip*moment)
    n = grid.n
    field() = device(dev, zeros(Float32,prod(n .+ 4)))
    U = ntuple(_ -> field(),4)
    B = ntuple(_ -> field(),4)
    state = device(dev, Float64[0.0,dt_max,angle,rotor.locked ? 0.0 : omega,0,0,1,cos(angle),sin(angle)])
    launch1!(dev, set_normal!, face_count(n), U, grid, U, state)
    return (; grid, air, rotor, radius, rotor_limit, U, B, state, markers=device(dev,markers),
            sources=[heat_source(dev,grid,air,s) for s in sources],
            levels=pressure_levels(dev,n), cycles, cfl, dt_max)
end

function update_fields!(dev, sim)
    (; grid, air, rotor, U, B, state, markers) = sim
    launch1!(dev, fill_ghosts!, face_count(grid.n), U, grid)
    launch3!(dev, predict_cell!, grid.n, B, U, grid, air, state)
    for s in sim.sources
        launch1!(dev, add_heat!, s.count, B[4], state, s.boxes, s.times, s.weights, grid.n)
    end
    if !isempty(markers)
        launch1!(dev, force_marker!, size(markers,1), B, U, state, markers, rotor, grid, air.rho)
    end
    project!(dev,sim)
    launch1!(dev, advance_clock!, 1, state, rotor)
    return
end

function step!(dev, sim)
    update_fields!(dev,sim)
    copyto!(sim.U[4],sim.B[4])
    return
end

# Pressure correction writes the new velocities into U. Temperature has
# already been updated in B. Swap just those two references for the next
# step, so an even batch never copies a three-dimensional temperature field.
function swap_temperature(sim)
    U, B = sim.U, sim.B
    return (; sim..., U=(U[1],U[2],U[3],B[4]), B=(B[1],B[2],B[3],U[4]))
end

function step_pair!(dev, sim, other)
    update_fields!(dev,sim)
    update_fields!(dev,other)
    return
end

record(::CPU, f) = f

function stepper(dev, sim)
    other = swap_temperature(sim)
    single = record(dev, () -> update_fields!(dev,sim))
    pair = record(dev, () -> step_pair!(dev,sim,other))
    return function(count)
        for _ in 1:count÷2
            pair()
        end
        if isodd(count)
            single()
            copyto!(sim.U[4],sim.B[4])
        end
    end
end

# Reuse the coarse solve's fine-grid RHS as scratch between time steps.
function speed_cell!(i, j, k, out, U, n)
    sx, sz = strides3(n)
    l = index3(i,j,k,sx,sz)
    u,v,w = U
    @inbounds out[lin(i,j,k,n)] = max(abs(u[l]),abs(u[l-Int32(1)])) +
        max(abs(v[l]),abs(v[l-sx])) + max(abs(w[l]),abs(w[l-sz]))
    return
end

function stable_dt(dev, sim, omega=Array(sim.state)[OMEGA])
    (; grid, air, U) = sim
    scratch = sim.levels[1].b
    launch3!(dev, speed_cell!, grid.n, scratch, U, grid.n)
    speed = maximum(scratch)
    isfinite(speed) && speed < 100 || error("Unstable velocity. Reduce the step, heat or surface gain.")
    rate = (speed + 6.0*max(air.nu,air.alpha)/grid.h) / grid.h
    # Keep the explicit sheet impulse below one cell's momentum, including
    # during startup when there is little flow to limit the CFL time step.
    sheet_limit = isempty(sim.markers) ? Inf : 0.70*grid.h/sim.rotor.grip
    # Check the surface even when the fluid has not yet started moving.
    tip_speed = abs(omega)*sim.radius
    motion_limit = iszero(tip_speed) ? Inf : sim.cfl*grid.h/tip_speed
    return min(sim.dt_max, sim.cfl/rate, sheet_limit, motion_limit, sim.rotor_limit)
end

# Pressure is stored as dt * p / (rho * h). Rescale its previous value
# once, in the first smoothing sweep after the step length changes.
function set_timestep!(sim, state, dt)
    state[PRESSURE_SCALE] = dt/state[DT]
    state[DT] = dt
    copyto!(sim.state,state)
    return
end

# One transfer per batch instead of one per time step. Use a shortened,
# evenly divided last batch to land on the requested frame time.
function advance_to!(dev, sim, advance, target; batch=16)
    state = Array(sim.state)
    count = 0
    while target-state[TIME] > 1e-10
        limit = stable_dt(dev, sim, state[OMEGA])
        remaining = target-state[TIME]
        total = max(1,ceil(Int,remaining/limit-1e-9))
        take = min(total,batch)
        set_timestep!(sim,state,remaining/total)
        advance(take)
        count += take
        state = Array(sim.state)
        all(isfinite,state) || error("Non-finite rotor state")
    end
    return state, count
end

# Gather only the requested resolution, with velocities centred for viewing.
function pack_cell!(i, j, k, frame, U, n, dims, stride)
    sx, sz = strides3(n)
    l = index3((i-Int32(1))*stride+Int32(1), (j-Int32(1))*stride+Int32(1),
               (k-Int32(1))*stride+Int32(1), sx, sz)
    q = lin(i,j,k,dims)
    u,v,w,T = U
    @inbounds begin
        frame[q,1] = T[l]
        frame[q,2] = 0.5f0*(u[l]+u[l-Int32(1)])
        frame[q,3] = 0.5f0*(v[l]+v[l-sx])
        frame[q,4] = 0.5f0*(w[l]+w[l-sz])
    end
    return
end

function divergence_cell!(i,j,k,out,U,n)
    sx, sz = strides3(n)
    l = index3(i,j,k,sx,sz)
    @inbounds out[lin(i,j,k,n)] = divergence(U,l,sx,sz)^2
    return
end

function divergence_rms(dev, sim)
    (; grid, U) = sim
    scratch = sim.levels[1].b
    launch3!(dev, divergence_cell!, grid.n, scratch, U, grid.n)
    return sqrt(sum(scratch)/length(scratch)) / grid.h
end
