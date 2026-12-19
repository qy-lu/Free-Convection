# Thin triangular surfaces are quadrature points in a fixed MAC grid.
# The trilinear interpolation and spreading use exactly the same weights.
# Their partition of unity and first moments conserve linear and angular
# impulse. The rotor gets the opposite impulse applied to the fluid.

@inline function stencil(x, y, z, sx, sz)
    i, j, k = unsafe_trunc(Int32,x), unsafe_trunc(Int32,y), unsafe_trunc(Int32,z)
    l = i + (j-Int32(1))*sx + (k-Int32(1))*sz
    return (l, x-Float32(i), y-Float32(j), z-Float32(k))
end

@inline function blend(a, b, t)
    return muladd(t,b-a,a)
end

@inline function gather_plane(q, l, x, y, sx)
    one = Int32(1)
    @inbounds return blend(blend(q[l],q[l+one],x), blend(q[l+sx],q[l+sx+one],x), y)
end

@inline function gather(q, weights, sx, sz)
    l, x, y, z = weights
    return blend(gather_plane(q,l,x,y,sx),gather_plane(q,l+sz,x,y,sx),z)
end

@inline function scatter_plane!(q, l, f, x, y, sx)
    one = Int32(1)
    accumulate!(q,l,              f * (1f0-x)*(1f0-y))
    accumulate!(q,l+one,          f * x*(1f0-y))
    accumulate!(q,l+sx,           f * (1f0-x)*y)
    accumulate!(q,l+sx+one,       f * x*y)
    return
end

@inline function scatter!(q, f, weights, sx, sz)
    l, x, y, z = weights
    scatter_plane!(q,l,    f*(1f0-z),x,y,sx)
    scatter_plane!(q,l+sz, f*z,      x,y,sx)
    return
end

function force_marker!(a, B, U, state, markers, rotor, grid, rho)
    sx, sz = strides3(grid.n)
    @inbounds begin
        moving = markers[a,8] != 0f0
        x, y, z = markers[a,1], markers[a,2], markers[a,3]
        nx, ny, nz = markers[a,4], markers[a,5], markers[a,6]
        if moving
            c, s = Float32(state[COSINE]), Float32(state[SINE])
            rx, ry = c*x-s*y, s*x+c*y
            x, y, z = rx+rotor.pivot[1], ry+rotor.pivot[2], z+rotor.pivot[3]
            nx, ny = c*nx-s*ny, s*nx+c*ny
            omega = Float32(state[OMEGA])
        else
            rx = ry = omega = 0f0
        end
        x = x/grid.h + 0.5f0*Float32(grid.n[1]) + 2.5f0
        y = y/grid.h + 0.5f0*Float32(grid.n[2]) + 2.5f0
        z = z/grid.h + 2.5f0
        X = stencil(x-0.5f0,y,z,sx,sz)
        Y = stencil(x,y-0.5f0,z,sx,sz)
        Z = stencil(x,y,z-0.5f0,sx,sz)
        u = gather(U[1],X,sx,sz) + omega*ry
        v = gather(U[2],Y,sx,sz) - omega*rx
        w = gather(U[3],Z,sx,sz)
        # Partial tangential coupling models unresolved skin friction. The
        # normal component of the velocity defect always gets the full gain.
        friction = markers[a,9]
        normal = (u*nx+v*ny+w*nz)*(1f0-friction)
        # Thin-sheet traction = rho * grip * velocity defect. A constant
        # fractional impulse *per step* would change the physical load
        # whenever CFL, output cadence, or grid spacing changes.
        factor = Float32(state[DT]) * rotor.grip * markers[a,7] / grid.h^3
        fx = factor*(nx*normal + friction*u)
        fy = factor*(ny*normal + friction*v)
        fz = factor*(nz*normal + friction*w)
        scatter!(B[1],-fx,X,sx,sz)
        scatter!(B[2],-fy,Y,sx,sz)
        scatter!(B[3],-fz,Z,sx,sz)
        if moving
            impulse = (rx*fy - ry*fx) * rho * grid.h^3
            accumulate!(state, IMPULSE, Float64(impulse))
        end
    end
    return
end

# A dry bearing may stop or stay stuck. It must never reverse a rotor on
# its own. A locked rotor still reports its aerodynamic torque.
@inline function advance_rotor(old, impulse, dt, rotor)
    rotor.locked && return 0.0
    free = rotor.inertia*old + impulse
    after_dry = copysign(max(0.0, abs(free)-rotor.dry*dt), free)
    return after_dry / (rotor.inertia + dt*(rotor.viscous + rotor.drag*abs(old)))
end

function advance_clock!(_, state, rotor)
    @inbounds begin
        impulse, dt, old = state[IMPULSE], state[DT], state[OMEGA]
        omega = advance_rotor(old, impulse, dt, rotor)
        state[ANGLE] += 0.5*(old+omega)*dt
        state[SINE], state[COSINE] = sincos(state[ANGLE])
        state[OMEGA] = omega
        state[PRESSURE_SCALE] = 1.0
        state[TOTAL_IMPULSE] += impulse
        state[IMPULSE] = 0.0
        state[TIME] += dt
    end
    return
end

function validate_markers(markers, rotor, grid)
    size(markers,2) == 9 && all(isfinite, markers) || error("Invalid surface array")
    halfx, halfy = 0.5f0*grid.n[1]*grid.h, 0.5f0*grid.n[2]*grid.h
    radius, moment = 0.0, 0.0
    for m in eachrow(markers)
        x, y, z, nx, ny, nz, area, moving, tangential = m
        abs(nx^2+ny^2+nz^2-1) < 1f-3 && 0 < area <= 1.01f0*grid.h^2 &&
            moving in (0f0,1f0) && 0 <= tangential <= 1 || error("Invalid surface weight or normal")
        if moving == 1
            r = hypot(x, y)
            radius = max(radius, Float64(r))
            # r × (K (ω × r)) in the local frame, independent of angle.
            # It bounds the explicit drag on an unusually light rotor.
            moment += Float64(area) * ((1-tangential)*(x*ny-y*nx)^2 + tangential*r^2)
            x, y, z = abs(rotor.pivot[1])+r, abs(rotor.pivot[2])+r, z+rotor.pivot[3]
        end
        min(halfx-abs(x), halfy-abs(y), z, grid.n[3]*grid.h-z) >= grid.h ||
            error("A mesh would approach the boundary within one cell during rotation")
    end
    return radius, moment
end
