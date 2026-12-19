# MAC grid. U[1:3] store the velocity on the positive faces of a cell.
# U[4] is the cell-centred temperature anomaly. No face-flux arrays are
# materialised: the two cells sharing a face reconstruct the same flux.
@inline function limited(a, b)
    return ifelse(a*b > 0f0, copysign(min(abs(a), abs(b)), a), 0f0)
end

@inline function flux(v, a, b, sa, sb, dt_h)
    c = 0.5f0 * (1f0 - abs(v)*dt_h)
    return v * ifelse(v >= 0f0, a + c*sa, b - c*sb)
end

@inline function transport_axis(q, i, s, vl, vr, dt_h, diffusivity_h)
    @inbounds begin
        a, b, c = q[i-s], q[i], q[i+s]
        dl, dr = b-a, c-b
        slope = limited(dl, dr)
        l = flux(vl, a, b, limited(a-q[i-s-s], dl), slope, dt_h)
        r = flux(vr, b, c, slope, limited(dr, q[i+s+s]-c), dt_h)
        return (l-r) + diffusivity_h*(dr-dl)
    end
end

@inline function momentum(q, U, i, offset, sx, sz, dt_h, nu_h)
    u, v, w = U
    j = i + offset
    @inbounds begin
        dx = transport_axis(q, i, Int32(1), (u[i-Int32(1)]+u[j-Int32(1)])*0.5f0, (u[i]+u[j])*0.5f0, dt_h, nu_h)
        dy = transport_axis(q, i, sx, (v[i-sx]+v[j-sx])*0.5f0, (v[i]+v[j])*0.5f0, dt_h, nu_h)
        dz = transport_axis(q, i, sz, (w[i-sz]+w[j-sz])*0.5f0, (w[i]+w[j])*0.5f0, dt_h, nu_h)
        return q[i] + dt_h*(dx+dy+dz)
    end
end

function predict_cell!(i, j, k, B, U, grid, air, state)
    sx, sz = strides3(grid.n)
    p = index3(i, j, k, sx, sz)
    u, v, w, T = U
    @inbounds begin
        dt = Float32(state[DT])
        dt_h = dt / grid.h
        nu_h, alpha_h = air.nu / grid.h, air.alpha / grid.h
        B[1][p] = momentum(u, U, p, Int32(1), sx, sz, dt_h, nu_h)
        B[2][p] = momentum(v, U, p, sx, sx, sz, dt_h, nu_h)
        dT = (T[p] + T[p+sz])*0.5f0
        # Constant inertia with a bounded ideal-gas density deficit. The
        # small-anomaly limit is Boussinesq, even close to a hot source the
        # upward acceleration cannot exceed g.
        buoyancy = air.gravity * dT / max(1f0, air.ambient + dT)
        B[3][p] = momentum(w, U, p, sz, sx, sz, dt_h, nu_h) + dt*buoyancy
        dx = transport_axis(T, p, Int32(1), u[p-Int32(1)], u[p], dt_h, alpha_h)
        dy = transport_axis(T, p, sx, v[p-sx], v[p], dt_h, alpha_h)
        dz = transport_axis(T, p, sz, w[p-sz], w[p], dt_h, alpha_h)
        B[4][p] = T[p] + dt_h*(dx+dy+dz)
    end
    return
end

@inline function face_location(id, n)
    nx, ny, nz = n
    sx, sz = strides3(n)
    high = iseven(id)
    q = (id - Int32(1)) >> 1
    if q < ny*nz
        i = high ? nx : Int32(1)
        j, k = q%ny+Int32(1), q÷ny+Int32(1)
        axis, s = Int32(1), Int32(1)
    elseif q < (ny+nx)*nz
        q -= ny*nz
        i, k = q%nx+Int32(1), q÷nx+Int32(1)
        j = high ? ny : Int32(1)
        axis, s = Int32(2), sx
    else
        q -= (ny+nx)*nz
        i, j = q%nx+Int32(1), q÷nx+Int32(1)
        k = high ? nz : Int32(1)
        axis, s = Int32(3), sz
    end
    p = index3(i, j, k, sx, sz)
    return axis, high, p, high ? p : p-s, high ? s : -s
end

function set_normal!(id, U, grid, old, state)
    axis, high, _, f, d = face_location(id, grid.n)
    @inbounds begin
        face = grid.faces[2axis - Int32(!high)]
        u = U[axis]
        inflow = face.kind == INLET ? (high ? -face.speed : face.speed) : 0f0
        if face.kind == OPEN
            # Convect outwards. For backflow, admit ambient air from rest
            # with a dynamic pressure loss across the boundary half-cell.
            # Blindly extrapolating the interior velocity on inflow can feed
            # kinetic energy back into the domain when a vortex leaves.
            previous = old[axis][f]
            outward = high ? previous : -previous
            c = Float32(state[DT])*outward/grid.h
            u[f] = c > 0f0 ? blend(previous,u[f-d],min(1f0,c)) : previous/(1f0-c)
        else
            u[f] = inflow
        end
    end
    return
end

function fill_ghosts!(id, U, grid)
    axis, high, p, f, d = face_location(id, grid.n)
    @inbounds begin
        face = grid.faces[2axis - Int32(!high)]
        incoming = high ? U[axis][f] < 0f0 : U[axis][f] > 0f0
        for a in 1:3
            u = U[a]
            if a == axis
                u[f+d] = face.kind == OPEN ? u[f] : 2f0*u[f]-u[f-d]
            else
                sign = face.kind == WALL || face.kind == INLET ? -1f0 :
                       (face.kind == OPEN && incoming ? 0f0 : 1f0)
                u[p+d] = sign*u[p]
                u[p+d+d] = sign*u[p-d]
            end
        end
        T = U[4]
        if face.kind == OPEN
            T[p+d] = incoming ? 0f0 : T[p]
        elseif face.kind == INLET
            T[p+d] = face.temperature
        elseif isnan(face.temperature)
            T[p+d] = T[p]
        else
            T[p+d] = 2f0*face.temperature - T[p]
        end
        T[p+d+d] = T[p+d]
    end
    return
end

@inline function face_count(n)
    return 2 * (n[1]*n[2] + n[1]*n[3] + n[2]*n[3])
end
