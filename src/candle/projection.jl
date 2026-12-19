# Matrix-free cell-centred geometric multigrid. Pressure is stored as
# dt * pressure / (rho * h) so each correction is just a face difference.
# An open face has zero gauge pressure at the face (odd reflection).
# Prescribed normal fluxes use a homogeneous Neumann condition.
@inline function lin(i, j, k, n)
    return i + n[1]*((j - Int32(1)) + n[2]*(k - Int32(1)))
end

@inline function divergence(U, p, sx, sz)
    u, v, w = U
    @inbounds return (u[p]-u[p-Int32(1)]) + (v[p]-v[p-sx]) + (w[p]-w[p-sz])
end

@inline function jump(p, l, s, edge, face)
    @inbounds return edge ? (face.kind == OPEN ? 2f0*p[l] : 0f0) : p[l]-p[l+s]
end

@inline function pressure_stencil(i, j, k, p, n, faces)
    l = lin(i,j,k,n)
    x, y, z = Int32(1), n[1], n[1]*n[2]
    dx = jump(p,l,-x,i==1,faces[1]) + jump(p,l,x,i==n[1],faces[2])
    dy = jump(p,l,-y,j==1,faces[3]) + jump(p,l,y,j==n[2],faces[4])
    dz = jump(p,l,-z,k==1,faces[5]) + jump(p,l,z,k==n[3],faces[6])
    return dx+dy+dz
end

function smooth!(i, j, k, dest, b, p, n, faces)
    l = lin(i,j,k,n)
    @inbounds dest[l] = p[l] + 0.125f0*(b[l]-pressure_stencil(i,j,k,p,n,faces))
    return
end

# The first Jacobi sweep needs only this cell's divergence. Write it once
# for restriction and the post-smoothing pass, then reuse it immediately.
function rhs_smooth!(i, j, k, tmp, b, p, U, n, faces, state)
    sx, sz = strides3(n)
    l = lin(i,j,k,n)
    @inbounds begin
        scale = Float32(state[PRESSURE_SCALE])
        rhs = -divergence(U,index3(i,j,k,sx,sz),sx,sz)
        b[l] = rhs
        tmp[l] = scale*p[l] + 0.125f0*(rhs-scale*pressure_stencil(i,j,k,p,n,faces))
    end
    return
end

# Restrict the residual without ever storing a fine residual array. Interior
# fluxes cancel pairwise in each 2x2x2 volume. Coarse h^2 contributes a 4.
function restrict_cell!(i, j, k, bc, pc, b, p, n, faces)
    one = Int32(1)
    a, d, e = i+i-one, j+j-one, k+k-one
    x, y, z = one, n[1], n[1]*n[2]
    l = lin(a,d,e,n)
    val = 0f0
    @inbounds for m in Int32(0):one, r in Int32(0):one
        lx = l + m*y + r*z
        ly = l + m*x + r*z
        lz = l + m*x + r*y
        val += b[lx] + b[lx+x]
        val -= jump(p,lx,-x,a==1,faces[1]) + jump(p,lx+x,x,a+one==n[1],faces[2])
        val -= jump(p,ly,-y,d==1,faces[3]) + jump(p,ly+y,y,d+one==n[2],faces[4])
        val -= jump(p,lz,-z,e==1,faces[5]) + jump(p,lz+z,z,e+one==n[3],faces[6])
    end
    t = lin(i,j,k,n .>> 1)
    @inbounds begin
        bc[t] = 0.5f0*val
        pc[t] = 0.125f0*bc[t]   # first Jacobi sweep from zero
    end
    return
end

@inline function interp_offset(i, n, stride, lo, hi)
    if i == 1
        return Int32(0), lo.kind == OPEN ? -0.25f0 : 0.25f0
    elseif i == n
        return Int32(0), hi.kind == OPEN ? -0.25f0 : 0.25f0
    end
    return (isodd(i) ? -stride : stride), 0.25f0
end

@inline function bilerp(c, l, x, y, wx, wy)
    @inbounds return 0.75f0*(0.75f0*c[l] + wx*c[l+x]) + wy*(0.75f0*c[l+y] + wx*c[l+x+y])
end

function prolong_cell!(i, j, k, p, c, n, faces)
    nc = n .>> 1
    one = Int32(1)
    l = lin((i+one)>>1, (j+one)>>1, (k+one)>>1, nc)
    x, wx = interp_offset(i,n[1],one,faces[1],faces[2])
    y, wy = interp_offset(j,n[2],nc[1],faces[3],faces[4])
    z, wz = interp_offset(k,n[3],nc[1]*nc[2],faces[5],faces[6])
    err = 0.75f0*bilerp(c,l,x,y,wx,wy) + wz*bilerp(c,l+z,x,y,wx,wy)
    @inbounds p[lin(i,j,k,n)] += err
    return
end

function pressure_levels(dev, n)
    levels = [pressure_level(dev,n)]
    while all(iseven, n) && minimum(n) >= 8
        n = n .>> 1
        push!(levels, pressure_level(dev,n))
    end
    return levels
end

function pressure_level(dev, n)
    a() = device(dev, zeros(Float32, prod(n)))
    return (; n, b=a(), p=a(), tmp=a())
end

function coarse_sweeps!(dev, level, faces)
    (; n, b, p, tmp) = level
    for _ in 1:8
        launch3!(dev, smooth!, n, tmp, b, p, n, faces)
        launch3!(dev, smooth!, n, p, b, tmp, n, faces)
    end
end

coarse_solve!(dev::CPU, level, faces) = coarse_sweeps!(dev, level, faces)

function vcycle!(dev, levels, depth, faces, presmoothed=false)
    (; n, b, p, tmp) = levels[depth]
    if depth == length(levels)
        coarse_solve!(dev, levels[depth], faces)
    else
        presmoothed || launch3!(dev, smooth!, n, tmp, b, p, n, faces)
        child = levels[depth+1]
        launch3!(dev, restrict_cell!, child.n, child.b, child.p, b, tmp, n, faces)
        vcycle!(dev,levels,depth+1,faces)
        launch3!(dev, prolong_cell!, n, tmp, child.p, n, faces)
        launch3!(dev, smooth!, n, p, b, tmp, n, faces)
    end
    return
end

function correct_cell!(i, j, k, U, B, p, grid)
    n, faces = grid.n, grid.faces
    sx, sz = strides3(n)
    q = index3(i,j,k,sx,sz)
    l = lin(i,j,k,n)
    @inbounds begin
        U[1][q] = B[1][q] + jump(p,l,Int32(1),i==n[1],faces[2])
        U[2][q] = B[2][q] + jump(p,l,n[1],j==n[2],faces[4])
        U[3][q] = B[3][q] + jump(p,l,n[1]*n[2],k==n[3],faces[6])
        if i == 1
            U[1][q-Int32(1)] = B[1][q-Int32(1)] - (faces[1].kind == OPEN ? 2f0*p[l] : 0f0)
        end
        if j == 1
            U[2][q-sx] = B[2][q-sx] - (faces[3].kind == OPEN ? 2f0*p[l] : 0f0)
        end
        if k == 1
            U[3][q-sz] = B[3][q-sz] - (faces[5].kind == OPEN ? 2f0*p[l] : 0f0)
        end
    end
    return
end

function project!(dev, sim)
    (; grid, B, U, levels, cycles) = sim
    (; n, b, p, tmp) = levels[1]
    launch1!(dev, set_normal!, face_count(n), B, grid, U, sim.state)
    launch3!(dev, rhs_smooth!, n, tmp, b, p, B, n, grid.faces, sim.state)
    for cycle in 1:cycles
        vcycle!(dev, levels, 1, grid.faces, cycle==1)
    end
    launch3!(dev, correct_cell!, n, U, B, p, grid)
    return
end
