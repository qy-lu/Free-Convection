# Frozen, self-contained job inputs. Never deserialize executable Julia or
# Python objects. A frame consists of four x-fastest Float16 volumes.
const LOG_HEADER = "frame,time_s,step,angle_rad,rpm,torque_Nm,peak_K,peak_ms,div_rms_s,dt_s,wall_s"
const MAGIC = "CANDLE02"

function load_case(dev, dir)
    cfg = TOML.parsefile(joinpath(dir,"case.toml"))
    cfg["version"] == 1 || error("Unsupported case format")
    n = Tuple(Int32.(cfg["n"]))
    length(n)==3 && all(x -> 16<=x<=1024 && x%8==0, n) && prod(Int64.(n))<=96_000_000 ||
        error("Invalid grid dimensions")
    faces = Tuple(Face(f["kind"], f["speed"], f["temperature"]) for f in cfg["face"])
    length(faces) == 6 && all(f -> OPEN <= f.kind <= INLET && isfinite(f.speed) && f.speed >= 0, faces) ||
        error("Invalid boundary")
    all(f -> isfinite(f.temperature) || (isnan(f.temperature) && f.kind in (WALL,SLIP)), faces) ||
        error("Invalid boundary temperature")
    any(f -> f.kind == INLET, faces) && !any(f -> f.kind == OPEN, faces) &&
        error("An inlet requires an outlet")
    grid = Grid(n,cfg["h"],faces)
    air = Air(cfg["air"]...)
    rotor = Rotor(Tuple(cfg["pivot"]),cfg["inertia"],cfg["dry"],cfg["viscous"],
                  cfg["drag"],cfg["grip"],cfg["locked"])
    all(x -> isfinite(x) && x>0, (grid.h,air.nu,air.alpha,air.rho,air.ambient,air.cp,
        rotor.inertia,rotor.grip,cfg["frame_s"],cfg["duration_s"],cfg["checkpoint_s"],
        cfg["dt_max"],cfg["cfl"])) || error("Invalid physical parameters")
    all(isfinite, (rotor.pivot...,cfg["angle"],cfg["omega"])) &&
        all(x -> isfinite(x) && x>=0, (air.gravity,rotor.dry,rotor.viscous,rotor.drag)) ||
        error("Invalid rotor or gravity")
    cfg["stride"] isa Integer && cfg["cycles"] isa Integer &&
        1 <= cfg["stride"] <= 16 && 1 <= cfg["cycles"] <= 8 && cfg["cfl"] <= 0.48 ||
        error("Invalid integration settings")
    path = joinpath(dir,"markers.f32")
    filesize(path)%36 == 0 || error("Incomplete marker file")
    m = Matrix{Float32}(undef,filesize(path)÷36,9)
    read!(path,m)
    sim = simulation(dev,grid,air,rotor,m,get(cfg,"source",[]);
                     angle=cfg["angle"],omega=cfg["omega"],cycles=cfg["cycles"],
                     cfl=cfg["cfl"],dt_max=cfg["dt_max"])
    return sim, cfg
end

function case_id(dir)
    return sha256(reduce(vcat,[open(sha256,joinpath(dir,f))
                                for f in ("case.toml","markers.f32","scene.candle")]))
end

function publish(write_data::F, path) where F
    temp = path * ".part"
    open(write_data,temp,"w")
    # The old file remains valid until the new one has been closed.
    Base.Filesystem.rename(temp,path)
    return
end

checkpoint_path(dir, slot) = joinpath(dir,"restart_$(slot).chk")
saved_arrays(sim) = (sim.state,sim.U...,sim.levels[1].p)

function save_checkpoint(dir, sim, id, index, step, slot)
    publish(checkpoint_path(dir,slot)) do io
        header = IOBuffer()
        write(header,MAGIC,id,Int64(index),Int64(step))
        bytes = take!(header)
        write(io,bytes)
        crc = crc32c(bytes)
        for a in saved_arrays(sim)
            x = Array(a)
            write(io,x)
            crc = crc32c(reinterpret(UInt8,x),crc)
        end
        write(io,crc)
    end
    return 1-slot
end

function checkpoint_info(path, sim, id)
    isfile(path) || return nothing
    expected = sizeof(MAGIC)+32+16+sum(sizeof, saved_arrays(sim))+4
    filesize(path) == expected || return nothing
    return open(path,"r") do io
        read(io,sizeof(MAGIC)) == codeunits(MAGIC) || return nothing
        read(io,32) == id || return nothing
        index, step = read(io,Int64), read(io,Int64)
        t = read(io,Float64)
        crc = crc32c(seekstart(io),expected-4)
        crc == read(io,UInt32) || return nothing
        return (; path, index, step, t)
    end
end

function restore!(dir, sim, id; history=nothing, frame_bytes=nothing)
    # Never trust an index file after an abrupt loss of power. Verify both
    # generations and use the newest intact one for this exact geometry.
    choices = []
    for slot in 0:1
        info = checkpoint_info(checkpoint_path(dir,slot),sim,id)
        isnothing(info) && continue
        if !isnothing(history)
            length(history) >= info.index+2 || continue
            entry = split(history[info.index+2],',')
            length(entry) == 11 && tryparse(Int,entry[1]) == info.index || continue
            t = tryparse(Float64,entry[2])
            (isnothing(t) || abs(t-info.t) > 1e-7) && continue
            frame = frame_path(dir,info.index)
            isfile(frame) && filesize(frame)==frame_bytes || continue
        end
        push!(choices,(; info...,slot))
    end
    isempty(choices) && error("No valid matching checkpoint. Check for damaged or changed input files.")
    best = argmax(c -> c.step, choices)
    open(best.path,"r") do io
        seek(io,sizeof(MAGIC)+32+16)
        for a in saved_arrays(sim)
            copyto!(a,read!(io,Vector{eltype(a)}(undef,length(a))))
        end
    end
    return best
end

frame_path(dir, index) = joinpath(dir,"frames",lpad(index,8,'0')*".f16")

function capture_frame(dev, sim, stride, frame)
    dims = cld.(sim.grid.n,Int32(stride))
    launch3!(dev, pack_cell!, dims, frame, sim.U, sim.grid.n, dims, Int32(stride))
    data = Array(frame)
    all(isfinite,data) || error("Temperature or velocity cannot be represented for output")
    peak = 0f0
    @inbounds for i in axes(data,1)
        peak = max(peak,Float32(data[i,2])^2 + Float32(data[i,3])^2 + Float32(data[i,4])^2)
    end
    return data, Float32(maximum(view(data,:,1))), sqrt(peak)
end

function snapshot!(dir, dev, sim, stride, frame, index, step, s, torque, elapsed)
    data, temp, speed = capture_frame(dev,sim,stride,frame)
    div = divergence_rms(dev,sim)
    isfinite(div) && isfinite(torque) || error("Non-finite flow state")
    publish(frame_path(dir,index)) do io
        write(io,data)
    end
    row = @sprintf("%d,%.10f,%d,%.14g,%.10g,%.10g,%.7g,%.7g,%.7g,%.7g,%.3f",
                   index,s[TIME],step,s[ANGLE],s[OMEGA]*30/pi,torque,temp,speed,div,s[DT],elapsed)
    open(joinpath(dir,"history.csv"),"a") do io
        println(io,row)
    end
    println("FRAME ",row)
    flush(stdout)
end

function restore_history(dir, rows, index, state)
    log = joinpath(dir,"history.csv")
    length(rows) >= index+2 && rows[1] == LOG_HEADER || error("Incomplete run history")
    row = split(rows[index+2],',')
    parse(Int,row[1]) == index && abs(parse(Float64,row[2])-state[TIME]) < 1e-7 ||
        error("History and checkpoint disagree")
    publish(log) do io
        for i in 1:index+2
            println(io,rows[i])
        end
    end
    return parse(Float64,row[end])
end

next_time(t, interval) = (floor(Int,(t+1e-9)/interval)+1)*interval

function target_time(dir, cfg, until)
    path = joinpath(dir,"target_s")
    goal = isfile(path) ? parse(Float64,read(path,String)) : cfg["duration_s"]
    stop_at = isnothing(until) ? goal : until
    isfinite(stop_at) && 0 < stop_at <= 1e6 || error("Invalid end time")
    # An interrupted extension must remember the *new* end time. Keep the
    # frozen input (and thus the checkpoint's case identifier) unchanged.
    if stop_at > goal
        publish(io -> println(io,stop_at),path)
    end
    return stop_at
end

function run_case(dev, dir; resume=false, until=nothing)
    println("DEVICE ",device_name(dev))
    flush(stdout)
    sim, cfg = load_case(dev,dir)
    id = case_id(dir)
    stride = cfg["stride"]
    dims = cld.(sim.grid.n,stride)
    frame = device(dev,zeros(Float16,prod(dims),4))
    log = joinpath(dir,"history.csv")
    rows = isfile(log) ? readlines(log) : String[]
    !resume && isfile(log) && error("This job already exists, use resume or create a new job")
    if resume && (length(rows)>2 || any(slot -> isfile(checkpoint_path(dir,slot)),0:1))
        cp = restore!(dir,sim,id; history=rows, frame_bytes=sizeof(frame))
        current = Array(sim.state)
        step, index, slot = cp.step, cp.index, 1-cp.slot
        stop_at = target_time(dir,cfg,until)
        stop_at >= current[TIME]-1e-9 || error("End time precedes the checkpoint")
        elapsed = restore_history(dir,rows,index,current)
        println("RESUMED ",current[TIME]," step ",step)
        flush(stdout)
    else
        # A process killed during compilation may not have published frame 0.
        stop_at = target_time(dir,cfg,until)
        publish(io -> println(io,LOG_HEADER),log)
        current = Array(sim.state)
        index, step, elapsed = 0, 0, 0.0
        snapshot!(dir,dev,sim,stride,frame,index,step,current,0.0,elapsed)
        slot = save_checkpoint(dir,sim,id,index,step,0)
    end
    start_time = time()
    advance = nothing
    last_save = current[TIME]
    while stop_at-current[TIME] > 1e-9
        previous = current
        event = min(stop_at, next_time(current[TIME],cfg["frame_s"]),
                    next_time(current[TIME],cfg["checkpoint_s"]))
        if isnothing(advance)
            # Execute the first real step before recording a CUDA graph.
            remaining = event-current[TIME]
            limit = stable_dt(dev,sim,current[OMEGA])
            set_timestep!(sim,current,remaining/max(1,ceil(Int,remaining/limit-1e-9)))
            step!(dev,sim)
            advance = stepper(dev,sim)
            step += 1
        end
        paused = false
        while true
            current, count = advance_to!(dev,sim,advance,min(event,current[TIME]+0.1))
            step += count
            paused = isfile(joinpath(dir,"pause.request"))
            (paused || event-current[TIME] < 1e-9) && break
        end
        torque = (current[TOTAL_IMPULSE]-previous[TOTAL_IMPULSE]) / (current[TIME]-previous[TIME])
        index += 1
        snapshot!(dir,dev,sim,stride,frame,index,step,current,torque,elapsed+time()-start_time)
        if paused || stop_at-current[TIME] < 1e-9 ||
           current[TIME] >= next_time(last_save,cfg["checkpoint_s"])-1e-9
            slot = save_checkpoint(dir,sim,id,index,step,slot)
            last_save = current[TIME]
        end
        if paused
            println("PAUSED")
            return :paused
        end
    end
    println("COMPLETE")
    return :complete
end
