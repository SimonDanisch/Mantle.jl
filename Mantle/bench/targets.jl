include(joinpath(@__DIR__, "..", "Mantle", "test", "fixtures", "window", "targets.jl"))

"""Bytes an arena holds, per arena, so the image saving is visible on its own."""
function arenas(plan)
    E = Mantle
    Dict(string(nameof(typeof(E.arena(plan.graph.transients[first(s.indices)])))) => s.bytes
         for s in plan.slabs)
end

function measure_targets(frames = 300; n = 200_000)
    dev = M.Device(M.VulkanAPI())
    win = RenderWindow(W, H; title = "mantle: transient targets", vsync = false)
    s = build_targets(dev, n)
    loose = build_targets(dev, n; alias = false)
    bq = dev.bq

    times = Float64[]
    t0 = time()
    for _ in 1:frames
        isopen(win) || break
        Mantle.GLFW.PollEvents()
        tf = time()
        s.mvp[] = camera(0.4f0 * Float32(time() - t0))
        acquire_next_image!(win)
        M.run!(s.plan)
        blit!(bq, WindowTarget(win), M.storage(s.out))
        present_frame!(bq, win)
        Mantle.flush!(bq, dev.ctx.device)
        push!(times, time() - tf)
    end
    img = readback_window(win)
    close(win)

    steady = times[min(end, 11):end]
    q = sort(steady); m = length(q)
    (frames = length(times),
     arenas = arenas(s.plan),
     loose_arenas = arenas(loose.plan),
     peak_mb = round(M.peakbytes(s.plan) / 2^20, digits = 2),
     loose_mb = round(M.peakbytes(loose.plan) / 2^20, digits = 2),
     median_ms = round(1000 * q[m ÷ 2], digits = 3),
     fps = round(m / sum(steady), digits = 0),
     img = img)
end
