include(joinpath(@__DIR__, "..", "Mantle", "test", "fixtures", "window", "chain.jl"))

function measure_chain(frames = 300; n = 200_000)
    dev = M.Device(M.VulkanAPI())
    win = RenderWindow(W, H; title = "mantle: transient chain", vsync = false)
    s = build_chain(dev, win, n)
    bq = dev.bq

    times = Float64[]
    t0 = time()
    for _ in 1:frames
        isopen(win) || break
        Mantle.GLFW.PollEvents()
        tf = time()
        s.mvp[] = camera(0.4f0 * Float32(time() - t0))
        acquire_next_image!(win)
        M.run!(s.plan)                               # render + compute chain
        Mantle.copy_framebuffer!(M.storage(s.raw), s.fb) # ColorAttachment -> CopySrc
        blit!(bq, WindowTarget(win), M.storage(s.out))
        present_frame!(bq, win, Mantle.oneshot(bq) do e
            Mantle.presentready!(e, win)
        end)
        Mantle.flush!(bq, dev.ctx.device)
        push!(times, time() - tf)
    end
    img = readback_window(win)
    close(win)

    steady = times[min(end, 11):end]
    q = sort(steady); m = length(q)
    (frames = length(times),
     peak_mb = round(M.peakbytes(s.plan) / 2^20, digits = 2),
     naive_mb = round(Mantle.naivebytes(s.plan) / 2^20, digits = 2),
     median_ms = round(1000 * q[m ÷ 2], digits = 3),
     fps = round(m / sum(steady), digits = 0),
     img = img)
end
