include(joinpath(@__DIR__, "..", "Mantle", "test", "fixtures", "window", "two_scatters.jl"))

"""
    demo(; na, nb)

Open the window and run until it is closed. This is `docs/api/03-makie.jl` as far
as Mantle implements it: two scatters with swapped scalar and vector attributes,
one graph, one compiled plan, one pipeline between them.

`measure` is the same frame loop with a frame count and a stopwatch.
"""
function demo(; na = 200_000, nb = 100_000)
    dev = M.Device(M.defaultbackend())
    win = M.Window(W, H; title = "mantle: two scatters")
    s = build(dev, win, na, nb)
    @assert M.npipelines(s.plan) == 1 "a scalar and a vector attribute must not fork the shader"

    t0 = time(); frames = 0; last = t0; prev = t0
    while isopen(win)
        now = time()
        s.dt[] = Float32(min(now - prev, 0.05))     # read at submit; no rebuild
        prev = now
        s.mvp[] = camera(0.4f0 * Float32(now - t0))
        M.run!(s.plan)
        frames += 1
        if time() - last > 1
            @info "$(na + nb) points, $(round(Int, frames / (time() - last))) fps"
            frames = 0; last = time()
        end
    end
    close(win)
end

function measure(frames = 600; na = 200_000, nb = 100_000, sync = true)
    dev = M.Device(M.defaultbackend())
    win = M.Window(W, H; title = "mantle: two scatters")
    s = build(dev, win, na, nb)

    times = Float64[]; t0 = time()
    for _ in 1:frames
        isopen(win) || break
        tf = time()
        s.mvp[] = camera(0.4f0 * Float32(time() - t0))
        M.run!(s.plan)
        sync && KernelAbstractions.synchronize(dev)
        push!(times, time() - tf)
    end
    img = M.screenshot(win)
    close(win)
    steady = times[min(end, 11):end]          # the first frames compile the shader
    q = sort(steady); n = length(q)
    (frames = length(times), pipelines = M.npipelines(s.plan),
     median_ms = round(1000 * q[n ÷ 2], digits = 3),
     p95_ms = round(1000 * q[max(1, 19n ÷ 20)], digits = 3),
     fps = round(n / sum(steady), digits = 0), img = img)
end
