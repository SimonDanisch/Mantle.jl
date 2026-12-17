# From a simulation to a video file

One example across three packages: Maelstrom simulates water, RayMakie path traces it and
draws axes over it, VideoEditor cuts the result together with a filmed clip and writes a
video. It tests on paper whether the parts of this plan fit together. Nothing here runs.
`app_*` functions are left out, as in [examples.jl](examples.jl).

**Status:** the code uses the plan as written. What the example changed in the plan, and what
is still missing, is listed [at the end](#what-this-example-changed-in-the-plan).

The packages do not know each other. Each one has functions that add work to a Graph or
Group. The application decides how many graphs there are:

- [Export](#export-one-graph-one-run-per-frame): one graph, one `run!` per frame.
- [Editor](#editor-three-graphs): three graphs, because a slow simulation must not stop a
  60 Hz window.
- [Two GPUs](#two-gpus): one graph per GPU.

Each package also has a function `poll!` that writes what changed on the CPU. The application
calls it right before `run!`.

## Maelstrom

```julia
struct Water
    state      # particles, velocity grids, pressure, block lists. Only Maelstrom looks inside
    clock      # one Clock: time, dt, status bits, number of used blocks
    boxes      # bounds of the blocks that contain surface; the GPU sets the length
    slots      # which block each box belongs to; same length
    level      # level set of the blocks, Float32, 16^3 x 8000
    foam       # foam, spray and bubbles; the GPU sets the length
end

# Advances the water to the scene time `until`, in film frames of 1/24 s.
# 0 film frames if time stands still, 1 normally, many if the clip starts late.
function simulate!(target, water, until)
    (; state, clock) = water
    behind = GPURef(target, false)
    dispatch!(target, app_compare_time!, (behind, clock, until), 1)

    film = Group(target, "film frame")
    running = GPURef(film, false)
    dispatch!(film, app_begin_frame!, (running, clock), 1)

    step = Group(film, "step")
    speed = MantleArray(step, Float32, 1; scratch = true)
    call!(step, maximum!, speed, state.speeds)
    dispatch!(step, app_choose_dt!, (clock, speed), 1)   # the last step ends on the film frame
    app_choose_blocks!(step, state)                      # sort, scan, new and freed blocks
    app_particles_to_grid!(step, state)
    app_pressure!(step, state, clock)                    # repeat!(..., 200; while_nonzero)
    app_grid_to_particles!(step, state)
    dispatch!(step, app_step_done!, (running, clock), 1)
    repeat!(step, 64; while_nonzero = running)

    app_whitewater!(film, water.foam, state, clock)
    dispatch!(film, app_compare_time!, (behind, clock, until), 1)
    repeat!(film, 10_000; while_nonzero = behind)

    app_surface_boxes!(target, water.boxes, water.slots, state, water.level)
    nothing
end
```

## RayMakie

The ray finds the water surface inside a box by marching through the level set. No
triangles, and nothing is copied out of the simulation.

```julia
function app_water_surface(report, candidate, water)
    block = water.slots[candidate.primitiveid]
    t, normal = app_march(candidate.objectray, water.level, block)
    isfinite(t) && report(t, (1f0, normal...))
    nothing
end

function addwater!(target, tlas, water)
    blas = BLAS(target, [ProceduralGeometry(water.boxes)])
    push!(tlas, blas, Mat4f(I); opaque = false)
end

# `picture` is given by the caller, who knows whether another graph reads it. Camera and plot
# data are GPURefs and arrays in `scene`.
function render!(target, picture, scene, frameno; samples)
    w, h = Int.(size(picture))

    film  = MantleArray(target, RGBA{Float32}, w, h; scratch = true)
    guide = MantleArray(target, FirstHit, w, h; scratch = true)          # albedo, normal
    far   = MantleArray(target, Float32, w, h; scratch = true)           # depth of the first hit
    call!(target, fill!, film, zero(RGBA{Float32}))

    sample = Group(target, "sample")
    rays   = MantleArray(sample, PathRay, 0; capacity = w * h, scratch = true)
    queues = app_queues(sample, scene.materials, w * h)
    dispatch!(sample, app_camera_rays!,
              (rays, scene.camera, frameno, iteration(sample)), (w, h))        # also seeds the noise

    bounce = Group(sample, "bounce")
    app_empty!(bounce, queues)
    dispatch!(bounce, app_trace!, (queues, guide, far, rays, scene.tlas, scene.water), length(rays))
    app_empty!(bounce, rays)
    for (material, queue) in pairs(queues)                               # writes the next rays
        dispatch!(bounce, app_shade!, (film, rays, queue, material, scene.camera), length(queue))
    end
    repeat!(bounce, 12; while_nonzero = length(rays))                    # stops when no ray is left
    repeat!(sample, samples)

    clean = MantleArray(target, RGBA{Float16}, w, h; scratch = true)
    app_denoise!(target, clean, film, guide)                             # from MantleToolbox
    call!(target, copyto!, picture, clean)

    # Axes and text go over the picture and are hidden behind what the rays hit.
    depth = Image(target, Float32, w, h; scratch = true)
    call!(target, copyto!, depth, far)
    for plot in scene.overlay
        draw!(target, (picture, depth), plot.pipeline, (scene.camera, plot.data), plot.count)
    end
    nothing
end

# Makie's ComputePipeline knows what changed since the last call. However often a slider moved
# in between, each array is computed and written once.
function poll!(scene, k)
    app_makie_update!(scene.makie, k)                                    # frame k of the animation
    for node in app_dirty_nodes(scene.makie)
        app_write!(scene, node)                                          # positions[:] = ..., camera[] = ...
    end
end
```

`app_trace!` calls `rayquery(tlas, o, d, (water,); intersect = app_water_surface, ...)`. The
simulation wrote `boxes`, so Mantle rebuilds the acceleration structure before the first ray.

## VideoEditor

```julia
function compose!(target, canvas, clips)
    call!(target, fill!, canvas, RGBA{Float16}(0, 0, 0, 1))
    for clip in clips
        part = Group(target, clip.name)
        when!(part, clip.visible)                        # a GPURef{Bool}
        frame = source!(part, clip.media)
        for (i, effect) in enumerate(clip.effects)
            frame = app_effect!(part, effect, frame, clip.keyframes, i)
        end
        dispatch!(part, app_blend!, (canvas, frame, clip.keyframes), size(canvas))
    end
    nothing
end

function source!(target, file::VideoFile)
    frame = MantleArray(target, RGBA{Float16}, file.width, file.height; scratch = true)
    dispatch!(target, app_from_yuv!, (frame, file.yuv), size(frame))
    frame
end
source!(target, scene::ScenePicture) = scene.image

# A hidden clip is not decoded.
function poll!(clip::Clip, k)
    clip.visible[] = k in clip.frames
    k in clip.frames || return
    clip.keyframes[] = app_keyframes(clip, k)            # one isbits struct for all effects
    poll!(clip.media, k)
end
poll!(file::VideoFile, k) = (file.yuv[:] = app_decode!(file, k); nothing)    # the decoder's own buffer
poll!(scene::ScenePicture, k) = nothing
```

## Export: one graph, one run per frame

```julia
# Everything one timeline frame needs.
function exportframe!(g, job, water, scene, picture, canvas, frameno, until)
    frame = Group(g, "frame")

    shot = Group(frame, "scene")                         # nothing to do while the clip is hidden
    when!(shot, job.sceneclip.visible)
    simulate!(shot, water, until)
    render!(shot, picture, scene, frameno; samples = 256)

    compose!(frame, canvas, job.clips)
    yuv = MantleArray(frame, UInt8, 1920, 1620; scratch = true)
    dispatch!(frame, app_to_yuv!, (yuv, canvas), size(canvas))
    fetch(call!(frame, Array, yuv), call!(frame, Array, water.clock), frameno) do yuv, clock, k
        app_isfinite(clock) || error("the simulation broke in frame $k")
        app_encode!(job.writer, yuv)                     # in order, while the GPU goes on
        job.blocks = app_blocks(clock)
    end
    frame
end

# job.clips holds the filmed clips and ScenePicture(picture) for the simulated one. Their
# arrays and GPURefs belong to g.
function exportvideo(job, basin)
    g       = Graph(Device())
    water   = app_water(g, basin)
    picture = Image(g, RGBA{Float16}, 1920, 1080)
    canvas  = MantleArray(g, RGBA{Float16}, 1920, 1080)
    scene   = app_scene(g, job.sceneclip, water)         # meshes, TLAS, addwater!, overlay
    app_clips!(g, job, picture)
    frameno, until = GPURef(g, Int32(0)), GPURef(g, 0f0)
    declare() = exportframe!(g, job, water, scene, picture, canvas, frameno, until)
    frame = declare()
    try
        for k in 1:job.total
            job.cancelled && break
            if job.blocks > 3 * capacity(water.slots) ÷ 4
                delete!(g, frame)
                app_grow!(water)                         # resize!, keeps the water
                frame = declare()
            end
            frameno[] = k
            until[] = app_scenetime(job.sceneclip, k)
            k in job.sceneclip.frames && poll!(scene, k)
            foreach(clip -> poll!(clip, k), job.clips)
            run!(g)                                      # waits only if two frames are unfinished
        end
        wait(g)
    finally
        app_close!(job.writer)                           # also after an error: keep what is there
    end
end
```

The GPU cannot allocate, so the CPU grows the arrays before they are full. `job.blocks` is up to
two frames old, which is why the loop does not wait until the last block is used. The nodes are
declared again because scratch was sized by the old capacity. The arrays stay: they get new
nodes before the next `run!`.

What happens during `run!`:

| Loop | Max | Usual | How it can run |
|---|---|---|---|
| film frames | 10,000 | 1 | one trip per submission, contains split loops |
| steps | 64 | 1 to 20 | the same, a step has about 1000 launches plus the solver |
| pressure | 200 | 80 | batches of a few trips, the next one queued while the flag comes back |
| samples | 256 | 256 | as many per submission as fit the time limit |
| bounces | 12 | 3 to 6 | all 12 in one command buffer, unused ones skipped |

| CPU work | When it runs |
|---|---|
| decode, keyframes, Makie update | in the loop, for the next frame, while the GPU works on this one |
| status check, encode | on another thread after a frame, while the GPU works on the next one |

Two clips decode at the same time if `poll!` uses `Threads.@spawn`. Mantle does not do this by
itself. The upload of a filmed frame (12 MB in 4K) takes 0.6 ms on the RX 7900 XTX, and the
GPU does nothing else in that time.

Memory: the solver's vectors (FGMRES with 33 vectors of 8000 blocks: 4.3 GB) and the path
states (about 0.4 GB) are never needed at the same time. In one graph they share memory
without anyone asking for it.

Nothing goes to the CPU and back inside a run. The pixels only come out, the filmed frames only
go in.

Failure: if the water breaks, the check throws. The frames before it are in the file, and the
next `run!(g)` or `wait(g)` throws the error with the name of the block.

A Makie `record` callback may add or remove plots, because nodes can change between two runs.

## Editor: three graphs

The same functions, with a graph each. The window shows the timeline at 60 Hz, the picture of
the scene is rendered as often as the GPU manages, and the simulation works ahead in the
background. A fourth, small graph owns what a faster graph reads from a slower one.

```julia
simgraph  = Graph(dev; priority = -1)
viewgraph = Graph(dev)
editgraph = Graph(dev; priority = 1)
shared    = Graph(dev)

water = app_water(simgraph, basin)
until = GPURef(simgraph, 0f0)
simulate!(simgraph, water, until)

# The last finished water. One run copies all of it, so it belongs to one film frame.
shown = app_shown_water(shared, water)                   # boxes, slots, level, foam: 200 MB
for name in (:boxes, :slots, :level, :foam)
    from = input(shared, getproperty(water, name))
    call!(shared, copy!, getproperty(shown, name), from)                 # also the length
end

# Pictures are written completely, so three of them take turns instead of being copied.
pictures  = [app_black(shared, 1920, 1080) for _ in 1:3]
latest    = Threads.Atomic{Int}(1)
picture   = input(viewgraph, pictures[2])
viewframe = GPURef(viewgraph, Int32(0))
viewscene = app_scene(viewgraph, sceneclip, adapt(viewgraph, shown))
render!(viewgraph, picture, viewscene, viewframe; samples = 2)

canvas = MantleArray(editgraph, RGBA{Float16}, 1920, 1080)
newest = input(editgraph, pictures[1])
shots  = app_clips(editgraph, clips, sceneclip => ScenePicture(newest))
compose!(editgraph, canvas, shots)
draw!(editgraph, window, app_show_pipeline, (canvas,), 3)

Threads.@spawn while isopen(window)
    until[] = app_next_time(editor)
    run!(simgraph); wait(simgraph)                       # can take seconds
    run!(shared)                                         # about 1 ms
end
Threads.@spawn while isopen(window)
    next = mod1(latest[] + 1, 3)
    k = viewframe[] = editor.frame
    poll!(viewscene, k)
    run!(viewgraph, picture => pictures[next]); wait(viewgraph)
    latest[] = next
end
while isopen(window)
    foreach(clip -> poll!(clip, editor.frame), shots)
    run!(editgraph, newest => pictures[latest[]])
end
```

Each loop takes the newest state right before its `run!`, so nothing piles up while the user
drags a slider.

The priorities do the rest. The simulation and the path tracer run on the compute-only queue in
submissions of about 10 ms, so the window does not wait for them; only the axes are drawn on
the window's queue. The three priorities share no scratch, so the 4.3 GB of the solver and the
0.4 GB of the path tracer add up here. In the export they share.

A simulation cannot run backwards, so scrubbing needs stored frames. Writing them replaces
`simulate!`; RayMakie does not notice the difference:

```julia
function poll!(water::Water, cache, k)
    copy!(water.boxes, app_read(cache, k, :boxes))       # also sets the size
    copy!(water.slots, app_read(cache, k, :slots))
    copy!(water.level, app_read(cache, k, :level))
    copy!(water.foam,  app_read(cache, k, :foam))
end
```

A frame has about 200 MB. A write of that size took 11 ms on the CPU and 8 ms on the GPU with an
RX 7900 XTX, and 31 ms on the GPU with an RTX 4000 Ada in a slot with four lanes. The second one
is too slow for 60 Hz, so the frames around the playhead should stay on the card as arrays and
be passed with `run!(viewgraph, ...)`.

## Two GPUs

A graph belongs to one device, so a loop cannot span both. Simulation and export get a graph
each, and Mantle copies the water after each run:

```julia
for k in 1:total
    until[] = app_scenetime(sceneclip, k)
    run!(simgraph)
    frameno[] = k
    poll!(scene, k)
    foreach(clip -> poll!(clip, k), clips)
    run!(exportgraph)
end
wait(exportgraph)
```

`simulate!`, `render!` and `compose!` stay as they are.

## What fits

- The export is one graph and an ordinary loop. The CPU prepares the next frame and encodes the
  last one while the GPU works.
- The same three functions serve export, editor and two GPUs.
- The simulation's blocks go into the acceleration structure without a copy or a readback.
- Growing a buffer needs no new mechanism: `resize!` between two runs.

## What this example changed in the plan

User decisions of 2026-12-17, not implemented. Rules and measurements are in
[execution-contracts.md](execution-contracts.md), section numbers in brackets.

1. **A fast graph reads a slow one** through a copy of the last finished run, or through images
   that take turns. No new API; `input(g, a; wait = false)` was dropped (§16.1).
2. **Loops in loops.** A loop around a split loop is split too. Writing out every possible trip
   would be 1.9 million launches for one film frame: 64 steps with 1000 launches and two solves
   of 200 trips with 70 launches (§3).
3. **Long work next to a window.** Graphs with a lower priority run in short submissions, on a
   compute-only queue where the device has one (§3).
4. **Scratch** is shared by graphs of the same priority and never by others. The keyword
   `share_scratch` is gone.
5. **A length as flag:** `while_nonzero = length(rays)` (§16.3). `input` and `adapt` still take only
   a Graph. Persistent data is set up there once, and the functions that add nodes get a Group.
6. **The first trip:** flags on the GPU are tested before it, the flag of a fetch block inside the
   loop cannot be (§16.3).
7. **`free!(g)` during a run** submits nothing more and waits for what the GPU already has (§16.1).

## Still missing

Known before, and needed here as well: a depth image filled from an array, adding to an array
past its length, many textures in one kernel, compiling before the first run, errors found on
the GPU, decoding and encoding in hardware.
