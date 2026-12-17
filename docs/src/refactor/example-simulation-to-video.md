# From a simulation to a video file

One example across three packages: Maelstrom simulates water, RayMakie path traces it and
draws axes over it, VideoEditor cuts the result together with a filmed clip and writes a
video. It tests on paper whether the parts of this plan fit together. Nothing here runs.
`app_*` functions are left out, as in [examples.jl](examples.jl).

**Status:** the code uses the plan as written, except where a comment says NEW. Those places
and everything else that is missing are listed [at the end](#what-the-plan-is-missing).
None of that is decided.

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
    repeat!(bounce, 12; while_nonzero = length(rays))                    # NEW: a GPUInt as flag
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
the scene gets better with every run, and the simulation works ahead in the background.

```julia
simgraph  = Graph(dev; priority = -1, ahead = 1)
viewgraph = Graph(dev; share_scratch = false, ahead = 1)
editgraph = Graph(dev; priority = 1, share_scratch = false)

water = app_water(simgraph, basin)
until = GPURef(simgraph, 0f0)
simulate!(simgraph, water, until)

seen      = adapt(viewgraph, water; wait = false)        # NEW: never waits for the simulation
viewframe = GPURef(viewgraph, Int32(0))
picture   = Image(viewgraph, RGBA{Float16}, 1920, 1080)
viewscene = app_scene(viewgraph, sceneclip, seen)
render!(viewgraph, picture, viewscene, viewframe; samples = 2)

canvas = MantleArray(editgraph, RGBA{Float16}, 1920, 1080)
shown  = ScenePicture(input(editgraph, picture; wait = false))           # NEW
shots  = app_clips(editgraph, clips, sceneclip => shown)
compose!(editgraph, canvas, shots)
draw!(editgraph, window, app_show_pipeline, (canvas,), 3)

Threads.@spawn while isopen(window)
    until[] = app_next_time(editor)
    run!(simgraph)
end
Threads.@spawn while isopen(window)
    k = viewframe[] = editor.frame
    poll!(viewscene, k)
    run!(viewgraph)
end
while isopen(window)
    k = editor.frame
    foreach(clip -> poll!(clip, k), shots)
    run!(editgraph)
end
```

Each loop takes the newest state right before its `run!`, so nothing piles up while the user
drags a slider.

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

## What the plan is missing

Proposals, none of them decided.

1. **A fast reader of a slow graph.** Today's rule: a run sees the last *submitted* run of
   the producer. The picture would wait for the simulation frame being computed, which can
   take seconds, and the window for the picture. Proposal: `input(g, a; wait = false)` sees the last
   *finished* run. Mantle keeps a spare copy (about 200 MB here) and all such inputs from one
   producer come from the same run. What is shown then depends on timing, so it is only for
   windows, never for an export.
2. **Loops in loops.** The contract describes one loop at a time. Writing every possible trip
   into the command buffer would be 1.9 million launches for one film frame: 64 steps with
   1000 launches and two solves of 200 trips with 70 launches. Proposal: a loop that contains a
   split loop is split too, one trip per submission.
3. **Background work next to a window.** `priority` promises nothing today. A submission of
   100 ms costs the window six frames. Proposal: while a graph with higher priority is in
   use, Mantle cuts lower ones into submissions of a few ms. A single launch that takes
   longer stays whole.
4. **Scratch sharing can stop the window.** By default graphs share scratch and then run one
   after the other. Without `share_scratch = false` the window waits for a whole simulation
   frame. Proposal: graphs of different priority never share, and the keyword goes.
5. **Functions that take a Graph or a Group.** `input(target, a)` and `adapt(target, x)` must
   take both, return an array of the same graph unchanged, and work for images, acceleration
   structures and GPURefs. Outputs are passed in, because only the caller knows whether they
   may be scratch.
6. **A length as flag.** `while_nonzero = length(rays)` saves a kernel and a GPURef per loop.

Unclear or wrong in the contracts:

- A flag computed inside the loop has no value before the first trip. Proposal: the first
  trip always runs, the flag decides about the next one.
- `free!(g)` during a long run. Proposal: it drops what was not submitted yet. This is also
  the way to stop after an interrupted `wait(g)`.

Known before, and needed here as well: a depth image filled from an array, adding to an array
past its length, many textures in one kernel, compiling before the first run, errors found on
the GPU, decoding and encoding in hardware.
