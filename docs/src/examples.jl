# Target API examples, not runnable integration tests.
# Julia pseudocode: app_* names are omitted application operations/kernels;
# named pipelines/data are supplied by the application, never extra Mantle entries.
# Mantle entry signatures are defined only in api.md.
using Mantle
using LinearAlgebra: mul!
using Random: rand!
using ColorTypes: RGBA
import KernelInterface as KI

# 1. A graph owns its arrays. Nothing runs without a graph.
function scale_kernel!(a, scale)
    i = KI.get_global_id().x
    i <= length(a) || return
    a[i] *= scale
    nothing
end

dev = Device()
single = Graph(dev)
a = MantleArray(single, ones(Float32, 1024))
A, B = MantleArray(single, A_cpu), MantleArray(single, B_cpu)
C = MantleArray(single, Float32, size(A_cpu, 1), size(B_cpu, 2))
dispatch!(single, scale_kernel!, (a, 2f0), length(a))
call!(single, mul!, C, A, B)                      # an operation, or recorded kernels
run!(single)
host_C = Array(C)                                 # waits for the run
# mul!(C, A, B) on MantleArrays throws and names call!. For direct calls use the arrays of
# KernelAbstractions backends, such as CuArray, without Mantle.

# 2. Persistent arrays keep their contents between runs.
g = Graph(dev)
positions = MantleArray(g, zeros(Float32, 3, 1024))  # initialized ONCE
velocity = MantleArray(g, ones(Float32, 3, 1024))
call!(g, broadcast!, +, positions, positions, velocity)   # runs on EVERY run!
run!(g)
run!(g)                                           # state accumulates; no implicit reset

# 3. Scratch is explicit and initialized each run where it is read.
tmp = MantleArray(g, Float32, 1024; scratch=true)
call!(g, fill!, tmp, 0f0)
app_accumulate_work!(g, tmp, positions)               # application operation
result = MantleArray(g, Float32, 1024)              # persistent result
call!(g, copyto!, result, tmp)
snapshot = call!(g, Array, result)
run!(g)
host_result = fetch(snapshot)                      # no GPU submission by fetch

# 4. The output of one graph is the input of another, including its GPU size.
other = Graph(dev)
values = input(other, result)
scaled = MantleArray(other, Float32, 1024)
call!(other, broadcast!, *, scaled, values, 0.5f0)
run!(g); run!(other)                              # other sees the result of this run of g
run!(other, values => cached_result)              # something else for one run, no new bake
free!(g)                                          # result stays: other still uses it
# input(other, tmp) throws: scratch does not outlive a run.

# 5. Groups hold operations. All arrays belong to the graph.
model_graph = Graph(dev)
state = MantleArray(model_graph, zeros(Float32, 512))
weights = MantleArray(model_graph, ones(Float32, 512, 512))
step = Group(model_graph, "model step")
work = MantleArray(step, Float32, 512; scratch=true)
recorded_work = call!(step, mul!, work, weights, state)
@assert recorded_work === work                    # mul! returns its destination
call!(step, broadcast!, (w, x) -> tanh(w + x), state, work, state)
repeat!(step, 8)
run!(model_graph)
delete!(model_graph, step)                        # weights have no node left: freed at the next run!

# 6. Nested FEM/Newton/Krylov regions retain library composition.
fem = Graph(dev)
u = MantleArray(fem, zeros(Float64, 3, 128))
running = GPURef(fem, Int32(1))
timestep = Group(fem, "timestep")
newton = Group(timestep, "Newton")
app_declare_newton_rhs!(newton, u)
dispatch!(newton, app_reset_count_kernel!, (running, Int32(1)), 1)
krylov = Group(newton, "Krylov")
residual = MantleArray(krylov, Float64, 3, 128; scratch=true)
app_declare_krylov_step!(krylov, u, running, residual) # writes this iteration's residual
r2 = MantleArray(krylov, Float64, 1; scratch=true)
call!(krylov, sum!, abs2, r2, residual)              # ordinary array, result stays on GPU
dispatch!(krylov, app_update_convergence_kernel!, (running, r2, 1e-12), 1)
repeat!(krylov, 100; while_nonzero=running)
linesearch = Group(newton, "line search")
app_declare_line_search!(linesearch, u)
repeat!(linesearch, 12)
repeat!(newton, 8)
repeat!(timestep, 4)
# FP64 is selected only where the compiler/device supports the required semantics.
# Solvers are consumer algorithms; Mantle owns only their regions/resources/order.

# 7. Device resizing publishes the logical size without a public metadata handle.
function publish_size_kernel!(output, computed_count)
    if KI.get_global_id().x == 1
        resize!(output, computed_count[1])
    end
    nothing
end
function consume_kernel!(output, input)
    i = KI.get_global_id().x
    i <= length(input) || return
    output[i] = input[i]
    nothing
end

particles = Graph(dev)
source = MantleArray(particles, Float32.(1:4096) ./ 4096f0)
active = MantleArray(particles, Float32, 0; capacity=4096)
out = MantleArray(particles, Float32, 4096)
app_compact!(particles, active, source, x -> x > 0.5f0) # application builder: checked scatter + final resize!
dispatch!(particles, consume_kernel!, (out, active), length(active))
active_snapshot = call!(particles, Array, active)                # records size + matching payload
run!(particles)
selected = fetch(active_snapshot)
selected_count = length(selected)                 # size of the same coherent snapshot
# length(active) is a GPUInt: the dispatch above follows it in every run and downloads
# nothing. Int(length(active)) would wait for the run. Capacity plans scratch.

# 8. A GPU view is created by ordinary device code.
function subrange_kernel!(out, parent, bounds)
    i = KI.get_global_id().x
    first, count = bounds[1], bounds[2]
    v = view(parent, first:first+count-1)
    i <= length(v) || return
    out[i] = v[i]
    nothing
end
# Multiple dispatches receive the same bound resources through prepared arguments.

# 9. Recompilation can change algorithms without changing persistent outputs.
# A mul! declaration retains its RegionNode recipe. Growth across a candidate's
# shape domain reselects and rebuilds workspace/commands together. Native handles
# recorded by value are refreshed/retired; there is no second backend graph walker.
resize!(state, 1024)
state[513:1024] = zeros(Float32, 512)              # initialize the newly exposed tail
copy!(weights, ones(Float32, 1024, 1024))           # explicit replacement weights
resize!(work, 1024)                                # mul! initializes all scratch each iteration
run!(model_graph)                                  # one coherent shape change, then replay
# Unchanged state prefix survives; shape-invalid calls report their origin.

# 10. Conditional shadow updates include the clear and preserve skipped output.
frame = Graph(dev; priority=1, share_scratch=false)
shadow = Image(frame, Float32, 1024, 1024)         # persistent depth image
dirty = GPURef(frame, true)
update_shadow = Group(frame, "shadow update")
clear!(update_shadow, shadow, 1f0)
draw!(update_shadow, shadow, shadow_pipeline, shadow_args, shadow_count)
when!(update_shadow, dirty)
dispatch!(update_shadow, app_clear_flag_kernel!, (dirty,), 1)
# Active path removes stale depth then redraws; inactive path preserves shadow.
# Core chooses native control or conditional clear draws, not consumer branches.

# 11. GPU-driven culling builds a bounded indirect command array.
commands = MantleArray(frame, DrawCommand, 0; capacity=10000)
app_cull_commands!(frame, commands, meshes, camera)    # publishes resize!(commands,n)
draw!(frame, attachments, raster_pipeline, draw_args, commands;
      count=length(commands), indices=index_array)
# Each command carries counts and offsets. Execution sets bound any GPU-selected
# program/resource choices; generated commands cannot introduce hidden resources.

# 12. Same-graph geometry writes are followed by a derived update before tracing.
rays = Graph(dev)
vertices = MantleArray(rays, initial_vertices)
faces = MantleArray(rays, initial_faces)
blas = BLAS(rays, vertices, faces)
tlas = TLAS(rays)
push!(tlas, blas, instance_transform)
app_deform!(rays, vertices)
trace!(rays, ray_program, tlas, trace_args, (1920, 1080))
# No manual refit call is needed to repair the deform -> trace ordering.
# A later failed stage cannot clear dirty geometry before its matching build.

# 12b. The same alpha/intersection functions serve queries and logical programs.
function app_alpha_ok(hit, ray, scene)
    app_alpha_sample(scene, hit, ray) >= 0.5f0
end
function app_sphere_intersections(report, candidate, scene)
    # Domain helper returns finite roots and Float32 UVs, including near AND far.
    # The object ray is already transformed; do not transform/normalize it again.
    for (t, u, v) in app_sphere_roots(candidate.objectray, candidate.primitiveid, scene)
        report(t, (UInt32(candidate.primitiveid), u, v, 1f0)) || return nothing
    end
    nothing
end
sphere_attributes = Tuple{UInt32,Float32,Float32,Float32}
hit_functions = HitFunctionTable((
    TriangleHitGroup(app_shade_triangle; any_hit=app_alpha_ok),
    ProceduralHitGroup(app_sphere_intersections, app_shade_sphere;
                       any_hit=app_alpha_ok, attributes=sphere_attributes),
))
# app_shade_*(hit, ray, payload, scene) -> the declared payload type.
# Geometry count is runtime data, not a tuple type carrying scene topology.
geometry = [TriangleGeometry(vertices, faces), ProceduralGeometry(sphere_bounds)]
mixed_blas = BLAS(rays, geometry)
query_scene = TLAS(rays)
range = push!(query_scene, mixed_blas, instance_transform; hitgroup=(1, 2))
function app_query_kernel!(out, accel, table, origins, directions, scene)
    i = KI.get_global_id().x
    i <= length(out) || return
    # Nothing attributes by default: this result needs only IDs/distance/barycentrics.
    out[i] = rayquery(accel, origins[i], directions[i], (scene,); hitgroups=table)
    nothing
end
# Typed procedural result from the shorthand, using a sphere-only accel:
function app_sphere_query(origin, direction, accel, scene)
    h = rayquery(accel, origin, direction, (scene,);
                 intersect=app_sphere_intersections, accept=app_alpha_ok,
                 attributes=Tuple{UInt32,Float32,Float32,Float32})
    if h.hit
        app_consume_sphere_attributes(hitattributes(h), scene) # concrete tuple
    end
    nothing
end
# A mixed query with non-Nothing result attributes supplies a capture function
# normalizing both triangle and procedural candidates into one declared schema.
program = RayTracingPipeline(raygen=app_raygen, hitgroups=hit_functions,
                             miss=(app_miss,), payload=NTuple{3,Float32}, maxdepth=2)
# app_miss(ray,payload,scene) -> NTuple{3,Float32}; raygen receives scene explicitly.
trace!(rays, program, query_scene, (scene_data,), (1920, 1080))
# No device/backend branch. Shared selection chooses query/typed dispatch or an
# eligible native program; Hikari's existing wavefront kernel need not use program.

# 13. Explicit RNG state survives replay/recompile.
stochastic = Graph(dev)
rng = RNG(stochastic, 1234)
noise = MantleArray(stochastic, Float32, 1024)
call!(stochastic, rand!, rng, noise)
# run!(stochastic) advances this stream; Random.seed! explicitly resets it.
# Private tuning state never consumes rng, and queue placement selects no RNG.

# 14. Arrays of KernelAbstractions backends enter a graph as inputs.
function doubled(dev, foreign_array)              # e.g. a CuArray
    graph = Graph(dev)
    source = input(graph, foreign_array)
    result = MantleArray(graph, eltype(foreign_array), size(foreign_array)...)
    call!(graph, broadcast!, *, result, source, 2f0)
    graph, result
end
# The graph keeps foreign_array alive while a node or a submitted run uses it. Mantle
# never frees or moves it. A resize beyond its allocation is an error.

# 15. Image views carry resource/format/subresource information.
texture = Image(g, RGBA{Float32}, 128, 128, 64; mips=4)
mip = view(texture; mip=2)                       # second Julia mip; native level 1
# KI.imagestore!/imageload/imageatomic! are planned typed intrinsic families;
# sample(mip, sampler, coords) selects only a qualified format/dimension path.
# Existing 2-D sampling support is not evidence for all these new paths.

# 16. Dynamic graph readbacks use the public Graph lifecycle.
# A request includes warmup if that is the next run; rearm before each wanted run.
# Repeated fetch returns the same captured snapshot, never the newest device state.
read_graph = Graph(dev)
dynamic = MantleArray(read_graph, Float32, 0; capacity=1024)
app_produce_dynamic!(read_graph, dynamic)
future = call!(read_graph, Array, dynamic)
run!(read_graph)
values = fetch(future)
# After run!, Array(dynamic) is the ordinary blocking snapshot of accepted work.
next_future = Readback(future)                   # bind next execution
run!(read_graph)
free!(read_graph)
next_values = fetch(next_future)                  # submitted future retains snapshot

# 17. Two GPUs: one graph per device, connected by an input.
front, back = Graph(first_gpu), Graph(second_gpu)
hidden = app_layers!(front, front_layers)         # graph builder, returns its last array
passed = input(back, hidden)                      # other device: Mantle copies after each run of front
app_layers!(back, back_layers, passed)
run!(front); run!(back)                           # both return at once
# call!(graph, copyto!, dst, src) is the explicit form of the same copy. Arithmetic on
# arrays of two devices is an error.

# 18. Windows have one presenting graph and separately retired presentation.
window = Window(dev, 1280, 720)
presenting = Graph(dev)
color = Image(presenting, RGBA{Float32}, window; scratch=true)
clear!(presenting, color, (0f0, 0f0, 0f0, 1f0))
draw!(presenting, window, frame_pipeline, (color,), 6) # final window draw establishes presenting graph
frame_snapshot = call!(presenting, Array, window)   # after final writer, before present
run!(presenting)
frame_pixels = fetch(frame_snapshot)               # no future-frame wait or new submission
# Resize within capacity refreshes native generations/recordings. Beyond it
# recompiles while persistent resources survive. Rendering tokens are not WSI fences.

# 19. Training on 192 GB of vectors with a 24 GB card: one graph, one run!.
training = Graph(dev)
centers = MantleArray(training, start_centers)
labels  = MantleArray(training, Int32, nvectors)
changed = MantleArray(training, Int32, nvectors)

pass  = Group(training, "pass")
order = fetch(iteration(pass)) do p
    shuffle(windows)                              # a Vector, only other blocks can use it
end

win   = Group(pass, "window")
rows  = MantleArray(win, Float32, 96, 8192; scratch=true)   # one instance per trip
first_row = fetch(order, iteration(win); writes=rows) do order, i, rows
    app_read_rows!(file, rows, order[i])          # rows is a CPU Array in here
    first(order[i])                               # an integer, usable by kernels
end
dispatch!(win, app_assign_kernel!, (labels, changed, rows, centers, first_row), size(rows, 2))
app_update_centers!(win, centers, rows, labels)   # graph builder, its Group under when!
repeat!(win, length(windows))

again = fetch(call!(pass, sum, changed)) do n
    n > 0 && time() < deadline
end
repeat!(pass, 20; while_nonzero=again)

run!(training)                                    # returns at once
wait(training)                                    # throws if a block failed
result_labels = Array(labels)

# 20. Writing results to disk while the simulation goes on.
sim = Graph(dev)
pos = MantleArray(sim, initial_positions)
onestep = Group(sim, "step")
app_step!(onestep, pos)
fetch(call!(onestep, Array, pos), iteration(onestep)) do data, i
    i % 10 == 0 && app_write(file, i, data)       # copies every step; put it in a when! Group to copy less
end
repeat!(onestep, 10_000)
run!(sim); wait(sim)
