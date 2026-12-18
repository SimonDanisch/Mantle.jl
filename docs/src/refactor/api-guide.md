# Mantle API: target design and implementation

Mantle provides one Julia GPU API for compute, recorded submissions, GPU control
flow, rasterization, ray tracing and resource management across hardware families.
Applications express work and dependencies; shared core selects implementations
from enabled device/compiler capabilities. Backend-specific application branches
and duplicated backend algorithms are forbidden.

This is the consolidated **target API**, including the new RT/memory contracts.
It is not an implemented/qualified release. All code is Julia pseudocode;
`app_*` functions and supplied data/programs are application code. Examples are
independent fragments. Implementation helpers are private sketches, not extra
public API. Exact signatures: [api.md](api.md); protocols:
[execution-contracts.md](execution-contracts.md); execution/status:
[recording-plan.md](recording-plan.md), [refactor-ledger.md](refactor-ledger.md).

## 1. Devices, arrays and lifetime

A graph owns its arrays. Groups order operations; they own no arrays. Lifetime is an
explicit property: persistent by default, or scratch.

```julia
dev = Device()                          # devices() enumerates available devices
g = Graph(dev)
a = MantleArray(g, initial_data)         # persistent, initialized once
b = MantleArray(g, Float32, 1024)        # also persistent
work = MantleArray(g, Float32, 1024; scratch=true)
v = view(a, 1:16)                        # shares storage; retains view geometry

weights = MantleArray(g, mmapped_weights; readonly=true)   # may exceed the card
model = adapt(g, cpu_model)              # moves the arrays inside a struct into g
```

Persistent contents survive runs, edits and recompiles. An array is freed when the last
node that uses it is deleted, without waiting for the garbage collector. There is no
`free!(a)`. `free!(g)` or losing the last reference to `g` deletes all of its nodes.
`free!(g)` also stops a run: nothing more is submitted, and it returns when the GPU is done with
what it already has. Call `wait(g)` first to let the run finish.

Scratch is undefined until initialized on each relevant run/path; scratch-with-data
initializes at every owning region invocation. A helper may return a scratch
handle/view for further same-graph declarations, but data cannot escape its run.
Scratch of a repeated Group belongs to one trip.

`readonly=true` keeps the data you pass as the source, so do not change it. Mantle may
drop the GPU copy and load it again. `unified=true` requests an
eligible memory class; it does not remove synchronization requirements.

The contents can be read and set from the host at any time: `Array(a)`,
`copyto!(host, a)`, `a[r] = data`, `copy!(a, data)`, `resize!`, `length(a)`.

### Graphs use each other's arrays through inputs

```julia
points = input(render, positions)                 # positions belongs to the graph sim
frame  = input(render, RGBA{N0f8}, 1920, 1080)    # given to every run

run!(sim)
run!(render, frame => cached[17])                 # sees the result of this run of sim
run!(render, frame => cached[18], points => old)  # other arrays, no new bake
```

Mantle orders the runs on the GPU and copies only between devices. If `sim` is freed,
`positions` stays as long as `render` uses it. Two GPUs, a preview and an export of the
same project, or several sessions of one model are separate graphs connected this way.

All graphs of a device share its memory. If they do not fit together, Mantle moves the
array that is needed again last to system memory, also within one run.

## 2. Putting work into a graph

`call!` puts a Julia function that runs GPU code into a graph. `dispatch!` and `draw!` add
single launches.

```julia
g = Graph(dev; profile=true)
step = Group(g, "step")
call!(step, mul!, C, A, B)                # returns what mul! returns: C
call!(step, broadcast!, tanh, C, C)
dispatch!(step, app_kernel!, (C, params), size(C))
run!(g)                                 # compile/bake if needed, then submit
run!(g)                                 # replay; no implicit persistent-state reset
cpu_C = Array(C)                         # waits for both runs
```

| `call!` does | When |
|---|---|
| use a launcher, which may offer several variants | a package wrote one (`mul!`, `sum!`, sort, ...), usually around the original kernels |
| run the function once and keep the kernels it starts | any other KernelAbstractions/GPUArrays code |
| run the function between two submits in every run | it reads GPU values on the CPU or calls a vendor library |

`submissions(g)` shows the last kind, because it costs a round trip. `mul!(C, A, B)`
directly on Mantle arrays is an error. Code that does not want a graph uses `CuArray`,
`ROCArray` or another KernelAbstractions array, and `input(g, x)` brings one in.

A domain builder is a normal construction-time function, called directly:

```julia
physics = Group(g, "physics")
PrintSim.step!(physics, world, state, dt)  # emits nodes; not call!(..., step!, ...)
# Same principle for DNN emitters, renderer and decoder graph builders.
```

One `call!` validates/publishes atomically. A multi-call Julia
builder is not implicitly a transaction; it prevalidates/cleans up its contribution
on failure. `delete!(g,group)` and `sort!(group;...)` edit containers. A failed
compile never permits execution of stale incompatible bindings.

### Data from the CPU: write, then run

Write an array or a `GPURef` at any time. The next `run!` uses it. Runs that were submitted
before do not see it.

```julia
positions = MantleArray(g, Point3f, n)
camera    = GPURef(g, firstcamera)
for k in frames
    positions[:] = newpositions(k)          # copied at the call, so reuse your own array
    camera[] = newcamera(k)
    run!(g)                                 # does not wait for this frame
end
wait(g)
```

- Take the newest state right before `run!`, in the task that calls it. RayMakie asks Makie's
  ComputePipeline what changed and writes only that, so updates do not pile up and
  everything in a frame belongs together.
- A write never waits. If nothing runs, a new write replaces the waiting ones it covers.
- `run!` waits when the CPU is too far ahead. `Graph(dev; ahead=2)` allows two unfinished runs.
- A loop that needs new CPU data in every trip is a Julia loop like this one. This is also how
  you train on a dataset that does not fit on the card. Everything else is a `repeat!`
  inside the graph. A list of numbers known in advance, such as step sizes, is an array that
  the kernel indexes with `iteration(group)`.

### Results to the CPU: fetch blocks

```julia
fetch(call!(g, Array, picture), frameno) do picture, k     # frameno is a GPURef
    encode(writer, picture, k)              # on another thread, does not stop the GPU
end
again = fetch(call!(solve, sum, residual)) do r
    r > tolerance                           # decides about the next trip
end
repeat!(solve, 200; while_nonzero=again)
```

Mantle calls the function once per run, or once per trip of the loop its values come from,
when the results have arrived. It can return a flag for `when!` and `repeat!` and nothing
else, so nothing travels to the CPU and back by accident. What the GPU computes and needs
again, such as the next token of a language model, stays on the GPU. `wait(g)` throws if a
block failed.

### Compiling ahead, and errors in kernels

```julia
tracer = Graph(dev)
app_declare_tracer!(tracer, scene)          # nothing is submitted
ready = Threads.@spawn compile!(tracer)     # the window's graph keeps its frame rate

function app_step!(x, dt)
    i = KI.get_global_id().x
    isfinite(x[i]) || error("the simulation broke")
    x[i] += dt
end
```

`compile!(g)` does everything the first `run!` does before it submits, in any task. After
it `peakbytes(g)` is known and `run!(g)` starts at once. Build the graph in the same task:
more than half of the cost of a new kernel is paid when its node is declared.

An `error(...)` in a kernel ends that invocation. The next `wait(g)`, `fetch` or `run!(g)`
throws with the node, the source line, the message and the index of the element, and
nothing more of that graph is submitted. Other graphs go on. Only the first error of a
graph is kept. A `repeat!` loop on the GPU stops at the trip after it. The error is thrown
once; then the graph runs again, for example after a `resize!` of a list that was full.

Indexing checks bounds, as on the CPU, and a failed check is such an error. Write
`@inbounds`, or `@kernel inbounds=true`, where a kernel must not pay for it.

## 3. GPU control, parameters and reductions

```julia
active = GPURef(g, Int32(1))
solve = Group(g, "solve")
dispatch!(solve, app_reset_active!, (active,), 1)
iterations = Group(solve, "iterations")
r2 = MantleArray(iterations, Float32, 1; scratch=true)
app_declare_solver_iteration!(iterations, state, residual)
call!(iterations, sum!, abs2, r2, residual)
dispatch!(iterations, app_check_convergence!, (active, r2, tolerance), 1)
repeat!(iterations, 100; while_nonzero=active)
```

`sum!` returns its ordinary device destination; the next kernel reads `r2[1]`.
Default initialization overwrites it, including the empty sum identity.
`init=false` reads/accumulates its initialized previous contents. The loop then stops
without the CPU. If the decision needs the CPU, `while_nonzero` takes the result of a
`fetch` block instead, at the price of a round trip.

A flag on the GPU is tested before every trip, also the first, so set it before the loop in
every run. The flag of a `fetch` block inside the loop has no value yet at the first trip, which
therefore always runs. `while_nonzero=length(rays)` runs while an array is not empty.

`repeat!` is bounded and nestable, resetting child control at the specified
parent invocation. `iteration(group)` is a typed GPU-loop-index placeholder within
its lexical descendants. `when!(group,flag)` samples/latches its condition once at
entry: changing the flag inside does not disable later nodes of that invocation.
Single-launch conditional/repeat forms are conveniences over the same regions.

A host `GPURef` assignment schedules a value snapshot/store; it does not patch an
in-flight recording. Arrays remain explicit arguments. A parameter is safely
variable only if **all** derived setup tracks it: changing PrintSim's `dt` alone
cannot refresh a timestep-dependent coarse factorization.

## 4. GPU lengths, views and growth

`length`/`size` are the only size queries. The size lives on the GPU, so on the CPU they
return a `GPUInt <: Integer`. Use it like any integer:

- As a launch size or kernel argument it follows the array in every run, also after
  `cld(length(a), 64)` and similar. The kernel receives an `Int`.
- `if length(a) > 3`, `Int(length(a))` or printing reads it. This waits only if a kernel
  wrote the size. `Int(length(a))` keeps its value, whatever happens to the array later.
- `GPUInt(counts, 3)` is the third entry of an integer array.
- A method typed `::Int` or `::Dims` does not accept it. Use `::Integer`, or pass `Int(n)`.

`capacity(a)` is an `Int` the CPU always knows, and sizes scratch. Give `capacity=` when a
kernel writes the size of the array (compaction, contact lists, draw commands), because the
GPU cannot allocate, or when runs bring inputs of different sizes. Otherwise leave it out;
`resize!` from the CPU grows the storage by itself.

```julia
active = MantleArray(g, Float32, 0; capacity=4096)
app_compact!(g, active, particles, app_predicate) # application graph builder
dispatch!(g, app_consume!, (active,), length(active))

function app_publish_count!(a, count)
    if KI.get_global_id().x == 1
        resize!(a, count[1])              # device metadata write; no allocation
    end
end

function app_subrange!(out, parent, bounds)
    first, count = bounds[1], bounds[2]
    local_view = view(parent, first:first+count-1)
    app_consume_view!(out, local_view)
end
```

Device `resize!` stays within prepared backed capacity, changes the publishing
invocation's local root descriptor and supplies later dependent dispatches. Other
invocations retain entry snapshots; it is not a grid barrier. Views cannot resize.
The application compaction builder emits flags → scan → checked scatter → count
publication, including zero; this is not an additional Mantle operation.

A kernel in which every invocation may add elements uses `push!`:

```julia
contacts = MantleArray(g, Contact, 0; capacity=4n)
function app_collide!(contacts, bodies)
    i = KI.get_global_id().x
    for j in app_neighbours(bodies, i)
        app_touch(bodies, i, j) && push!(contacts, Contact(i, j))
    end
end
dispatch!(g, app_collide!, (contacts, bodies), length(bodies))
dispatch!(g, app_resolve!, (bodies, contacts), length(contacts))
```

`push!` into a full array is a kernel error, so nothing is dropped silently.
`i = reserve!(a, n)` takes `n` slots at once and returns 0 when they do not fit; the kernel
then decides itself. The order of the elements is not specified. Use the compaction above
when the order matters. Several lists in one array keep a counter array and launch with
`GPUInt(counts, i)`.

Host `resize!` can grow storage; it preserves the ordered old logical prefix,
including a GPU-written extent, not stale host-requested dimensions. New elements
need initialization. `copy!(a,data)` atomically discards/resizes/stores; equal-size
view copies preserve mapping. Shrinking retains capacity for later reuse; explicit
array-backing trimming is outside the initial public API.
Capacity is a usable backing bound, not virtual reservation or resident-byte stats;
deferred/evicted storage must be backed before publishing a GPU descriptor.

## 5. Inputs, snapshots and output lifetime

```julia
tokens[:] = next_tokens_cpu              # queued, the next run uses it
result = call!(g, Array, output)         # declare position; every run copies here
run!(g)
value = fetch(result)                    # this run's snapshot; submits no work
run!(g)
next_value = fetch(result)               # the next run's snapshot
```

To copy only in some runs, declare the position in a `when!` Group with a fetch block,
or read `Array(output)` between runs.

Recorded host-source `copyto!` captures host bytes at declaration; replay does not
watch the original host array. Device-source copies read their graph-position
source. `Array(a)` reads the state after all submitted runs and host stores; it
never runs a graph. Graph-position snapshots capture matching payload and logical
size. Inside `repeat!` and `when!` a `fetch` block receives them, once per trip.

Every run copies at a declared position, warmup included. `fetch(future)` returns the
snapshot of the last submitted run, and the same CPU array until the next run. The Graph
keeps no chain of old results; memory follows the arrays callers hold and bounded
staging. Compatible recompiles preserve output IDs; the last submitted snapshot survives
graph teardown. After a skip or failure before copy acceptance `fetch` throws; an accepted
copy retains its token/storage despite a later unrelated failure.

## 6. Ray tracing

Ray tracing is a function you call in a kernel. There are no ray tracing pipelines, hit
groups or shader binding tables.

```julia
geometry = [TriangleGeometry(vertices, faces), ProceduralGeometry(bounds)]
blas = BLAS(g, geometry)                  # single-geometry convenience forms exist
tlas = TLAS(g)
instances = push!(tlas, blas, transforms)

tlas[instances] = new_transforms
visible!(tlas, instances, true)
# Also: opaque!(tlas, instances, false), delete!(tlas, instances).
```

`rayquery(tlas,o,d,args;...)` returns the closest accepted hit; `anyhit=true` takes any
accepted hit and may stop early. Hit IDs are logical and one-based. A miss has
`hit=false`; the direction is not normalized for you.

```julia
struct SurfaceAttributes
    uv::NTuple{2,Float32}
    normal::NTuple{3,Float32}              # object space in this example
end
app_alpha_ok(hit, ray, scene) = app_alpha(scene, hit, ray) >= 0.5f0

function app_intersect(report, candidate, scene)
    # candidate exposes logical IDs, worldray/objectray and instance transforms.
    for (t, uv, normal) in app_roots(candidate.objectray, candidate, scene)
        candidate.objectray.tmin <= t <= candidate.objectray.tmax || continue
        report(t, SurfaceAttributes(uv, normal)) || return nothing
    end
    nothing
end
app_triangle(hit, ray, scene) = app_surface(scene, hit)::SurfaceAttributes

hit = rayquery(tlas, origin, direction, (scene,);
    accept=app_alpha_ok, intersect=app_intersect,
    attributes=SurfaceAttributes, capture=app_triangle)
blocked = rayquery(tlas, origin, direction, (scene,);
    accept=app_alpha_ok, intersect=app_intersect,
    attributes=SurfaceAttributes, capture=app_triangle,
    anyhit=true, tmax=light_distance).hit
```

| Function | Contract |
|---|---|
| `accept(hit,ray,args...)` | Pure Bool filter. Runs before a hit is taken, so rejecting a near one keeps the far one. |
| `intersect(report,candidate,args...)` | Reports zero or more hits in a procedural box; returns nothing. |
| `capture(hit,ray,args...)` | The attributes of a triangle hit, which only has barycentrics. |

`report` returns whether to continue, not whether the hit was accepted. The functions write
nothing, and how often and in which order they run is not specified. Object rays are
already transformed once and must not be normalized. `hitattributes(hit)` reads the
attributes; without `attributes=` there are none and they cost nothing.

Materials are ordinary code. `hit.customindex` and `hit.geometryid` index your own arrays.
A renderer writes its hits into one queue per material and shades each queue with its own
dispatch, as Hikari does:

```julia
dispatch!(g, app_trace!, (queues, tlas, rays, scene), length(rays))
for (material, queue) in pairs(queues)
    dispatch!(g, app_shade!, (film, queue, material, scene), length(queue))
end
```

`Raycore.transparent_hits(tlas,ray,mask,Val(N),limit)` records the nearest N hits of
instances pushed with `opaque=false`, for shadows through cutouts and other see-through
surfaces.

## 7. Acceleration-structure memory

Geometry edits trigger the required derived work before the first query/trace,
even in the same segment. `build!(as)` schedules a full build; explicit
`build!(target,as)`/`refit!(target,as)` declare work. Refit is used only when creation
flags, topology/activity, native bounds and update rules permit it.

| Event | Shared core policy |
|---|---|
| Input growth/topology/count change | Query full native build signature; rebuild/reallocate where required. Spare source capacity alone does not authorize refit. |
| Native replacement/BLAS relocation | Publish readiness; repair parent TLAS references; preserve old child/member generations for their users. |
| Build/update scratch | Per-operation arena/temp workspace; alias only after all users finish. No permanent max-sized scratch per BLAS. |
| Shrink | Keep capacity by default. `compact!(as)` explicitly requests native compaction/smaller rebuild, with possible size checkpoint. |
| Pressure/release | Retire safe cached bindings; reconstruct from retained geometry. Never restore opaque AS bytes by ordinary memcpy. |

AS native byte size differs from geometry capacity. Account storage, native opaque
objects, scratch, tables, overlapping generations and bounded caches once. Admit
replacement/compaction **peak** memory before dropping old storage. Compaction can
change future refit eligibility. Failures preserve old usable generations before
acceptance; accepted prefixes retain their tokens. Each native binding tracks its
own accepted versions/builtcount. A BLAS or TLAS goes with the last node or TLAS that
uses it, like an array.

## 8. Images, raster and GPU-generated work

```julia
frame = Graph(dev)
pipeline = GraphicsPipeline(vertex=app_vertex, fragment=app_fragment,
    depth=DepthLess(), stencil=StencilOff())
color = Image(frame, RGBA{Float32}, width, height; scratch=true)
depth = Image(frame, Float32, width, height; scratch=true)
clear!(frame, color, (0f0, 0f0, 0f0, 1f0))
clear!(frame, depth, 1f0)
draw!(frame, (color, depth), pipeline, draw_args, vertex_count)

texture = Image(frame, RGBA{Float32}, 128, 128, 64; mips=4)
mip = view(texture; mip=2)                # Julia indices, native conversion internal
sampler = Sampler(filter=:linear, address=:clamp)
# Inside device code: sample(mip, sampler, coordinates).
```

Images are persistent by default; scratch is explicit. Subresource views include
mip/layer/ranges/aspect and share ownership. Sampling, storage loads/stores/atomics,
format/filter rules and KI intrinsics are individually capability/compiler-gated.
Shader vertex/instance indices are one-based. Draw index buffers are zero-based
UInt32 wire data; ordinary one-based BLAS face indices are converted by core.
`Sampler` is an immutable value. `GraphicsPipeline`/`MeshPipeline` describe stages,
blend/depth/stencil/topology and typed IO. Unsupported raw features diagnose;
qualified shared candidates must preserve requested semantics.

`copyto!(image, hostdata)` uploads at any time; `call!(g,copyto!,dst,src)` copies in the graph.
MSAA color resolve is explicit; depth/stencil needs a qualified mode. Snapshotting
multisampled storage requires resolution first. Conditional shadow updates group
**clear and redraw** together; a skipped region preserves existing pixels.

```julia
commands = MantleArray(frame, DrawCommand, 0; capacity=10000)
app_declare_culling!(frame, commands)       # writes records + publishes logical size
draw!(frame, attachments, pipeline, args, commands;
    count=length(commands), indices=indices)

```

DrawCommand is a typed semantic record; core owns its wire layout and bounds checks. A
command changes counts and offsets, never the pipeline or its resources. Work with several
possible programs is one launch per program. Cooperative/matrix/cluster and
shared-memory requirements feed common eligibility; no invented vendor flags or
per-backend consumer implementation is required.

## 9. Windows and frame capture

```julia
window = Window(dev, width, height)
frame = Graph(dev)
draw!(frame, window, display_pipeline, display_args, 6)
pixels = call!(frame, Array, window)        # after last writer, before present; copies every frame
run!(frame)
image = fetch(pixels)

# A screenshot now and then: a when! Group, so the other frames copy nothing.
wanted = GPURef(frame, false)
shot = Group(frame, "screenshot")
when!(shot, wanted)
fetch(call!(shot, Array, window)) do image
    app_save(image)
    nothing
end
wanted[] = true
run!(frame)
wanted[] = false
```

An app that draws into its own Image and shows that reads `Array(image)` between runs.

A window has one presenting graph. `Array(window)` rejects instead of waiting for
an unsubmitted future frame. After a skipped/minimized/closed attempt without an accepted
copy `fetch` throws. Accepted copies follow normal prefix semantics; pixels do
not prove presentation completion. WSI retirement is independent of GPU tokens.
`resize!(window,w,h)` changes requested extent; generations/recordings refresh as
needed. Persistent window-sized images do not promise preserved pixels on resize.
Picking captures matching ID/depth/color and immutable frame extent/pixel scale/
plot map. A small ROI uses a view/copy or extraction kernel, not forced full-frame
readback. The Makie adapter performs its documented CPU layout conversion once.

## 10. Foreign storage and multiple devices

```julia
a = input(g, cuarray)                     # no copy; also possible per run
# call!(g, app_vendor_fft!, a)            # lends a to vendor-library code in every run

front, back = Graph(first_gpu), Graph(second_gpu)
hidden = app_layers!(front, front_layers)
app_layers!(back, back_layers, input(back, hidden))   # copied after each run of front
collective!(back, communicator, +, send, receive)
```

Import retains the actual external allocation, generation, readiness and owner;
never infer identity from pointer equality alone or pool-free foreign memory.
Canonical byte hazards/readonly/lease restrictions are shared, while independent
logical headers keep their own shapes/units. `input(g, a)` of a Mantle array shares its GPU
size; reimporting a vendor header captures that header's geometry. Exporting a
vendor view may require a coherent size checkpoint; zero-copy is not zero-sync.
An arbitrary callback is conservatively read/write; readonly requires qualified
effects. No lock spans vendor code; stream completion closes the lease.

Only inputs, explicit transport and collectives permit different devices; ordinary mixed-
device arithmetic rejects. Peer/native or visible staged-host candidates share
one snapshot/order/ownership protocol.
Collectives require matching participants/sequences and consistent failure handling.
Video/DPB and GL/external-image adapters use the same declared resources and explicit
readiness/completion leases; their existing integration gates remain necessary,
not extra decoder APIs invented by this guide.

## 11. RNG, diagnostics and application boundaries

```julia
rng = RNG(g, 1234)
call!(g, rand!, rng, noise)                # explicit stream advances per execution
Random.seed!(rng, 1234)                   # explicit reset
submissions(g); timings(g)                # graph/queue/host-cut/sample information
naivebytes(g); peakbytes(g)               # scratch before/after aliasing
# Graph(dev; policy=Compact())            # another node order; smaller peak for some graphs
reserved(dev); mapped(dev); budget(dev)
# tune!(dev, mul!, C, A, B; check=app_reference)  # private trial state, not live data
```

Skipped work does not advance RNG; tuning uses private state/copies and independent
correctness checks. No tuning/probing occurs in baked replay. Statistics distinguish
resident/reserved/virtual/imported/opaque and pending-retirement bytes.
Core reclaims eligible empty allocator caches automatically; cache trimming is a
private implementation/test helper, absent from the supported consumer API.

DNN/LLM/solver/rendering libraries own domain strategies. Sparse composites declare
layout, index width/base, duplicates, symmetry and coherent live counts. Qualified
`mul!`/`ldiv!` definitions or direct builders support matrix-free/preconditioner
paths. LLM page tables/scales/cache leases are ordinary declared resources, not a
backend allocator; contiguous cache growth is not proof of paged attention. AD
operates on numerical definitions/forward-backward emitters, not `run!` bookkeeping;
saved cross-run activations are persistent, same-run ones may be scratch.

## 12. Implementation sketch: one engine, thin native encoding

Private pseudocode; these are the common implementation boundaries:

```julia
struct MantleArray{T,N,D<:Device} <: AbstractGPUArray{T,N}
    graph::Graph{D}                     # the owner
    state::ArrayState                   # logical header + canonical allocation owner
    view::Union{Nothing,ArrayView{N}}
end

# What a package can define for a function. Without a definition call! records the function;
# mul! is then the one of GPUArrays, with its kernels.
operation(f, args...; kw...) = nothing

function call!(target::Union{Graph,Group}, f, args...; writes=nothing, kw...)
    op = operation(f, args...; kw...)
    op === nothing || return addnode!(target, op)          # returns the operation's output
    recorded = record(target, f, args; kw...)              # runs f once on tagged arrays
    recorded isa NotRecordable || return recorded
    addnode!(target, OutsideSubmit(f, args, writes, kw))   # runs between two submits
end

# In MantleBLAS: what to compute, and every way that is legal for these facts.
struct MatMul{TC,TA,TB} <: Operation
    C::TC; A::TA; B::TB
end
operation(::typeof(mul!), C, A, B) =                       # also checks shapes and aliasing
    supported(C, A, B) ? MatMul(C, A, B) : nothing         # nothing: GPUArrays' mul! is recorded
struct Tiled; tile::Int; end
variants(op::MatMul, facts) = (Tiled(16), Tiled(8))        # best guess first
launches(v::Tiled, op::MatMul, scratch) =
    (Launch(tiled_matmul_kernel!, (op.C, op.A, op.B, Val(v.tile)), size(op.C)),)

# Mantle picks while baking. Full rules: execution-contracts.md §9, "Kernel variants".

function compile(g)
    ir = snapshotspecification(g)
    materialize_regions!(ir)             # common capability/cost selection
    normalizecontrols!(ir)               # preserve structure until encoding chosen
    lower_command_recipes!(ir)
    ensurebuilds!(ir)                    # geometry versions -> derived work
    prepare_metadata!(ir)                # resize writers -> later descriptors
    dependencies!(ir)                    # canonical byte/header effects, one DAG
    schedule!(ir)
    liveness!(ir); place!(ir); sharing!(ir)
    revalidate_schedule!(ir); barriers!(ir); submissions!(ir)
    record!(ir)                          # native encoding; no policy/graph walking
end
```

Mantle picks a variant while baking, with the final loop and memory requirements. Replay
runs only baked commands.

Operations keep stable output
roots; growth replaces the launches and scratch of the chosen variant. Reuse
upstream GPUArrays/KA/other bodies rather than copy them. Code-owned Julia dispatch,
not a mutable registration service, extends known operations. Types encode device,
elements/rank and bounded ABI/program distinctions; graph sizes, resource IDs,
instance counts and dynamic extents remain values. Typed barriers stop cold
heterogeneous storage before hot packing/encoding/numerical loops.

The core DAG includes every internal prepare/copy/build. Aliasing waits for **all**
maximal old users, not the last node in one topological order. Captures and indirect
resources enter the same hazards/holds. Native methods report immutable facts,
allocate/bind supplied objects and encode chosen commands; no duplicate scheduler,
allocator, graph walker, tuning or traversal policy per backend. For example:

```julia
# Native provider implementation, after core has sized/placed/frozen the command:
emitbuild!(builder, node, cmd::CompiledBuild, deps) =
    _encode_native_build!(builder, cmd, deps)
# It must not select Build/Update, allocate scratch, walk nodes or wait here.
```

The same boundary covers native allocation/size facts, submission, image/AS copies,
query/table operations and presentation. Required verbs exist for enabled paths;
unsupported capability families need no dummy methods.

`run!` returns Submitted/Skipped after accepting/skipping work; submission is not
completion. It prepares, claims, submits and publishes each accepted prefix. It updates
resource tokens/dirty versions before unlocking, even if a later stage fails.
Same-graph runs remain ordered across replacement; different graphs order shared
roots while independent work may overlap. Graphs of one priority share scratch and take turns;
graphs of different priority do not. Unchanged baked replay walks no declaration nodes and does
no per-node inference/selection. Host waits occur outside record locks;
WaitTimeout preserves live work, native terminal failures quarantine unsafe state.

## Tradeoffs and acceptance

- **Everything in a graph:** Mantle can schedule, place and free only what it knows. A
  one-off computation needs a graph too, or KernelAbstractions arrays without Mantle.
- **Recording by running once:** `call!` takes existing code as it is, but fixes host
  branches at that moment. Code that decides on GPU values costs a round trip per run.
- **Persistent default:** avoids accidental data loss; libraries must classify
  scratch to gain arena reuse. Sharing scratch saves memory and makes graphs of the same
  priority take turns. Different priorities cost the sum of their scratch.
- **GPU sizes:** avoid host roundtrips but require capacity bounds, checked producers
  and prepared metadata. Capacity-sized work/transfers can waste bandwidth; measure
  qualified alternatives rather than conceal synchronization.
- **RT generality:** filters/attributes/native tables can increase registers,
  stack, compilation and memory. Plain queries must pay no unused table/attribute/
  program-binding costs; keep compact wavefront records and eligible opaque paths.
- **Native replacement:** safe overlap needs old+new+workspace peak budget. Compaction
  has checkpoint/temporary-memory costs and may make later refits rebuild.
- **Capabilities:** common semantics, not identical native features or cost. A
  qualified shared implementation may replace a native one; unsupported raw
  semantics diagnose. Runtime wins an unavoidable measured compile/runtime tradeoff.

Existing five batches/eight MWE families govern implementation. Check small exact
references and affected paths at coherent boundaries; qualify actual consumers and
Metal/Vulkan separately. Compare warmed matched completed work with interleaved
A/A noise controls, compilation/cache and memory/codegen statistics. A repeatable
regression blocks its profile; scalar/documentation checks are not native or
no-regression evidence. Implementation/performance obligations remain in the ledger.
