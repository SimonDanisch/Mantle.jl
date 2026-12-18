# Mantle API: types, verbs and their contracts

This document is Mantle's API after the refactor: every type and verb with its
contract. This document owns public entry signatures and indexes the native
boundary; `recording-plan.md` owns the architecture and execution-contracts.md
supplies the detailed execution/ownership protocols. Pseudocode and examples
must agree with those contracts. Section 10 lists remaining protocol obligations,
implementation and qualification gates. Listed entries are target contracts;
additional operation families and extension details recorded as open in the ledger
are not established merely by naming them here.
Section 2 defines the consumer-facing API. Core helpers/types and native provider
verbs in later sections are internal contracts, not additional user entry points.
Mentioning a helper in a sketch does not make it public.
The refactor must reflect this boundary in code: supported consumer bindings use
`export` when intended for unqualified use, or Julia's `public` when intended for
qualified use. Core implementation helpers use neither. An unexported name alone
does not establish whether it is supported API. Julia permits qualified access
to internals; that access carries no compatibility guarantee. Native provider and
library extension contracts are documented separately from consumer entry points;
their implementation names are not automatically consumer exports.
The consolidated usage, implementation and tradeoff guide is [api-guide.md](api-guide.md).
Existing baseline evidence is indexed by the plan.

## 1. Rules every entry obeys

1. Core decides; a device type implements verbs. A verb never walks a plan,
   reads the dependency graph, or decides an order, a barrier, a split, a
   queue, a lifetime, a residency set or a fallback.
2. Dispatch, not probing: one function name, methods per type. No `isa`
   chains on device or node types, no `hasmethod`/`hasfield`/`applicable`, no
   `try`/`catch` probes, no Symbol kinds.
3. Work runs only through a graph. Every entry that adds work names its Graph or Group.
   No task-local, thread-id or ambient current graph/group/device selects execution. The
   device registry is the one process-level state.
4. One shared operation definition serves every call!. Code without a graph uses the
   arrays of KernelAbstractions backends, not Mantle arrays.
5. A required verb has a method for every joined device type. A fallback
   that returns `nothing` or a default for a required verb is a forbidden move.
   Required means required by an enabled capability path: graphics/window
   verbs are required where graphics/display is supported, and hardware
   acceleration verbs where that hardware path is supported. Core selects a
   documented portable fallback or reports the missing feature before calling
   a device verb. Unsupported families do not acquire dummy methods.

6. An array belongs to one graph. Other graphs use it through input(g, a). Its nodes keep
   it alive, and it is freed when the last one is deleted. call!(Graph/Group,f,args...)
   puts a function into a graph; a recording device exists only while call! runs f.
   A function returns what its body returns; a ! suffix implies no particular return value.
7. Keep stable concrete device/element/argument representations without encoding
   graph topology, resource identity or dynamic extents in public type parameters.
   The architecture's compile/runtime rule and execution-contracts.md §16.11 govern
   bounded specialization; runtime wins a measured unavoidable tradeoff.

## 2. User API

Some rows describe features that do not exist in today's Mantle. They are the target and
are built after the packages are ported; the list is in recording-plan.md after the phase
table. Everything that works today is rebuilt with its area.

### 2.1 Devices and declaration targets

| Call | Contract |
|---|---|
| `Device()`, `devices()` | Stable registered device objects. Platform hardware default is Vulkan on Linux/Windows, Metal on macOS; no silent software default. CUDA/HIP extensions add devices. A physical GPU through different drivers is different device domains. |
| `adapt(g::Graph, x)` | Moves the arrays inside x, such as the weights of a model, into g, including callable fields. Arrays of g stay as they are. Arrays of other graphs become inputs. |
| `KA.get_backend(a)` | The Mantle device of the array's graph; the recording device inside call!. Launching a kernel on a MantleArray any other way than dispatch!, draw! or call! throws. |

Operands validate against the target graph, including callable captures. All Groups of a
graph can use all of its arrays. An array of another graph rejects and names input(g, a);
scratch cannot become an input. NoDefaultGPU lists available explicit software devices.

### 2.2 Arrays and storage

`MantleArray{T,N,D} <: AbstractGPUArray{T,N}` is the one family for persistent,
scratch and imported arrays. Those are resource properties, never role parameters.
Ordinary views share their logical parent's state and carry their own offsets,
dims and strides; nested views compose. Canonical allocation identity is distinct
from a logical array header: independently shaped/typed imported headers share
payload hazards/ownership, not dimensions merely because their bytes alias.
Adjoints retain conjugation, plain transposes do not. Native overlap uses checked
byte spans. View offset/stride units are explicit at the ABI boundary; reinterpret
aliases must not reuse a differently typed header's element count as their own.
Static views cannot resize; their capacity is their fixed view extent, subject to
prepared backing validation, not spare storage outside their view.

| Call | Contract |
|---|---|
| `MantleArray(g, T, dims...; scratch=false, capacity=nothing, unified=false)` | An array of graph g; g may also be a Group, which only matters for scratch. Contents survive runs, edits and recompiles. Placement may be deferred. Omitting capacity leaves fixed geometry until resize; the usable bound is still initialized to at least the initial length. Explicit capacity requests that storage bound and opts into dynamic geometry; placement/restore must back it before GPU use. Needed for an array whose size a kernel writes, because the GPU cannot allocate. Otherwise only an optimization: a resize! from the CPU up to it needs no new storage. |
| `MantleArray(g, data; scratch=false, readonly=false, ...)` | Data initializes once. With scratch=true, each execution of the owning region initializes the scratch instance (each iteration when repeated). Host data is copied at construction. |
| `MantleArray(g, data; readonly=true)` | Keeps data as the source instead of a copy; it may be a memory-mapped file. The caller must not change it while the array lives. Writes and resize reject from inferred effects. Mantle may drop the GPU copy and load it again, also within a run, so a graph's weights may exceed the card (execution-contracts §12). |
| `MantleArray(g, T, dims...; scratch=true)` | Temporary memory of one run, or of one trip if its Group repeats. Undefined entry contents; requires a dominating initialization before read. No host read, no use as an input of another graph, no persistent composite membership. A helper may return it for further declarations in the same graph. Zero-sized/unused scratch is legal and needs no native allocation; metadata/count publishers still execute when required. call!(g,Array,a) or a copy into a persistent array keeps its contents. |
| `MantleArray(g,T,win; scratch=false)` | Tracks window dimensions/capacity. Native resize invalidates contents unless an explicit preserving operation is specified. Lifetime still comes only from scratch. |
| `input(g, a)` | An array, Image, GPURef, BLAS or TLAS of another graph, or an array of another device or of a KernelAbstractions backend, as one of g. g is the Graph, not a Group. The same device needs no copy. Used in every run unless run! names something else. A CPU array rejects: create a MantleArray and write it with a[:] = data. |
| `input(g, T, dims...; capacity)` | An input without a default: every run!(g, input => x) must give it. dims is its size until a run brings another one, capacity the largest size a run may bring (default: dims). |
| `similar(a, ...)` | Inside call!: scratch of the recording, persistent if f returns it. On a graph's array elsewhere: a new persistent array of the same graph. |

There is no free!(a), no do-block form and no finalizer on arrays. An array is freed when
the last node that uses it is deleted, judged at the next run!. Nodes of other graphs count
through their inputs; an array that no node has used yet stays. Using a freed array
throws ArrayFreed. Full rules: execution-contracts §16.1.

copyto! with a GPU source reads the source at its place in the graph. Building an array
from another graph's contents is call!(g, copyto!, dst, input(g, src)).

No pointer/Cell/slot may accidentally point into expired scratch.

### 2.3 Size, changes and snapshots

| Call | Contract |
|---|---|
| `length(a)`, `size(a)` | The only logical-size queries. In a kernel they read the prepared descriptor and give Ints. On the CPU they return GPUInts, for every MantleArray. |
| `GPUInt <: Integer` | A number that may live on the GPU: a size, `GPUInt(counts, 3)` for an entry of an integer array, `GPUInt(ref)` for an integer GPURef, `GPUInt(n)` for iteration(group), or the result of +, -, *, div, cld, fld, rem, min, max with one. As launch size or kernel argument it follows its array in every run; the kernel receives an Int. The CPU reads it when it needs the value (Int(n), comparison, isempty, indexing, print), which waits only if a kernel wrote it, and gets the size as of the call of length(a). A GPU-written scratch size cannot be read. Not an Int: ::Int and ::Dims signatures reject it. Rules: execution-contracts §16.1. |
| `capacity(a)` | Usable allocation element bound, independent of live size, virtual address reservation and device budget. For deferred/evicted storage it is a retained backing requirement, not resident-byte accounting; core must back it before publishing a device descriptor. Querying it neither allocates nor runs work. A GPU-visible capacity never exceeds the backing held for that use. Sparse trim reduces the bound only when unmapping commits. Used for maximum scratch/eligibility and initialized even without an explicit reserve keyword. For arrays without Mantle it is `length(a)`; proposed for KernelAbstractions. |
| `resize!(a,n)`, `resize!(a,dims)` on host | Schedule size/growth; requested host size updates immediately, storage changes at the next ordered use. Preserve linear contents using the ordered old logical extent (prepared on GPU when necessary), change the last dimension for the n form, never resize a view. A specialization/placement dependence may recompile once; compatible handle moves only rerecord their dependents. |
| `resize!(a,n)`, `resize!(a,dims)` in a kernel | Publish logical dimensions within allocated capacity, with no allocation/growth. Compiler infers a metadata-write effect; core prepares subsequent descriptors/geometry. One invocation publishes each update unless a specified collective elects it. |
| `i = reserve!(a,n)` in a kernel | Take n slots after the end of a with one atomic step and return the index of the first one, or 0 when they do not fit into capacity(a). After the launch length(a) counts exactly the reservations that fit. Once one did not fit, every later reservation of that launch returns 0. The order of the elements is not specified. Inside the kernel length(a) stays the size at entry, and indexing a is checked against capacity(a). Not on views, and not together with resize! of the same array in one kernel (rejects at declaration). Provisional name. Rules: execution-contracts §16.2. |
| `push!(a,x)` in a kernel | reserve!(a,1) and a store. A full array is a kernel error (§2.4), so nothing is dropped silently. |
| `a[r]=hostdata`, `copyto!(a,hostdata)` | Snapshot source once into upload storage at the call; schedule actual store. Respect view/index mapping and sequence-relative storage. Inline/copy only when logical bounds are known valid in the ordered state. GPU-written logical bounds use the shared checked-store kernel/prepare path; invalid logical ranges report a deferred bounds error and perform no write. Physical-capacity violations reject at the call. The next run! applies it, a run submitted before never sees it. It never waits for a run; it replaces waiting stores it covers, and the waiting data of an array never exceeds the array. Rules: execution-contracts §16.1. |
| `copy!(a,hostdata)` | Atomically enqueue discard-resize and store; on a view only equal-size copy. No old-content copy when discarded. |
| `Array(a)`, `copyto!(host,a)` | Immediate coherent persistent-resource snapshot, including size/payload and pending ordered host changes. Array(a) is the blocking convenience over the same readback protocol. These calls never run a graph or infer a graph position. They see all submitted runs, and wait for them. Wait outside locks; unified CPU copies exclude concurrent submissions. Run-local scratch requires an owner-local recorded Array conversion. |
| `call!(target,Array,a)` | The recorded Array conversion declares a snapshot position and returns a ReadbackFuture. Every run copies at that position. fetch(future) waits for the last submitted run and returns its snapshot. Inside repeat! and when! Groups the future is used through a fetch block (§2.5); a when! Group is also the way to copy only in some runs. There is no Readback(a), Readback(target,a) or Readback(future). Payload/size stay coherent; scratch requires its owning run. |
| `fetch(future)`, `wait(future)`, `isready(future)` | Submit no GPU work. fetch(future) returns the snapshot of the last submitted run. fetch(values...) do is CPU work inside the graph (§2.5). The last submitted snapshot retains token/storage after Graph teardown. Before staging reuse, preserve a result that a fetch waits for. |
| `show(a)` | Metadata only; no GPU read/submission. GPU-written extents may be shown as device-resident rather than downloaded. |

Kernel resize updates the publishing invocation's local descriptor; other invocations
retain their entry snapshots. It is not a grid synchronization operation. A later
dependent dispatch sees the prepared new dimensions. Device views cannot resize.
reserve! and push! are the way for many invocations to change one size together.
Checked operations reject invalid dimensions/capacity before authorizing memory
access; no clamping, implicit GPU allocation or overflow-retry mechanism is added.
Raw @inbounds code retains its ordinary explicit unsafe semantics.
Indexing in a kernel checks bounds unless the code says @inbounds, and a failed check is
a kernel error (§2.4; user decision 2026-12-18).

An application builder such as `app_compact!(target,active,particles,predicate)`
plans capacity from its input bound,
uses checked internal capacity descriptors for scatter, and publishes the final
size with resize!. Empty inputs publish zero unconditionally. Internal helpers
must not expose another public metadata handle or thread a second independent
counter through ordinary array operations. This is an example composition, not a
Mantle `compact!` overload or a function that requires `call!` registration.
Detailed protocol: execution-contracts §15. Array shrinking retains capacity;
there is no public `trim!(a)` in the initial API. Explicit array-backing trimming
is deferred until a concrete consumer justifies its portable contract.

### 2.4 Graphs and regions

| Call | Contract |
|---|---|
| `Graph(dev; profile=false, priority=0, ahead=2, policy=Overlap())` | Explicit device owner and declaration tree. ahead is how many runs may be unfinished when run! returns. profile opts in. policy is the order in which baking schedules the nodes, chosen once by the package: Overlap() prefers the declared order, Compact() prefers nodes that free more scratch than they take, InOrder() keeps the declared order with the cheapest bake. Compare with peakbytes(g). A Graph takes no rewriters; rewrites are baking functions of core (recording-plan.md, Compile). Graphs of the same priority share scratch memory, so runs that use it take turns; graphs of different priority never share it. While a graph with a higher priority exists, lower ones run in short submissions and on a compute-only queue where the device has one (execution-contracts §3). |
| `Group(parent,name)` | Structured operation-node container at a stable parent position, supporting nested Groups. Its explicit recorded-call/node arguments determine membership; arrays are never adapted/bound to it. |
| `repeat!(group,maxiters; while_nonzero=count)` | Bounded, nestable region. Reset each enclosing invocation; latch GPU stop until reset. The flag is a GPURef, a one-element array, a size such as length(a), or the result of a fetch block. A GPU flag is tested before every trip, also the first; the flag of a fetch block inside the loop from the second trip on (execution-contracts §16.3). Internal prepares, eligible libraries/copies/renders/derived builds are part of the body. Reject negative bounds before mutation. |
| `when!(group,flag)` | flag is a GPURef, a one-element array, a size such as length(a), or the result of a fetch block. Evaluate the condition once at region entry and latch it for the complete body, including reset/clear/render work. A false branch preserves outputs and does not advance RNG; changing the source flag inside the body affects later region entries only. |
| `iteration(group)` | Typed placeholder for that enclosing loop's one-based iteration, available only within its lexical descendant regions. |
| `delete!(g,group)`, `sort!(group;by,lt,rev)` | Delete/reorder region Groups. Compatible draw pieces update locally; other structural changes rebuild plan. Retire removed holds/recordings after actual uses. |
| `run!(g)`, `run!(g, input => x, ...)` | Compile/record if needed, then accept work and return Submitted/Skipped. The run uses exactly what the CPU wrote before the call. run! waits for no result; after submitting it waits only while more than `ahead` runs of g are unfinished. The pairs give inputs for this run only, without a new bake; invalid ones reject before submission. Every root follows the graph's previous-run tokens. The same stateful graph's runs never overlap. |
| `compile!(g)` | Do everything the first run!(g) does before it submits: inference, baking, native kernel code and recording. Submits nothing and changes no array. Afterwards peakbytes(g) is known and run!(g) compiles nothing until the graph is edited or a run brings an input of another size. Callable from any task, also on another thread while other graphs of the device run; a run!(g) of the same graph waits for it. Errors of inference and baking throw here. Rules: execution-contracts §16.1. |
| `wait(g)` | Wait for all submitted runs of g and their fetch blocks. Throws the first error of a kernel, a block, a call or the device. |
| `error(msg)`, `throw` and failed checks in a kernel | The invocation ends. The first one that fails in a graph writes its place and its index into the error record of the graph. The next wait(g), fetch or run!(g) throws a KernelError with node, source line, message and index, once. Until then nothing more of g is submitted; afterwards g runs again. Work that is already submitted finishes, but a repeat! loop on the GPU stops at the trip after the error. Other graphs of the device are not affected. Bounds checks are on unless the code says @inbounds. KernelError is a provisional name. Rules: execution-contracts §16.3. |
| `free!(g)` | Submit nothing more of g, wait for what the GPU already has and its fetch blocks, then delete all nodes and retire the plan. Idempotent. Arrays that other graphs use through inputs survive; after a run that was cut short they hold what its submitted parts wrote. Losing the last reference to g lets its runs finish and then frees the same. From a fetch block of g it throws before marking freed. Rules: execution-contracts §16.1. |
| `submissions(g)`, `timings(g)` | Stages/segments including queue lane, predecessors, estimates/host cuts; bounded nonblocking sampled timings under §10. |
| `naivebytes(g)`, `peakbytes(g)` | Explicit scratch placement bytes without/with aliasing; persistent/imported accounting is separate. |

Declarations validate the complete expansion, target/capture/lifetime/access
requirements and controls BEFORE mutating nodes/holds. A failure leaves the graph
unchanged. Compile preserves Graph identity and output roots across replacements.
Plan, the compile and record steps and native executables are internal; compile!(g)
is their one public entry.

### 2.5 Declaring and composing work

| Call | Contract |
|---|---|
| `dispatch!(target,kernel,args::Tuple,ndrange;group=nothing,origin=nothing,split=false)` | One raw launch; callable structs/closures are supported. origin is optional diagnostic provenance, derived from the call/code when available; callers need not construct Origin. Preserve explicit workgroup dimensions. Complete resource/metadata effects include callable fields. |
| `fetch(values...) do ... end` | Results of a run on the CPU: files, logs, or a decision. Values are futures from call!, at least one, and may include iteration(group) and GPURefs. Called once per trip that computed its futures, on another thread; only what depends on its result waits. The result can only be the flag of when! and repeat!. Data for the GPU is written before run!, never returned from here. Rules: execution-contracts §16.3. |
| `fill!`, `copyto!`, `map!`, reductions/scans/sort, `mul!`, FFT, convolution, attention, broadcast | Used with call!(Graph/Group,f,args...). No device argument or graph/group overload is added to numerical functions. Called directly on MantleArrays they throw and name call!. |
| `tune!(dev,f,args...)`, `savetuning(path)` | Measure every legal variant of the operation on private copies, check results with its `matches`, keep the fastest for this device; write the results to a table a package can ship (execution-contracts.md §9). No tuning inside declaration/run!. |
| `call!(target,f,args...;writes=nothing,kwargs...)` | Puts a Julia function that runs GPU code into the graph. A function with a launcher uses that, and baking picks among its variants; otherwise f runs once on arrays with a recording device and its launches become nodes; if that is impossible, every run calls f between two submits and synchronizes both sides. submissions(g) shows the last case and its reason. Returns what f returns; CPU values such as sum(a) and Array(a) become futures. Rules: execution-contracts §16.1. |
| `GPUValue(f, xs...)` | f(xs...), calculated on the GPU once and passed to kernels as an ordinary isbits argument, e.g. a struct that holds a length. The xs may be GPUInts. For launchers; plain numbers are GPUInts (§2.3). Name provisional. |
| `GPURef(g,value)`, `ref[]=value` | One stable pool-owned isbits value slot of graph g; arrays are passed as arrays, not hidden inside the value. Host assignment schedules a source snapshot/store without patching recordings. This is the way to give a run one value, such as a frame number or a camera. Kernel read/write effects participate in ordinary hazards. |
| `RNG(g,seed)`, `Random.seed!(rng,seed)`, `call!(target,rand!,rng,a)` | Explicit counter state of graph g. Replay/iterations advance declared effects, skipped work does not; recompile preserves state. Reset is explicit and qualified per algorithm/version/type. |

Core selects operation candidates at materialization using immutable requirements,
shape/capacity/layout/alias classes and compiler/ABI keys. Growth can change the
complete command sequence and workspace while keeping public output identity.
Kernel bodies, native library subgraphs and foreign candidates share this contract.
Native-library capture is restricted to a closed eligible recipe with caller-owned
workspace and explicit resources/control constraints. Other library calls run between
two submits.

A target-aware graph builder, an ordinary array operation and a host controller
have different contracts; see recording-plan's Composition boundaries. A host
controller that writes arrays and runs a plan is not a recorded operation merely
because its name is step!.

Target-aware graph-building helpers are called directly during construction:
PrintSim.step!(group,world,state,dt) emits its timestep into the supplied Group,
using call! for supported array operations and dispatch! for kernels inside it.
Such a helper needs no call! wrapper or operation registration; its Julia body
builds nodes once, and run! replays their GPU work. It is not a CPU callback during
replay. A recorded ordinary operation and a graph-building helper are distinct
interfaces; no target is inferred from arrays in either case.

### Minimum recorded array-operation contracts

These operations have definitions with variants from the start. Every other function goes
through the recording or between two submits. A composed
application graph builder calls these entries; it is not itself wrapped in call!.

| Recorded call | Declaration-time return | Device effect |
|---|---|---|
| call!(g,mul!,C,A,B) | The identical C | Read A/B and write C; validate precision/layout/shape and alias restrictions. |
| call!(g,broadcast!,f,dst,args...) | The identical dst | Inferred input/capture reads and destination writes; ordinary broadcast shape/alias semantics. |
| call!(g,copyto!,dst,src) | The identical dst | Ordered source read/destination write; explicit transport is the qualified cross-device case. |
| call!(g,fill!,dst,value) | The identical dst | Write destination, with the declared conversion semantics. |
| call!(g,sum!,f,r,A;init=true) | The identical r | Read A and mapped captures; write the reduced-shape device array r. init=false also reads its prior contents. |
| call!(g,rand!,rng,a) | The identical a | Write a and advance the explicit RNG resource according to its qualified stream contract. |
| call!(g,Array,a) | A ReadbackFuture | Snapshot read in every run plus independent staging/host visibility. Inside repeat! and when! it is used by a fetch block. Windows use their presenting-graph/frame contract. |

For a recorded copyto! from host data, capture an owned source snapshot when the
operation is declared; replay copies those captured bytes. Mutating the original
host array later does not patch baked work. Data that changes per run is
written with a[:] = data before run!.
A device source is instead read at the copy node's declared execution position,
with ordinary resource dependencies. This source distinction is in the shared
copy definition, not a backend-specific policy.

call!(g,sum,A) returns a future. Use it when the CPU needs the number; use sum! when a
later kernel needs it, because that keeps the value on the GPU.

GPU-resident scalar reductions need no new result type. Inside a solver builder,
a one-element reduction destination is an ordinary MantleArray:

```julia
# residual was written by earlier nodes in this Krylov iteration.
r2 = MantleArray(krylov, Float32, 1; scratch=true)
call!(krylov, sum!, abs2, r2, residual)
dispatch!(krylov, app_update_convergence!, (active, r2, tolerance), 1)
# The application kernel reads r2[1] and updates the device active flag.
```

The reduction overwrites r2 by default, including writing zero for an empty sum;
init=false folds into initialized prior contents instead. Preserve Julia's supported
mapping/type/promotion/reduced-shape semantics. Consume GPU-written input lengths
from prepared descriptors; launchers do not ask isempty or compare a length on the CPU.
Plan scratch from capacity and publish the result even when live input is empty.
GPUArrays/AcceleratedKernels algorithms are recorded by call! as they are when the CPU
knows the sizes. For sizes only the GPU knows they take scratch sizes from capacity, or get a
launcher that reuses their kernels (execution-contracts §9, "Library functions").
PrintSim's existing target-aware world_dot! device-output kernel chain remains a
valid domain-specific path; this catalog does not require replacing it with extra
passes or inventing a public dot! operation. The Library builders and custom operators section defines the extension boundary;
F115/F118 implementation/native correctness/performance gates remain open.

### Library builders and custom operators

A library that already accepts a Graph/Group composes directly into that target;
PrintSim.step! and DNN emitgraph! need Group-aware emission, not whole-library
call! adapters. The same rule applies to an LLM decoder or renderer's builder;
host controllers that run/cycle cached plans remain host code.

A library that supplies an operation defines a struct for it, `operation(f, args...)`,
`variants(op, facts)` and `launches(variant, op, scratch)`
(execution-contracts.md §9, "Kernel variants"). `call!` uses them.
`operation` validates shapes, aliasing and effects and states what the call returns.
It may dispatch on operand types, including custom operator and preconditioner types,
not only on the function. There is no registration service or backend overload matrix. A
function without a definition still works through the recording. Mantle picks the variant; a changed shape may pick
again at the next bake, and replay calls none of this.

The ordinary operator boundaries can therefore be:

```julia
call!(physics, mul!, q, operator, p)
call!(physics, ldiv!, z, preconditioner, r)
```

An operator library gives these a definition when it has several variants; otherwise the
method's kernels are recorded. In a definition the returned destination,
alias/shape rules and all captured array/derived-workspace effects must be explicit.
A target-aware matrix-free or preconditioner builder emitting kernels directly is
also valid. Mantle does not require a new Solver, sparse-array family or materialized
matrix for these algorithms. A library owns its domain representation/strategy;
the shared operation layer owns portable execution and capability selection.

The minimum catalog uses caller-supplied device destinations, plus the futures of sum and
Array. An allocating definition must specify element type/rank,
initial logical dimensions, bounded output capacity, metadata-readiness/lifetime
and stable output identity before admission; device code cannot allocate beyond
backed capacity. Host-known views are ordinary aliases;
GPU-produced offsets/lengths form views inside device code from explicit bound
resources, as in examples.jl. A view made on the CPU needs its bounds there and reads them.
Neither a host Int nor a static view secretly becomes
a deferred GPU-bound expression. DNN exports with known view geometry need only
ordinary views of their classified root.

Atomic declaration applies to each primitive/supported-operation expansion.
An ordinary Julia helper composing several declarations is not implicitly one
transaction. Builder authors validate configuration before emission and clean up
an incomplete owned region on failure; callers must not run a partial solver.
This is distinct from promising rollback of arbitrary Julia effects.

### 2.6 Acceleration structures and shaders

| Call | Contract |
|---|---|
| `BLAS(g,vertices,faces;scratch=false)`, `BLAS(g,bounds;scratch=false)` | Belongs to graph g like an array. One core structure over triangle or procedural geometry. Member holds, capacities, topology/position dirtiness and retirement are shared policy. |
| `TLAS(g;hardware=nothing,scratch=false)` | Belongs to graph g like an array; input(other,tlas) uses it in another graph. The default selects hardware by enabled capabilities/eligibility, otherwise shared software traversal with equivalent logical conventions. Explicit hardware=true requires the hardware path; false selects the software reference path. Neither requires backend-specific consumer code. Host totals build exactly; GPU totals use capacity with valid mask-zero records. |
| `push!(tlas,blas,transform_or_array;mask=0xff,opaque=true)` | Add retained range, return stable range handle. Exact native representational/count limits are checked; no workstation constants. |
| `delete!(tlas,range)`, `tlas[range]=transform`, `visible!(tlas,range,bool)`, `opaque!(tlas,range,bool)` | Scheduled core range/member changes; delete changes activity (Build), hide changes mask (eligible Update), transforms/refits obey native legality. |
| `build!(tlas)` | Schedule explicit full build. |
| `compact!(as)` | Explicit scheduled AS storage compaction/rebuild maintenance; preserve logical scene/handles, native readiness and old in-flight generations. Charge peak memory and any size checkpoint; no automatic compaction under pressure. Does not promise cheap refit afterward. |
| Lifetime | A BLAS lives while a TLAS or node uses it, a TLAS while a node uses it (execution-contracts §16.1). Retirement includes child objects, descriptors and residency after all uses. There is no free!(as). |
| `build!(target,tlas)`, `refit!(target,tlas)` | Declare derived work in a Graph/Group. Region eligibility selects legal native or software construction; no backend-specific consumer branch. Automatic geometry-write -> AS-read updates require no manual refit. |
| `TriangleGeometry(vertices,faces)`, `ProceduralGeometry(bounds)`, `BLAS(g,geometries::AbstractVector;scratch=false)` | Logical ordered geometry list; core handles native grouping/splitting and preserves logical IDs. Single-geometry forms normalize to it. |
| `rayquery(tlas,o,d,args::Tuple=();tmin=0f0,tmax=Inf32,mask=0xff,accept=AcceptAll(),intersect=BoxIntersection(),anyhit=false,attributes=Nothing,capture=nothing)` | Device code in any kernel. Closest accepted hit, or any accepted hit with anyhit=true. accept(hit,ray,args...) filters before a hit is taken. |
| `RayHit{Q}`, `hitattributes(hit)` | Common hit IDs/distance/barycentrics and concrete captured Q. Attribute access checks that a hit exists. |
| `intersect(report,candidate,args...)`, `report(t,attributes)` | Finds the hits in a procedural box. Emit zero/many roots; report returns a continue flag (false only after early-accept termination) and cannot escape the invocation. Candidate exposes already-transformed object ray and logical IDs. |
| `Raycore.transparent_hits(tlas,ray,mask,Val(N),limit)` | Records the nearest N hits of instances that are not opaque, up to the first opaque hit. |

There are no ray tracing pipelines, hit groups or shader binding tables (user decision,
2026-12-16). A kernel traces with rayquery and fills a queue per material; each queue is
shaded by its own dispatch. Measurements, callback signatures, coordinate spaces and
attribute rules: execution-contracts §7. F125 and F126 stay open until Metal and Vulkan
pass.

A geometry write is followed by an internal build/refit before its first AS read,
even in the same segment. Native representation-only builds may execute on a
disabled region if proven observationally equivalent and native-valid; logical
geometry/payload writes remain gated. Otherwise select a qualified kernel/native
region construction or reject that raw combination before mutation.
Accepted geometry versions remain dirty until an accepted matching build consumes
them. Builds elsewhere in a plan and future failed stages cannot clear dirtiness.

### 2.6b Images and graphics

| Call | Contract |
|---|---|
| `Image(g,T,dims...;scratch=false,mips=1,layers=1,samples=1,cube=false)` | Persistent by default, explicit scratch otherwise; native format/extent/usage facts validated before allocation. Cube layers are six-face groups. Attachments require compatible extents/samples. |
| `Image(g,T,win;scratch=false,mips=1,layers=1,samples=1,cube=false)` | Window-size-tracked image with the same explicit lifetime and format rules. Resize refreshes its generation/capacity; persistence does not promise preserved pixels across window resizing. |
| `view(image,ranges...;mip=1,layers=:,aspect=nothing)` | Julia one-based mip/layer/range indices. Infer a single unambiguous format aspect; combined depth/stencil requires an explicit typed aspect when selecting one component. Core produces a typed subresource view with shared root ownership; native index conversion is internal. |
| `sample(image,sampler,coords;lod=0f0,gradients=nothing)` | Typed KI sampling for eligible 1-D/2-D/3-D/array/cube views. Normalized coordinates, no implicit vertical flip; required dimensions/format/filter facts select eligible construction. |
| `KI.imageload`, `KI.imagestore!`, `KI.imageatomic!` | Target KI intrinsic families for typed storage-image views; enabled format/type/order/scope facts required. These additions are implementation gates, not claims of current KI support. |
| `Sampler(;filter=:linear,address=:clamp,anisotropy=1)` | Immutable value interned in the core weak sampler cache. Integer sampling requires nearest; anisotropy needs gradients or qualified fragment derivatives. |
| `GraphicsPipeline(;vertex,fragment,geometry=nothing,blend=Opaque(),cull=CullBack(),topology=TriangleList(),depth=DepthLess(),stencil=StencilOff(),...)`, `MeshPipeline(;mesh,fragment,object=nothing,blend=Opaque(),cull=CullBack(),depth=DepthLess(),stencil=StencilOff(),...)` | Immutable stage/fixed-state values; one core pipeline cache. Preserve blend/depth/stencil/per-attachment state and typed stage IO (§§7–8). Geometry and mesh stages work on every device with graphics: natively where the device has the stage, otherwise core lowers a geometry stage to a mesh stage or to a compute pass plus a vertex stage, chosen from caps(dev). Today's lowerings (`lower_geometry_to_mesh`, `graphics/mesh_fallback.jl`, WebGPU's `geometry.jl`) are kept. |
| `draw!(target,attachments,pipeline,args,count;instances=1,indices=nothing)` | One draw; count/instances may be deferred geometry. Indices use zero-based UInt32 wire indices; vertex/instance builtins are one-based. |
| `clear!(target,attachment,value)` | Clear operation; normally a pass load, or a predicate-controlled clear draw in a conditional region. Disabled regions preserve attachments. |
| `draw!(target,attachments,pipeline,args,commands::MantleArray{DrawCommand};count=length(commands),indices=nothing)` | Bounded indirect command stream. DrawCommand carries vertex/index count, instance count, first index/vertex, signed base vertex and base instance. Core validates layout/count/limits and derives resources. |
| `attribute(a,i)` | Shader attribute access with the existing uniform/per-element convention: a[min(i,length(a))]. Empty attributes cannot be read; zero draws invoke no shader. Prepared extents allow one pipeline for uniform and per-element data; retain the existing numerical/performance gate. |
| `copyto!(image_or_view,hostdata)`, `call!(target,copyto!,image_or_view,source)` | Upload from the host at any time, or a copy/transfer/supported resolve in the graph, returning the identical destination. Color MSAA -> matching single sample resolves explicitly; depth/stencil needs an explicitly qualified mode (§8), otherwise reject. |
| `Array(image)`, `call!(target,Array,image)` | Blocking host read, or a snapshot future in the graph, using the same copy/hold protocol as arrays. Multisampled storage requires explicit resolve first. |

Shader sampled arguments are typed SampledImage{T,N}; storage views have typed
access/format, not an untyped descriptor index. RGBA normalized formats sample
Float32, sRGB RGB decode to linear and alpha stays linear. Unsupported native
paths select a qualified shared KI/core implementation or reject before record.
Mip generation/feedback/storage atomics require individual native qualification;
no implicit host bridge or fabricated derivative.

DrawCommand is an isbits semantic record of UInt32 vertex/index count,
instance count, first index/vertex and base instance plus Int32 base vertex.
Indexedness comes from the draw's explicit indices binding, not a backend enum.
It does not expose native handles, and it cannot change the pipeline or its resources.

Core forms passes/pieces. Only dead scratch attachments can discard; persistent
images/windows store. An inserted draw's new layout/storage/feedback requirements
invalidate the fast piece path. Scene rectangles are shared data, with native
viewport/scissor candidates where eligible; general GPU state is not erased to
satisfy one consumer's fast path. §8 defines fixed raster state and resolves.

### 2.7 Windows and readbacks

| Call | Contract |
|---|---|
| `Window(dev,w,h;title="Mantle",vsync=true,capacity=(w,h))` | One presenting Graph; surface-specific format/color/usage negotiation in §4 of execution-contracts. Linear shader output, sRGB presentation path, FIFO/vsync default. |
| `resize!(win,w,h)` | Event marks requested extent; next presenting run refreshes generation/recordings. Beyond capacity recompiles; never invalidates other persistent roots. |
| `call!(presenting_graph,Array,win)` | Declare a snapshot of the acquired image after that frame's final writer and before present, returning the common future. Only the window's presenting Graph or an ordinary or when! Group in it may declare it; repeat! Groups reject, since there is one image per run. Declared in the Graph it copies every frame. For a single screenshot declare it in a when! Group with a fetch block, or delete the output after its fetch. Skipped/minimized/closed executions without an accepted copy make fetch throw, never return an earlier frame. A copy already accepted keeps its token/result under the normal partial-run failure rules; capture does not prove presentation completion. |

A Window is a presentation target, not an already-readable persistent array.
Array(win) rejects rather than blocking for unsubmitted future work or running a
graph implicitly. A screenshot uses the declared output, run!(presenting_graph),
then fetch; that fetch never requires the caller to produce another frame. An app that
draws into its own Image and shows that reads Array(image) instead. Source
usage/format and any eligible offscreen capture path are checked before mutation;
no consumer backend branch or unconditional full-frame readback is introduced.
This supersedes the old Array(win) next-present proposal in the migration ledger.

Present enqueue is separate from rendering submission. GPU tokens alone do not
retire acquired/presented images. See execution-contracts §§2–4.

### 2.8 Memory and explicit device communication

`reserved(dev)`, `mapped(dev)`, `budget(dev)` and class/heap/opaque/imported
breakdowns distinguish physical, virtual and external bytes (§12). All graphs of a device
share its memory. If they do not fit, Mantle moves arrays to system memory and back, the
one needed again last first (§12); priority=... of a Graph decides when nothing is queued.
Empty-cache reclamation is automatic core policy; applications do not call an
allocator-maintenance API. The private cache-trimming helper is listed in §3.

`input(g, a)` with an array of another device copies it after each run of its producer.
`call!(target,copyto!,dst,src)` is the explicit asynchronous transfer;
only this transport operation admits arrays of two devices. Its effects, snapshot
and completion are explicit. Native peer/external candidates or the shared host
bridge preserve them; a host bridge exposes a host cut and costs. Ordinary
mixed-device arithmetic is still an error.

`collective!(target,communicator,op,send,recv)` declares communication with explicit
participants, buffer uses and completion. Collective/P2P library adapters are
capability-qualified closed recordings; participation/failure semantics are §16.
No claim of universal recordability follows from the name.

### 2.9 Vendor views and imports

Vendor-library code gets a graph's array through call!(target,f,args...), between two
submits (execution-contracts.md §16.1): in every run core lends f a zero-copy native view
(CuArray, MtlArray, ROCArray) through an explicit canonical stream. The lending function
`withview` is internal (user decision 2026-12-18). Core applies pending changes/restores,
orders prior uses, takes an allocation hold and records completion even if f
throws. No Mantle lock spans vendor code. Concurrent Mantle use while lent rejects;
deleting nodes or the graph keeps the leased allocation. Untracked view
escape is invalid. If constructing the vendor header needs GPU-written dimensions,
core takes a coherent metadata checkpoint/lease outside locks before building that header;
zero-copy payload does not imply zero metadata synchronization. The lease preserves
that exact storage/shape version. Host dimensions are never fabricated from capacity.
Arbitrary vendor callbacks conservatively write as well as read; readonly resources need a qualified
read-only library recipe, not an unchecked callback bypass. The borrowed vendor
header cannot resize/rebind ownership outside the declared lease contract.

`input(g,foreign;stream)` brings a vendor array into a graph, as a default or per run.
Native allocation identity (including generation/context) joins payload aliases in
the device-owned weak root registry; raw pointer equality alone is insufficient.
The registry canonicalizes allocation ownership/byte hazards, not arbitrary array
headers. Preserve each independent foreign header's element type, dimensions,
offset/strides and import bounds. Ordinary views/reshape/reinterpret aliases retain
their specified geometry; a shared Mantle logical header's size changes propagate
to users of that header, not to unrelated foreign headers. Import/export never
silently patches a CUDA.jl/other vendor header's shape. A new lease obtains
the current qualified Mantle descriptor. Each new foreign import captures the supplied header
geometry; reimporting an old vendor header does not discover another Mantle
wrapper's GPU-written size. Use input(g,a) of that MantleArray when
shared logical size is intended. All overlapping data accesses, including
through different element types, still order against the same physical root; a
readonly/lease restriction cannot be escaped by importing another alias.
Retain the allocation owner, not only a mutable vendor array header. The stream
establishes initial readiness and lease/completion handoff. Caller must not
reallocate or mutate the foreign allocation outside the handoff protocol.
Imports cannot resize beyond their bound, relocate, arena-alias or evict.
Mantle drops its hold after all tracked uses; it never calls the foreign
allocator's free function. Cross-driver import additionally requires compatible
external memory/semaphore capabilities; otherwise use explicit copy.

## 3. Core types

Internal; listed because the verbs in section 4 receive or return them.

| type | what it is | lives in | protected by |
|---|---|---|---|
| `Device` | abstract; one object per hardware device and driver | the registry | registry lock (opening) |
| `DeviceRegistry`, `REGISTRY` | loaded device types, opened devices, the Vulkan instance | process | its lock |
| `Graph` | nodes as declared, named resources, profile and priority settings, plan; the flags `recompile`, `windowchanged`, `freed` | user | `Base.Semaphore(1)` (not reentrant; owner task checked); the flags are atomics (section 5) |

| `Plan` | compiled state: stages, placement, argument block, tables, recordings, `lastrun`; the flags `stale`, `unmapped`, `restore`, `running`; `compiles`, the number of compiles of the graph so far, carried from each plan to the one that replaces it (for debugging and tests) | graph | graph lock; the flags are atomics (section 5) |
| `CompileState` | the plan under construction; a copy of the nodes | compile | graph lock |
| `Node` subtypes | `KernelNode`, `ClearNode`, `DrawNode`, `Group`, `InputNode`, `HostBlock` (a fetch block), `OutsideSubmit` (a call between two submits), `HeadNode`, `PrepareNode`, `CopyNode`, `LoopNode` (nested structured control, retained until core chooses native or portable encoding), `RenderNode` (a pass, formed by compile), `BuildNode`, `ForeignNode`, `RegionNode` (retained selectable-operation recipe or fused region, with stable output identities), `VideoDecodeNode`, `PresentNode` | plan (its own copies) | graph lock |
| `CompiledNode` | queue, predecessors, barrier, command, cost, slots | node | graph lock |
| `Origin` | the Julia call that launched a node | node | immutable |
| `Kernel`, `DeviceKernel`, `KernelInfo` | one kernel: its function, the access per argument (declaration), its code (compile), and per device the native handle and `KernelInfo` (first use) | attached to the kernel's `CodeInstance` (`GPUCompiler.cached_results`), one per compiler configuration | the kernel's own lock; code/access immutable once filled; idle native entries may be dropped and recreated under §13 of execution-contracts.md |
| `Bound{R,E}` | a plan's argument slots for a resource/use epoch | plan | node uses |
| `MantleArray{T,N,D}` | its graph; shared resource state; optional view offset/dims/strides. An input is one too, with the state of the array it stands for | user | — |
| `GPUInt` | f(args...) over array sizes, array entries and Ints; a size names its array state and the runs submitted at the query | value | immutable; core keeps the old number while one exists |
| `ArrayState` | storage, dims, length source, capacity, cell, explicit lifetime, external allocation owner, sync state, holds, dependents, readers, but no reference to a graph; the freed mark is on the sync state only | shared by an array and its views | its sync state's lock |
| `Cell`, `NoCell` | an array's address and dims in the device's cell arena; `NoCell` for a fixed explicit scratch whose descriptor is compile-time placement | array state | cells written by applied changes, heads/prepares or compiler-inferred device resize! effects |
| `Region`, `Reserve`, `Committed`, `Evicted`, `Imported`, `Released`, `Unplaced`, `ArenaSlice` | device storage: pool region, sparse reserve, doubling region, host eviction copy, released; explicit scratch: unplaced metadata, then a plan-owned arena slice; Imported retains foreign allocation identity | array state | the array's sync state (host view); graph lock for placement; pool lock for blocks |
| `Arena` | one arena part: range, mapped bytes, tenants, sync state, holder | pool | its sync state (mapping, tenants); its condition (holder) |
| `SyncState`, `Access` | per shared resource: the accesses of what is not a run (host reads and stores, vendor views, eviction copies, applied change steps: last write and reads since), the last tokens of plans retired while naming it, pending changes, transfer lease, lent and freed marks. Runs are not recorded here (their last-run tokens, found through the plans naming the resource) | every shared resource | its `ReentrantLock` (never held while `acquire!` runs) |
| `namers` (on `SyncState`), plan inbox, plan sync lock | per resource, the plans naming it with their use from compile (an immutable snapshot, replaced at registration and retirement; composite members reach the plans naming the composite through their readers); per plan, the resources written by other runs, or changed or read from the host since its last look (a lock-free list), and the lock that orders its submissions against the plans it shares resources with | the resource; the plan | the resource's sync state lock (`namers`); the plan's sync lock (the inbox is lock-free) |
| `Token` | `(channel, value)`: a value a channel signals. Core's `passed(t::Token)` and `waitfor(t::Token)` call the device-type verbs `passed(ch, value)` and `waitfor(ch, value, timeout)` (section 4.2) | accesses, `lastrun`, retirements | immutable |
| `Change` subtypes | Pending requests: `Store`, `Resize`, `BuildAccel`, each with a device-wide sequence number. A Store owns its upload region and destination mapping into the parent (a byte span when contiguous). `CellWrite`, `BindPages`, `MoveStorage`, `MoveAccel` and `Restore` are prepared application steps, never pending requests. | sync state | sync state lock |
| `SubmitChannel`, `ChannelState` | abstract native endpoint and canonical shared queue state: timeline, lock, next value, failure domain and outstanding submissions. Aliases share the identical ChannelState. | device / endpoint aliases | ChannelState.lock for enqueue; waits outside locks |
| `Recording{N}` | one recorded part of a segment, written once. A segment is a list of parts: recordings and `BuildRecording`s | plan | — |
| `Submission{T}` | a token and the command objects to recycle once it passed | channel | channel lock |
| `Builder` | a device type's recording in progress; a value that never escapes the call that made it (`record!`, a submission's change prefix, the re-recording of a `BuildRecording` or a window-sized segment) | stack | — |
| `Deps` | explicit predecessor command IDs and the derived barrier, including internal commands of one recipe | compiled node | immutable |
| `CompiledDispatch`, `CompiledCopy`, `CompiledBuild`, `CompiledRender`, `CompiledDraw`, `CompiledLibrary`, `CompiledHead` | what compile decided for one command; `CompiledCopy(NoCopy())` is a barrier-only command (including the transition to presentation) | compiled node | immutable |
| `TLAS{D}`, `BLAS`, `InstanceRange`, `RangeEntry` (`mask`, `active`), `MemberSet` | resizing-and-raytracing.jl (acceleration-structure sketch); `builtcount`, the count of its last Build, which that binding's Update uses | user | the structure's sync state |
| `BuildRecording` | a plan's TLAS or BLAS build or refit in its own command buffer, on every device type (Vulkan records the count, Metal the storage). A change that alters what it recorded, or a Build that sets a new `builtcount`, marks it; the run re-records the marked ones after the change prefix (nothing is detected at run) | segment parts | the structure's sync state, held by the run |
| `Window`, swapchain generation | size, pending size, current generation with holds; the swapchain images acquired and not yet presented (the window is their one owner) | user | the window's lock |
| `GPURef` | a value box: one slot in device memory with inferred shader read/write effects and scheduled host stores | user | the slot's sync state |
| texture table, sampler table | the device-wide descriptor tables, with free lists | device | the table's lock, a leaf (section 5) |
| `Pool`, `Inbox` | blocks per kind, retiring list, eviction list; lock-free inbox for finalizers | device | pool lock (a leaf); none (inbox) |

Callable resource captures participate in location, holds and access inference
just like explicit arguments (execution-contracts.md §7; DECL-12/13).

The access per argument of a kernel or shader is derived at declaration,
before any compile: from a declaration next to the function for a call with
no Julia body, else by the taint walk over the kernel's typed Julia IR through
the device type's interpreter (`argument_usage`, `kerneltouches`,
`shadertouches`, `vertextouches`, `fragmenttouches`, `kernelinterpreter`,
`kakernelaccesssignature`, `intrinsic_usage`). It is stored in the `Kernel` at
its `CodeInstance`, not in `KernelInfo`. `dependencies!`, `barriers!` and the
read-only check (section 2.2) read it.

### Core-only helper entries

These have one shared implementation and are not consumer APIs or backend hooks.

| Helper | Internal contract |
|---|---|
| checkowner(g, args...) | Validate that all arrays in the arguments belong to g, including callable/keyword GPU resources. Arrays of other graphs, devices or vendors reject and name input(g, x); host sources use the staged-copy definition. |
| record(target, f, args) | Way 2 of call!: run f once on arrays with the recording device, collect its launches and publish them together, or report why it could not be recorded (execution-contracts.md §16.1). |
| queuepolicy!(dev,policy) | Test-only DefaultQueues/SpreadQueues placement override with identical numerical/ordering semantics. Applications use Graph priority and resource/control declarations; this is not a public queue-routing API. |
| trim!(dev) | Private core cache maintenance, neither exported nor declared public. Release eligible empty caches after passed retirements, without waiting for live uses or unmapping live array pages. Core pressure handling and memory-accounting fixtures may invoke it; applications do not. |
| `choose(dev, op)`, `rewrite_operations(nodes, dev)` | Pick one of a package's `variants` from the caller's request, measured or shipped choices, or the first legal one; replace the operation by its `launches` while baking (execution-contracts.md §9). |

## 4. Device-type verbs

[Execution contracts](execution-contracts.md) are part of this API: §2 fixes
prepare/claim/accept/publication and terminal failure; §3 completes factories,
object destruction, foreign streams and video; §4 defines presentation retirement.
Sections 6–16 complete capability, timestamp and memory-class verbs and their
ownership. These companion signatures are part of the same exclusive boundary.
The submission and presentation operations are separate. Native calls can fail;
a no-fail driver guarantee is not an API precondition.

The only functions a device type (`src/vulkan`, `src/metal`, `ext/`)
implements, at the signatures core calls. For every verb: it dispatches on
the device (or an object of it) as its first argument; it takes no Mantle
lock unless stated; it does not call into core except through the functions
named here; it reports unsupported paths through capabilities before compilation. Preparation
and object creation may fail; errors after token claim follow the terminal
failure contract. Normal WSI status is a structured result, not device loss.

### 4.1 Device

| verb | called by, when | contract |
|---|---|---|
| `hardwarekeys(T, registry)` | `devices()`, under the registry lock | The keys of the hardware devices this device type can open. Creates no driver objects beyond enumeration. |
| `T(key)` | the registry, once per key | The device object; driver objects are created on first use, not here. |
| `caps(dev)` | core, at compile and at declaration | An immutable record of facts the device type reports; core decides from them (required schema in execution-contracts.md §6). Fields: `sparseresidency`; `accelbyaddress`; the device's limits; the largest single allocation; the sparse page size and the device's sparse address space (core's `reservesize` and `sparsethreshold`); the driver's job timeout and whether the device drives a display (core's submission budget); the roofline inputs of `costs!` and `schedule!`: throughput per element type, memory bandwidth, whether a transfer queue exists, the cost of a wait between queues (internals.jl core cost sketch: `caps(dev).throughput[T]`, `.bandwidth`, `.transfer`, `.crossqueuecost`); the inline store limit and alignment (`.inlinestore`, `.inlinealign`: 65536 and 4 on Vulkan, `vkCmdUpdateBuffer`); the capability flags for geometry stages, graphics, mesh pipelines, procedural traversal, ray-tracing pipelines and tessellation (Appendix A, `supports_*`). |
| `config(dev, f)` | `kernel!`, before `compilekernel` | Immutable compiler/feature/ABI/group/math/specialization configuration of kernel f; execution-contracts.md §6. |
| `countsource(dev)` | core, at record and run | `CountRecorded()` (Vulkan) or `CountFromMemory()` (Metal): where a TLAS or BLAS build gets its count. |
| `queuekinds(dev)` | core's queue policy | The queue kinds the device has (graphics+compute, compute, transfer, sparse binding, video decode, present), with the number of queues of each and their priority classes. |
| `memoryclasses(dev)`, `budget(dev, heap)` | core allocator before acquire | Native memory-class/heap facts and available-byte estimate per heap with provenance. Core budget(dev) aggregates distinct device-local heaps. Unified/host/opaque accounting and pageable copies follow execution-contracts.md §12. |
| `instancerecordtype(dev)` | the TLAS records kernel | `VkAccelerationStructureInstanceKHR` or `MTLIndirectAccelerationStructureInstanceDescriptor`. |

Not device-type verbs: `submissionbudget(dev)` (the GPU time one submission
may take; shorter for a graph while one with a higher priority exists, execution-contracts §3),
`sparsethreshold(dev)` (the bytes below which a resizable array
doubles in the pool instead of moving into a reserve) and `reservesize(dev,
need)` (the address space of one reserve) are core functions computed from
`caps(dev)` fields; a device type reports facts and core decides (plan,
"Submission split: estimated", Arrays; rule 1).

### 4.2 Channels and submission

| verb | called by, when | contract |
|---|---|---|
| `preparesubmit(ch, parts, waits, signals)` | core before claim | Fallible packet preparation; no enqueue, device allocation or pressure. Reuse prepared packet capacity in steady state. |
| `submitnative!(ch, value, packet)` | core under canonical ChannelState.lock after claim | Enqueue prepared work and signal value; no present, allocation or host wait. Any exception poisons the native failure domain; no counter rollback or reuse of potentially live objects. |
| `presentnative!(ch, request)` | run after ALL stages are accepted/published, outside record locks | Structured outcome and independent retirement evidence; may block in WSI, serialized on canonical queue lock. See execution-contracts.md §§2,4. |
| `passed(ch, value)` | core's `passed(::Token)` (release engine, waits) | Whether the GPU signalled `value` on `ch`. Non-blocking. |
| `waitfor(ch, value, timeout) -> Bool` | core's `waitfor(::Token)` (host reads, host nodes, pressure) | Blocks until `value` passed on `ch` (`true`) or `timeout` seconds elapsed (`false`; `Inf` waits without limit). A GC-safe call (`@ccall gc_safe = true`). Never called with a sync-state, channel, pool or window lock held. |
| `recycle!(ch, objects)` | the release engine, once a submission's token passed | Returns the command objects of a submission to the device's free list. On Metal the free list holds allocator and command-buffer pairs (plan, Metal, "Channels"). |
| `bindpages!(ch, token, binds, waits)` | core's `sparsesubmit!`, under the channel lock, the token claimed | A queue operation binding pages (Vulkan and Metal through the device type's one sparse-binding helper, only APIs that actually support queue-ordered buffer mapping), waiting on `waits`, signalling `token`. Prepared before claim; enqueue errors use the same terminal rule as `submitnative!`. |
| `unbindpages!(ch, token, unbinds, waits)` | as `bindpages!` (for core-managed idle arena pages) | The same, unbinding. |

A Token names canonical ChannelState plus a value; endpoint aliases share identity.
Core passed(Token) checks native completion and device health. Core
waitfor(Token;timeout=Inf) calls the native wait outside locks; false with a finite
deadline throws WaitTimeout and preserves all pending holds/tokens. It never
infers device loss from elapsed time or multiplies a watchdog interval into a
completion proof. Native device-loss/enqueue errors retain terminal quarantine.
ChannelState.next is core data, never a second backend counter.

### 4.3 Memory

| verb | called by, when | contract |
|---|---|---|
| `rawalloc(dev, kind, bytes, constraint)` | the pool's `tryacquire!`, under the pool lock | One block of `kind` (`Buffers`, `Unified`, `Readback`, `Images`, `Accel`) meeting `constraint` (alignment, usage). A driver call, not a GPU wait; runs no finalizer. The only call site of `vkAllocateMemory` (and of `cuMemCreate`/`hipMemCreate` for blocks). |
| `rawfree(dev, block)` | the release engine | Frees a block whose last use passed. |
| `createreserve(dev, bytes)` | core's growth decision, before any lock | A `Reserve`: sparse buffer, placement-sparse buffer (added to the device's residency set), or reserved address range; no pages mapped. `bytes` is core's `reservesize`. |
| `imagerequirements(dev, spec)`, `placeimage(dev, region, spec)` | core image creation | Query native size/alignment/memory-type/dedicated constraints, then bind an image to a core-owned region. spec and lifetime: execution-contracts.md §3. |
| `placeaccel(dev,path,backing)` | AS materialization | Create/bind the selected native representation using core-supplied compatible committed buffer/heap backing or an admitted opaque-allocation ticket. No backend allocation policy. Array sparse reserves are not implicitly AS backing. |
| `accelsizes(dev,path,spec)` | AS materialization | Requirements for the full geometry/layout/count-bound/build-flags signature: native storage bytes/alignment/backing class, separate Build/Update scratch requirements and qualified copy/compact/update constraints. Core caches and plans them. |
| `emitcopy!(builder,node,cmd::CompiledAccelCopy,deps)` | Explicit AS maintenance | Encode core-selected Clone/Compact from frozen source/destination generations with complete dependencies. Capability-qualified only; no allocation, sizing, policy or host wait during encode. |
| `emitaccelquery!(builder,node,cmd::CompiledAccelSizeQuery,deps)`, `accelqueryresult(dev,slot)` | Core compaction metadata job | Encode a compact-size query into a core-held native result slot; retrieve only after its tracked token/visibility. Retrieval does not enqueue or wait. Slot allocation/retirement and the checkpoint belong to core, not a backend maintenance loop. |
| `acceladdress(dev, as)` | the TLAS code (cell write) | `vkGetAccelerationStructureDeviceAddressKHR` or the Metal resource ID. |
| `objectbytes(dev, native)`, `destroy!(dev, native)` | accounting / release engine | Known native bytes (unknown tracked separately) and destruction after GPU and any presentation retirement. Full creation/destruction contract: execution-contracts.md §3. |

### 4.4 Compile

| verb | called by, when | contract |
|---|---|---|
| `compilekernel(dev, kernel, config) -> (native, compiled::Bool)` | `kernel!` at compile, with no lock held other than the graph lock (compile runs under it) and the kernel's own | Fills the kernel's code if it is missing and its entry for `dev`; the `Kernel` is the only store, no device-type cache. `compiled` says whether this call compiled (core's per-device counter adds it up). |
| `kernelinfo(dev, native) -> KernelInfo` | `kernel!` | Native register/shared-memory facts, group limits and occupancy where available, plus instruction/memory-operation counts from compiled IR. Unavailable native queries yield explicitly marked estimates or bounds, not invented measurements (execution-contracts.md §6). Stored in the device entry; per-argument access is in the `Kernel`. |
| `compiledraw(dev, pipeline, argtypes, formats)` | core's pipeline cache on a render-pipeline miss | Creates the native pipeline for the supplied stages, device-side argument types, fixed state and formats. Cache lookup, invalidation and publication are core's, over device-owned storage. |
| `compilebindings(dev, spec)` | `bindings!` | Descriptor objects for the frozen binding layout core decided; spec contains no mutable Mantle plan/resource state. |

Core's `pipeline!(compileverb, dev, pipeline, argtypes, formats...)` owns the
shared cache algorithm. The key includes each shader's code identity and the
compiler configuration as well as the pipeline value, argument types and
formats: editing a shader invalidates its entry even when its function object
keeps the same identity. Cache bookkeeping uses a short lock; compilation,
allocation and pressure happen outside it. A per-key entry serializes the
first native compilation, as a compute `Kernel` does. Equal keys produce one
native pipeline per device. A device verb contains no second cache.

### 4.5 Record

| verb | contract |
|---|---|
| `Builder(dev, kind)` | Command objects of the queue kind (Vulkan: its queue family) from the device's free list; any queue of that kind can run them. A value that never escapes the call that made it: `record!`, a submission's change prefix, or the re-recording of a `BuildRecording` or a window-sized segment. |
| `emitdispatch!(b, node, cmd::CompiledDispatch, deps)` | The barrier in `deps`, then the launch as core decided: direct, indirect, or fixed-capacity with entry predication. A `when!` flag gates its indirect count/range or its entry predicate; no host flag read. |
| `emitcopy!(b, node, cmd::CompiledCopy, deps)` | As `emitdispatch!`. Also a change's copy (`node = nothing`, `deps = Deps((), ())`): an upload region to storage, a cell copy, a move, a restore. |
| `emitstore!(b, dst, upload)` | An inline store within the `caps(dev)` limit in a change prefix: the bytes of the store's upload region (written at the store's call) written into `dst` inside the submission. Vulkan: `vkCmdUpdateBuffer` (at most 65536 bytes per call). Device types without an inline store report a limit of 0 and get a copy from the upload region (`emitcopy!`). Allocates nothing. |
| `emitbuild!(b, node, cmd::CompiledBuild, deps)` | A TLAS or BLAS Build or Update with the count in `cmd` (Vulkan: recorded, `builtcount` for an Update) or from a cell (Metal). |
| `beginrender!(b, node, cmd::CompiledRender, deps)`, `emitpieces!(b, node, natives)`, `endrender!(b)` | A render pass: its barrier (target layouts, and the fixed barrier from compute, copy and build writes to vertex, index, indirect and fragment reads), then its pieces in list order (Vulkan: one `vkCmdExecuteCommands`, the pass begun with `VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT`; Metal: `executeCommandsInBuffer` per piece). |
| `recordpiece(dev, node, region, emit) -> native` | Creates a piece builder, calls core's `emit(builder)` callback, then finishes it; never walks the draws. The callback calls `emitdraw!` per compiled draw, with no barrier. Each piece binds its own pipelines and viewport/scissor (no inherited state). Vulkan: secondary command buffer with rendering inheritance formats; Metal: indirect command buffer. Allocates no device storage: its region was acquired before. |
| `bindindices!(b, node, storage)` | An index-buffer bind inside a render pass, by handle. |
| `emitdraw!(b, node, cmd::CompiledDraw)` | One draw inside a piece, binding its pipeline and argument slots; called by core's piece walk. |
| `emitlibrary!(b, node, cmd::CompiledLibrary, deps)` | A library call written into the recording (cuDNN into the CUDA graph). |
| `finish(b)` | The recording. |

For all builder verbs: `deps` is complete and core's (predecessors and the
derived barrier). CUDA/HIP add a node with those edges; Vulkan and Metal
record the barrier and the command, the barrier through one helper shared by
the verbs (the only call site of `vkCmdPipelineBarrier2`). `node` is the
plan's node (CUDA/HIP keep a handle per node) or `nothing` for
changes. Record compiles nothing, allocates no device memory, uploads
nothing, submits nothing and reads no mutable resource field.

### 4.6 Arrays

| verb | contract |
|---|---|
| `devicearg(dev, a)` | The one conversion to the type the device's compiler wants (`LavaDeviceArray`, `MtlDeviceArray`, `CuDeviceArray`, `ROCDeviceArray`). Core supplies prepared/frozen layout metadata (root, offset, dims, strides); recorded dynamic descriptors come from argument slots. This verb does not authorize reading live mutable resource state while recording. |
| `vendorview(dev, region, T, dims, strides)` | Borrowed native array over core-owned storage; lease and foreign-channel ordering are core’s. See execution-contracts.md §3. |

### 4.7 Windows

| verb | contract |
|---|---|
| `openwindow(dev, width, height, options)` | Native window + surface/layer; main-thread creation/destruction. |
| `surfacecaps(w)` | Per-surface formats/colour spaces, usage, present modes/families, image counts, extent limits and retirement mode. |
| `presentpassed(record)` | Nonblocking presentation retirement evidence; independent of rendering tokens. |
| `createswapchain(w, width, height; oldswapchain)` | A new swapchain generation. Called by the presenting graph's next run after a resize (`applywindows!`), under the window lock. |
| `acquirenext(sc)` | `(result, index, semaphore)`; may block; called before the run's other locks, with only the graph lock held. |
| `surfacesize(w)` | The surface's current size (for OUT_OF_DATE). |

### 4.8 Textures

| verb | contract |
|---|---|
| `tableentry!(dev, table, index, texture)` | A host write of a descriptor into an unused index of the device-wide texture table (not a recorded command; descriptorsets.adoc:793-807). Called under the table's lock. |
| `samplerentry!(dev, table, index, sampler)` | The same for the device-wide sampler table; a sampler value interns a held SamplerEntry with token-based retirement (execution-contracts.md §11). Called under the table's lock. |
| `imageformat(dev, T)` | The one format table: element type to the device's format, for targets and textures alike. |

### 4.9 Native contract extensions

The following sections of execution-contracts.md extend the verb tables above.
They belong to the same required native boundary; implementation may not treat
them as optional merely because their full signatures are in the companion.
The links supply the full contracts, rather than alternative versions of them.

| boundary | authoritative detail |
|---|---|
| Queue construction/identity, prepared submission, native destruction, image requirements, foreign streams/views, video | [§3: native factories and destruction](execution-contracts.md#3-native-boundary-factories-recording-and-destruction) |
| WSI requests, results and independent retirement | [§§2–4: presentation retirement](execution-contracts.md#4-presentation-retirement) |
| Enabled capability schema, compiler configuration, host visibility and external bridges | [§6: capability schema](execution-contracts.md#6-capability-schema-and-qualification-matrix) |
| Shader ABI and ray queries | [§7: shader arguments](execution-contracts.md#7-shader-arguments-and-ray-queries) |
| Raster fixed state and timestamp instrumentation | [§8: raster state](execution-contracts.md#8-raster-state-without-duplicated-policy), [§10: profiling](execution-contracts.md#10-profiling-and-counters) |
| Texture/sampler generations, reset, heap facts and native object accounting | [§11: texture/reset](execution-contracts.md#11-texture-restoration-samplers-and-device-reset), [§12: memory](execution-contracts.md#12-memory-classes-pageable-eviction-and-explicit-transfers), [§13: cache ownership](execution-contracts.md#13-cache-ownership-and-pressure) |
| External allocation identity, closed library recordings, native regions, transport and communicator facts | [§§3/16: composable native leaves](execution-contracts.md#16-composable-regions-resource-effects-and-review-corrections); foreignallocation, recordlibrary, recordregion, emitregion!, transfercaps, emittransfer!, communicatorfacts and recordcommunication |

## 5. Ownership and locks

The linearization and lifetime arguments are in [execution-contracts.md §1](execution-contracts.md#1-synchronization-and-lifetime-argument). Canonical queue state and submitted-prefix publication are required even on failure.

| state | created by | released by | protected by |
|---|---|---|---|
| device objects, Vulkan instance | the registry | process exit | registry lock |
| pool blocks | `rawalloc` via `acquire!` | the release engine via `rawfree` | pool lock (leaf; no GPU wait inside) |
| a region, an upload region, a plan, a recording | `acquire!` (an upload region at the store's call) / compile / record | `retire!(pool, x, tokens)`, released when the tokens passed | the inbox (lock-free) then the pool lock |
| an array's storage, dims, pending changes | constructor, `resize!`, stores | the last hold (below) | the array's sync state |
| an array's holds | each node that uses it, also in other graphs through an input; each TLAS or BLAS that contains it; its own graph while no node has used it yet | deleting the node (judged at the next `run!`), `free!(g)`, the graph's finalizer through the pool's inbox | atomic compare-and-swap; never 0 → 1 |
| the last hold | the holder that drops it | under the array's record lock: pending changes dropped (their upload regions retired), storage swapped for `Released()`, the old storage retired with the last tokens, the array taken off the eviction list, the cell released | the array's sync state |
| a cell | persistent/imported array metadata, or plan-owned metadata for explicit resizable scratch (fixed scratch may use NoCell) | at the last hold; arena backing remains plan-owned | written by applied changes/heads/prepares and inferred device resize! metadata writers |
| graph nodes, plan | declaration, compile | `free!(g)` / finalizer | graph semaphore; one declaring task |
| a `GPURef`'s slot | `GPURef(g, v)` | like an array | the slot's sync state; written by scheduled host stores or declared kernel writes with inferred effects |
| tokens, outstanding submissions | `submit!`, `sparsesubmit!` | `recycle!` once passed; failed-domain objects quarantined until teardown | canonical ChannelState.lock shared by aliases |
| an arena's mapping and tenants | compile, `bindunmapped!`, `unmapidle!` | `free!(g)` (untenant) | the arena's sync state |
| an arena part's holder | `holdparts!` at the start of a run | `releaseparts!` after its last stage | the arena's condition |
| a window's size, swapchain generation and acquired images | `resize!(win)` / `applywindows!`; the run's acquire | holds of the window and of runs that acquired; an image not submitted for presentation goes back to the window on Again/throw; an enqueued present retains an independent completion hold | window lock |
| a TLAS's or BLAS's slots, members, storage, scratch, capacity, `builtcount` | `push!`, `delete!`, `resize!` of a source, geometry changes | like an array: the last node or TLAS that uses it | the structure's sync state (`change!`) |
| a `BuildRecording`'s command buffer and its re-record mark | the run (marked ones); the change that alters what it recorded (the mark) | retired with its last token when replaced | the structure's sync state, held by the run |
| compiled compute kernels | the `Kernel` at its `CodeInstance`, with one native entry per device | code metadata follows CodeInstance; idle native entries obey the bounded core cache (execution-contracts.md §13); reset creates a new device generation | the kernel's own lock |
| graphics pipelines | device-owned caches with the keys in section 4.4, including shader code identity and compiler configuration | code invalidation, bounded idle-cache pressure or device teardown; active/token holds retain native objects (execution-contracts.md §13) | cache bookkeeping under a short cache lock, native compilation outside it; publication serialized per key |
| texture table entries | an Image storage generation on first compiled use (tableentry!) | that generation's final GPU uses; restored images get fresh indices | the table's lock (a leaf) |
| sampler entries | core weak value cache; compiled users hold SamplerEntry (samplerentry!) | last active/cache/token hold, independently of Image lifetime (execution-contracts.md §§11/13) | table/cache leaf locks |
| selection table | the device; entries published by tune! after verification | device lifetime or code/configuration invalidation | its own leaf lock; no compile, allocation or GPU wait inside |
| an array's readers | the composites built from it: TLAS, BLAS, a screen (a redraw mark) | the reader's `delete!`, or its end | an immutable snapshot, replaced under the array's lock and counted per reader |
| an evicted resource's host copy | eviction under pressure | `Restore` (after its upload's token) or the last hold | the resource's sync state |
| a composite's members (TLAS, BLAS, tables, render objects) | the composite | its end, or `delete!` of the range | holds; changes on the composite's record |

Flags written without the graph lock are atomics (`@atomic`); each is set by
the function that makes the change and cleared by the run or compile that
consumes it:

| flag | on | set by | cleared by |
|---|---|---|---|
| `recompile` | graph | `markstale!` (a dependency changed, explicit scratch beyond its placed bound or a persistent candidate/shape dependence), a window resized beyond its capacity, a failed compile | `recompile!` |
| `windowchanged` | graph | `resize!(win)`, OUT_OF_DATE, SUBOPTIMAL | `applywindows!` |
| `freed` | graph | `free!(g)` (after its re-entry check) and the graph's finalizer | never |
| `stale` | plan | `markstale!` | the recompile that replaces the plan |
| `unmapped` | plan | `unmapidle!` under pressure | the run that binds the pages again |
| `restore` | plan | eviction of a resource it names; `restore!` of an already-evicted array with no prepared storage | the run that restores |
| `running` | plan | the run, before its first submission | the run, after its last stage |

Changes to an array with readers lock the array and its readers together
(`lockexpanded`) and pend each reader's update; the capacity a new total needs
is allocated by the submission that applies the build (scheduled, like every
change). A run pends transitive readers’ updates after each accepted segment, before
releasing its expanded record locks, including when a later segment fails. Other submitters
publish their writes and reader updates under the same rule: a concurrent
trace cannot see new geometry before its BLAS/TLAS update is pending.
Between graphs, a plan naming a composite is among its members' plans,
through their readers: a stage writing a resource waits for the complete last
runs of the other plans naming it, a stage reading one from its inbox for
those of its writers. Submitters that are not runs expand a composite to its
members, transitively (TLAS to its BLASes and range arrays, BLAS to its
geometry), and wait for and record the expanded
uses.

Lock order, everywhere: graph lock → the run's hold on its arena parts, by
part id → window lock → plans' sync locks by (device identity, plan id) (a stage: its own,
those of the plans sharing what it writes and of the plans naming its inbox
resources; anything else: those of the plans naming the resources it
touches) → sync states by
(device identity, resource id) (an array and its readers together, through `lockexpanded`) →
channel lock. The pool lock, the
inbox, the selection, texture and sampler tables' locks and a
plan's `runend` lock are leaves (`runend` guards the plan's `between` flag,
set under stage 1's record locks and cleared when the last stage is
submitted; a change that would make the plan stale waits on it, holding no
lock). `acquire!` is never called with a sync-state, channel or pool
lock held. No lock is held while vendor code runs; the caller exclusively owns the
foreign stream during the scope. Signal failures quarantine the lease hold.

Checks that keep the order: `lockgraph(g)` throws when the calling task holds
an arena part of `g`'s plan; `holdparts!` throws when the task would wait for
a part while holding one with a higher or equal id. The host waits (section 2.3,
`run!`) only with the graph lock and any run arena-part holds held, never with
a sync-state, channel, pool or window lock.

## 6. Invariants and the tests that check them

Cases named below are target acceptance gates, not assertions of implementation.
Old tests pinning changed signatures/limitations migrate as recorded in the ledger.

| Invariant | Required acceptance |
|---|---|
| One native boundary/core policy owner | Vocabulary/arity, driver-call, globals/probe, Aqua/JET and source-deletion checks. |
| A graph owns its arrays | One array used by sibling Groups and, as an input, by other graphs; contents survive replay, recompile and free!(g) while another graph uses them; memory comes back at the next run! after the last node is deleted, without a GC; scratch as an input rejects. |
| Inputs need no new bake | Alternate two arrays per run with constant compile/record counters; overlap, size, type and device errors reject before submission; a producer waits for the reader of its last output. |
| call! gives the same result in all three ways | One function forced through a definition, the recording and between two submits; no recording device in any returned or stored array; a recording that stops leaves no node. |
| A write reaches the next run | Write a, then b, while another task runs the graph: no run sees b without the a before it, and no run sees a write made after its run! call, also in split loops and while earlier runs are unfinished. |
| Writes and runs do not pile up | 10^4 full and 10^4 overlapping partial writes without a run hold at most the size of the array; with a slow graph at most `ahead` runs are unfinished when run! returns; a write never waits for a run. |
| Compiling ahead | compile!(g) in a task of another thread while a second graph runs every 16 ms: no frame of that graph waits for a kernel, the first run!(g) afterwards compiles and records nothing, and peakbytes(g) is the same before and after that run. Building the graph in that task submits nothing. |
| Kernel errors name their origin | error(...) in one element of one of two graphs: wait throws for that graph only, with node, source line, message and index; nothing more of it is submitted, the other graph gives its usual result. The error is thrown once, and a run after it works when the cause is gone. |
| Appending | push! from every invocation up to exactly capacity: all elements are there once, length(a) follows, the next launch over length(a) sees them. One more is a kernel error. reserve!(a,n) returns 0 when n slots do not fit and the size counts only reservations that fit. |
| Fetch blocks | The calls of one block keep the order of trips and runs, a slow one delays only what needs its flag and, through `ahead`, run!. An error stops further submissions and blocks and reaches wait(g). The result of a block in a kernel rejects at declaration. |
| free!(g) stops a run | With a loop that would run for seconds, free!(g) returns after the submitted parts, nothing of g is submitted later, an array used by another graph stays readable, and a wait(g) in another task throws. |
| A window next to long work | A graph of priority 1 beside one of priority 0 with 10 s of small launches: no frame waits for more than two submissions of the other graph, the two share no scratch, and both give the results they give alone. |
| Memory pressure follows the next use | Two graphs and one graph larger than the memory limit give the same results as at full residency; bytes moved match the next-use order. |
| One resource per allocation | Root/view/import alias hazards, readonly checks, allocation-generation ownership and proven-span qualification. |
| One size query and inferred mutation effects | Base.length/size and device resize! through captures, loops and library kernels; KL-01–16 migrated/extended, checked producer scatter and live scratch blocks. |
| Atomic declaration | Invalid target/shape/control/generated prepare leaves nodes/holds unchanged. |
| One command DAG | Multi-command prefix/head/build/library edges, with a DAG-backend missing-edge negative control. |
| Safe scratch reuse | Two unordered readers on different queues; reuse waits for both, even when the last-listed reader finishes first. |
| Replay and plan replacement order | Every root follows previous tokens, including disjoint replacement plans; accepted-prefix tests retain partial work. |
| Geometry reads use a matching build | Same-segment deform -> query/trace, build -> deform, and failure before a later build; transitive dirty versions survive. |
| Resource lifetime follows actual uses | Holds/free/GC, retired plans/native tables, imported leases and snapshots; memory returns after wait/sweep/trim. |
| Native loss differs from deadline | Long legal cross-queue dependency chain yields WaitTimeout without poisoning; actual disposable-context loss quarantines. |
| Control composes | Nested Newton/Krylov/line-search and model loops, also when the inner one is split; zero trips for a GPU flag that is 0 at the start and for an empty array as flag; one trip for the flag of a fetch block inside the loop; metadata refresh, conditional clear/draw and proper collective tails. |
| Candidate growth re-emits the operation | Change candidate command count/workspace while keeping output roots; reference matches fresh declaration. |
| Steady recorded replay stays cheap | No unreported compile/record/device allocation; all temporary prefix encoding is counted; compile/plan-byte scaling is measured separately. |
| Image/presentation correctness | Actual sampled/storage texels, subresources/resolve, conditional shadow reset, swapchain resize and independent present retirement. |
| Native acceleration remains qualified | Modern launch/control/indirect/library/peer/collective features each need facts + compiler + native execution + measured consumer benefit. |
| Named use cases run real programs | DNN/ray/raster/editor/FEM/particles/LLMs and representative training/communication gates; GPUArrays alone is insufficient. |

## 7. Corner cases

- Views cannot be resized separately; aliases retain root hazards. Deleting
  a Group deletes its nodes; arrays that only they used are freed at the next run!.
- Replacing the only node of an array between two runs keeps the array.
- Scratch cannot be an input of another graph; reject before node publication.
- Only inputs and the explicit transport operation admit arrays of another device. Raw
  foreign arrays/pointers require input before becoming resources.
- Explicit Group work never silently declares into its parent.
- A kernel/functor capture is an argument resource; invalid captured device/owner
  fails before node or hold publication. Bool-array flags require exactly one element.
- Device resize! cannot allocate, grow physical storage or synchronize a grid.
  Checked invalid dimensions reject; producer writes use bounded descriptors.
- Internal prepare/copy/build nodes participate in repeated regions, and so do fetch blocks
  and calls between two submits. Core splits the loop where the
  GPU has to wait for the CPU.
- run!, wait and free! of a graph from its own fetch block throw, and so does Array(a) of an
  array the running graph writes. Out-of-order hold acquisition rejects before
  waiting. Arbitrary user task cycles are not proved deadlock-free by this rule.
- No part of a split run sees host stores made after its run! call; they wait for the next
  run. Capacity/specialization changes it cannot follow stay deferred; other submitters wait
  outside all locks.
- Minimized windows skip the run and wake screenshot waiters with the documented
  error. Native present OOM retry preserves a completed frame and does not replay it.
- Imported storage cannot grow past its bound or be relocated/evicted/pool-freed.
  Foreign mutation/reallocation outside explicit handoff violates the import boundary.
- A host wait deadline is WaitTimeout, not DeviceLost. Pending objects remain live.
- RNG advancement follows executed regions and explicit shared-state ordering;
  graph recompilation never reseeds it.
- Dynamic snapshots capture payload and metadata together and retain submitted
  results after Graph teardown; no public Plan/record! lifecycle is required.

## 8. Driver entry points in one place

Each driver entry point is called from exactly one function, per device type
(plan, "Checks that fail when a rule is skipped"). Where several verbs need
one entry point, they share a helper, as the emit verbs share the barrier
helper.

| entry point | the one function that calls it |
|---|---|
| `vkAllocateMemory` | `rawalloc` |
| `vkQueueSubmit2` | `submitnative!` |
| `vkCmdPipelineBarrier2` | the Vulkan builder's barrier helper used by every emit verb |
| `vkFreeMemory` | `rawfree` |
| `vkQueuePresentKHR` | `presentnative!` |
| `vkQueueBindSparse` | the Vulkan sparse-binding helper (private `bindsparse!`) used by `bindpages!` and `unbindpages!` |
| `vkCmdUpdateBuffer` | `emitstore!` |
| `vkWaitSemaphores` | `waitfor` |
| `vkGetSemaphoreCounterValue` | `passed` |
| `vkAcquireNextImageKHR` | `acquirenext` |
| `vkCreateSwapchainKHR` | `createswapchain` |
| `vkCmdBuildAccelerationStructuresKHR` | `emitbuild!` |
| `vkGetAccelerationStructureBuildSizesKHR` | `accelsizes` |
| `vkCreateAccelerationStructureKHR` | `placeaccel` |
| Metal `commit` on an `MTL4CommandQueue` | `submitnative!` |
| Metal residency set `addAllocation`/`removeAllocation`/`commit` | the Metal residency helper (private `residency!`) used by `rawalloc`, `rawfree`, `createreserve`, `bindpages!`, `unbindpages!`, and by compile for a plan's own set (its ICBs, argument memory and pipelines; plan, Metal, "Compiled form") |
| `cuGraphLaunch`/`hipGraphLaunch` | `submitnative!` |
| `cuMemMap`/`hipMemMap` | committed unused-region preparation only; not queue bindpages! (execution-contracts.md §3) |
| `cuMemUnmap`/`hipMemUnmap` | native destruction of idle committed VMM storage; never queue unbindpages! (execution-contracts.md §3) |

Native conditional-region mechanisms are selected only through enabled facts.
Portable launch/draw control uses conditional scopes, indirect counts or entry
predication, chosen by core (execution-contracts.md §3, "Baking loops"); conditional
clear semantics are a core operation recipe (§16), never a backend policy fork.
`vkDeviceWaitIdle` belongs only to waitnativeidle!(ch) during teardown/debugging
(execution-contracts.md §6); ordinary waitidle(dev) waits a token snapshot.

## 9. Allowlists

- **Mutable globals:** `REGISTRY` (the device registry). Nothing else, in
  core or in a device type.
- **Probes** (`hasmethod`, `applicable`, `hasfield`): none.
- **`@static Sys.is*`:** only in `Mantle.jl`'s include block.
- **`isa`/`typeof` on device or node types:** none.

## 10. Implementation and qualification gates

CPU-only native qualification can load Lavapipe_jll before registry/instance
creation to expose a software ICD. This is test-environment/provider setup, not
an application API requirement; explicit software devices remain available to CI.


The linked sections specify target contracts; implementation and native/consumer
evidence must satisfy them before the phase named. Any remaining protocol design
obligation is identified explicitly below, rather than hidden as an open name.

- **Direct restore qualification** (phase 4, ledger F74/P4.A31): qualify native
  host-page access or initialization of a private CPU-visible final destination,
  source/destination retention, retry cleanup and ordered cell publication
  (execution-contracts.md §12). Core-owned HostCopy storage meets the direct
  path's requirements. Local primitive results are in experiments/direct-host-2026-10-21;
  replacement integration, capacity and performance gates remain. A failure
  must first be debugged and fixed; it does not justify a second transfer path.
  A staging fallback is excluded unless the plan's debug-first investigation
  establishes overwhelming evidence of necessity for a required workload.

- **Shader/raster implementation** (phases 5/6): execution-contracts.md §§7/8
  fixes ray queries, typed hit results, sampling, stencil, resolves and blend
  equations. Implement and qualify the shared paths; no native result is inferred
  from these contracts.
- **Capability implementation/measurement** (phases 1/8): the required schema
  and compile-key contents are fixed in execution-contracts.md §6. Supply actual
  native measurements/estimates and KI projections, then qualify each backend.
- **Profiling qualification**: implement the bounded nonblocking sampling
  contract in execution-contracts.md §10; validate timer units, wrap and native
  query/event reuse without disturbing the active plan.
- **Native qualification** (phases 3/7/9/10): execution-contracts.md now fixes
  enqueue failure, recycling, wrappers and presentation retirement. These need
  native implementations and disposable-context failure tests. Legacy Vulkan
  shutdown has the documented specification limit; idle is not a present fence.
- **Cross-device optimization**: an input from another device uses a host-staged copy as
  baseline, with qualified peer candidates (execution-contracts.md §12); a graph and its
  arithmetic stay on one device.
- **Selection qualification** (phase 6): implement SelectionKey/Candidate and
  the independent-reference tuning harness in execution-contracts.md §9.
- **Native ABI implementation**: implement the exact factories, object-byte and
  destruction verbs, scoped vendor views and surface policy in
  execution-contracts.md §3; these are specified, not implemented by this review.
- **Teardown qualification** (phase 8): implement reset_device! as a closed
  generation, never a revival of old handles (execution-contracts.md §11).
- **Texture/sampler qualification** (phases 5/6): fresh indices on restore and
  weakly interned SamplerEntry holds/retirement are fixed in execution-contracts.md §11.
- **Compiler/debug qualification**: source-cell origin checks and the live-state
  record guard have concrete THR-04/KL-10 gates (execution-contracts.md §14).
- **Recording counters**: Diagnostics.records is the canonical native-record
  count; temporary encoding has a separate prefixrecords counter and
  there is no duplicate Plan rerecord counter (execution-contracts.md §10).

## Appendix A. Today's backend vocabulary and what replaces it

Section 4's verbs replace `BACKEND_VOCABULARY` (`src/graph/backend.jl`, 189
names) as the list of functions a device type may define methods for; the
vocabulary check (section 6) enforces it. This table gives what replaces each
of today's names.

| name | fate |
|---|---|
| `abandonframe!` | goes: recording lifecycle replaced by Builder/finish and the free list |
| `abandonrecording!` | goes: as abandonframe! |
| `abandonrun!` | goes: as abandonframe! |
| `access` | internal to the device type's barrier helper (how a barrier is expressed) |
| `accesscache` | goes: into the `Kernel` at its `CodeInstance` |
| `acquire_next_image!` | becomes `acquirenext(sc)` (verb), called by core's acquireimage! |
| `AdaptedAccel` | goes with Metal's HWTLAS bookkeeping |
| `alignment` | becomes part of `rawalloc`'s constraint |
| `allocate_batch_queue!` | goes |
| `argbytes` | goes: core's bindings! lays out the argument block |
| `argidentity` | goes: as argbytes |
| `argsize` | goes: as argbytes |
| `argtype` | goes: `devicearg(dev, a)` is the one conversion |
| `argument_usage` | stays: the access per argument at declaration, stored in the `Kernel` |
| `awaitwrites` | goes: host reads wait per sync state, no KA synchronize |
| `backend` | goes |
| `basealignment` | core: part of the selection key |
| `batchqueue` | goes |
| `begin_pass!` | goes: compile forms the passes |
| `begin_render_pass!` | goes |
| `beginframe!` | goes: acquire and present are part of run! |
| `beginrender!` | verb: `beginrender!(b, node, cmd, deps)` |
| `bestshape` | selection table; explicit tuning in section 2.4, SelectionKey/Candidate and tuning in execution-contracts.md §9 |
| `bind_textures` | its per-call descriptor pool goes; textures through the device-wide table |
| `blittarget` | goes: image copies are `copyto!` operations (copy nodes) |
| `blocksize` | core: the pool's block size |
| `bufferusage` | becomes part of the memory kind's usage constraint |
| `build_accel!` | goes: per-device-type signature; core TLAS + `emitbuild!` |
| `callgroup` | goes: launch geometry is one core calculation from KernelInfo |
| `capacity` | becomes `budget(dev)`: today's `capacity(dev)` is the device's memory budget (Metal's `recommendedMaxWorkingSetSize`, `AMDGPU.free()`) |
| `caps` | verb: `caps(dev)`; `caps(::KA.Backend)` goes |
| `closerecording!` | goes: `finish(b)`; its patch filling goes |
| `closerun!` | goes |
| `collect!` | Graph(profile=true), timings(g), shared diagnostics (execution-contracts.md §10) |
| `colorimage` | goes: render targets are images and windows |
| `compatible` | core: block compatibility for a kind and constraint |
| `compile_dispatch` | goes |
| `compile_draw` | becomes `compiledraw(dev, pipeline, argtypes, formats)` |
| `compiledraw` | verb |
| `constraintof` | core: the constraint of a kind |
| `copy_target!` | goes: `copyto!` between images and arrays |
| `currentimage` | goes: the run holds the acquired swapchain image, whose one owner is the window |
| `defaultdevice!` | goes: `Device()` and the registry |
| `depthimage` | goes: a depth target is a `Float32` image |
| `destroyrecording!` | goes: recordings retired by token through the release engine |
| `Device` | user: abstract type, `Device()` |
| `deviceaddress` | core: an array's address is in its cell; AS: `acceladdress` |
| `devicearray` | goes: `MantleArray(g, data)` |
| `devicebuffertype` | goes: `devicearg(dev, a)` |
| `devicecopy!` | goes: `input(g, a)` of another device's array, or `call!(g, copyto!, dst, src)` / `emitcopy!` (execution-contracts.md §12) |
| `devicename` | core: shown by the device object |
| `deviceof` | core: `device(x)` |
| `devices` | user: `devices()` |
| `devicesized` | goes: deferred geometry resolved from the standard size model |
| `deviceslice` | goes: `devicearg` resolves views in one place |
| `deviceview` | goes: as deviceslice |
| `download` | goes: `Array(a)`/`copyto!` from the host or `call!(target,Array,a)` nodes |
| `draw!` | user: `draw!(g or group, target, pipeline, args, n)` |
| `draw_in_pass!` | goes |
| `draw_indexed_in_pass!` | goes: the draw_in_pass! family |
| `draw_indirect_in_pass!` | goes: the draw_in_pass! family |
| `emitbarriers!` | folds into the builder verbs |
| `emitcopy!` | verb: `emitcopy!(b, node, cmd, deps)` |
| `emitdispatch!` | verb (the builder verb takes the name over) |
| `emitdraw!` | verb: `emitdraw!(b, node, cmd)` |
| `emithead!` | folds into the builder verbs (the head is a node) |
| `emitinline!` | folds into the builder verbs: an inline store is `emitstore!` |
| `emitkernel!` | folds into the builder verbs |
| `emitloophead!`, `emitloop!` | go as backend algorithms: core selects structured-region encoding before portable expansion; native emitregion! only encodes the selected immutable recipe |
| `emitpreparebarrier!` | folds into the builder verbs (prepare is a node) |
| `emitupdate!` | folds into the builder verbs: a run's stores are its change prefix (`emitcopy!`, `emitstore!`) |
| `end_pass!` | goes: the begin_pass! family |
| `end_render_pass!` | goes |
| `endrender!` | verb: `endrender!(b)` |
| `extrausage` | becomes part of the memory kind's usage constraint |
| `fence` | core: the channel's `next` (the last token handed out), a field read, not a device verb |
| `finishrecording!` | goes: `finish(b)` |
| `flush!` | goes as a user-facing verb |
| `fragmenttouches` | stays: a shader stage's access at declaration |
| `Framebuffer` | goes: render targets are `Image`s and windows |
| `gpupasstime!` | Graph(profile=true), timings(g), shared diagnostics (execution-contracts.md §10) |
| `hold!` | goes |
| `holdleaves!` | goes at emit |
| `hostspan` | core: a host view of host-visible memory (Readback, upload regions) |
| `imageusage` | becomes part of the Images kind's usage constraint |
| `indexbuffer` | goes: indices are a MantleArray bound by `bindindices!` |
| `indirectindex` | goes: launch commands are slots core lays out |
| `indirectslot` | goes: as indirectindex |
| `initbackend!` | goes: hooks take the device |
| `intrinsic_usage` | stays: part of the access walk at declaration |
| `isdevicearray` | goes: dispatch on MantleArray |
| `kakernelaccesssignature` | stays: the signature the access walk infers a KA kernel with |
| `kernelcompiles` | core: the per-device compile counter |
| `kernelinterpreter` | stays: the device type's interpreter the access walk and compile use |
| `kerneltouches` | stays: the access walk over the kernel's typed Julia IR |
| `kibackend` | goes |
| `layout` | internal to the device type's barrier helper (image layout of a use) |
| `librarygemm` | goes: selection table |
| `makeimage` | becomes `placeimage` behind `Image(g, T, dims...)` |
| `makeprofiler` | Graph(profile=true), timings(g), shared diagnostics (execution-contracts.md §10) |
| `makerecording` | goes: `Builder(dev, kind)` |
| `materialize!` | goes: explicit scratch placed by place! |
| `maxalloc` | becomes a field of `caps(dev)`: the largest single allocation, which the pool reads (section 4.1) |
| `mergeconstraints` | core: constraints of a kind |
| `native_attention_dispatch!` | goes: selection table candidates |
| `native_batched_gemm_dispatch!` | goes |
| `native_conv2d_dispatch!` | goes |
| `native_gemm_available` | goes |
| `native_gemm_dispatch!` | goes |
| `needs_transition` | goes |
| `openrecording` | goes |
| `openrun` | goes |
| `passbarriers` | goes: barriers! is core's |
| `passbegin!`, `passend!` | Graph(profile=true), timings(g), shared diagnostics (execution-contracts.md §10) |
| `passed` | verb: `passed(ch, value)`; core's `passed(::Token)` calls it |
| `passedas` | goes: argument layout is core's (bindings!) |
| `patchable` | goes with the pushed patch mechanism |
| `pool` | core: `pool(dev)` |
| `present_frame!` | goes: present is the separately retired `presentnative!` operation in run! |
| `Profiler` | Graph(profile=true), timings(g), shared diagnostics (execution-contracts.md §10) |
| `rawalloc` | verb |
| `rawfree` | verb (its separate AS path goes) |
| `readback_framebuffer` | goes: `Array(img)` or `call!(target,Array,img)` |
| `readback_window` | goes: call!(presenting_graph,Array,win), then run! and fetch; no implicit future-frame wait |
| `record_draw!` | goes as a public path |
| `recorder` | goes: Builder |
| `recordsplans` | goes |
| `refit_tlas!` | goes: per-device-type signature |
| `release!` | `release!(::SubmitChannel, r)` goes; core's pool release stays internal |
| `release_batch_queue!` | goes |
| `remakeimage!` | goes: a new size is a new image under a new index |
| `reset_device!` | closed-generation debugging teardown (execution-contracts.md §11); implement without reviving old handles |
| `resetkernelcompiles!` | core: the compile counter |
| `resetrecording!` | goes: command objects back to the free list |
| `resourcekind` | core: resource kinds of sync states |
| `retire!` | core: `retire!(pool, x, tokens)`; `retire!(::SubmitChannel)` goes |
| `runscalls` | goes |
| `Sampler` | user: a value in the device-wide sampler table |
| `screenshot` | recorded window/image Array snapshot, run! and fetch |
| `set_anyhit_pipeline!` | goes: the accept function of a rayquery (execution-contracts.md §7) |
| `set_viewport!` | goes: the begin_pass! family |
| `setviewport!` | goes: the scene rectangle is a per-draw uniform |
| `shadertouches` | stays: a shader's access at declaration |
| `staged_gemm_tile` | goes: selection table |
| `stages` | internal to the device type's barrier helper (pipeline stages of a use) |
| `stampof` | goes |
| `storage` | core: GPUArrays' `storage(a)` |
| `storebytes!` | goes: stores are pending changes (`Store`; inline ones written by `emitstore!`) |
| `submissionbudget` | core: `submissionbudget(dev)` computed from `caps(dev)` facts (job timeout, whether the device drives a display); not a device verb |
| `submissionholds!` | goes |
| `submit!` | core: `submit!(ch, parts; …)`; the device type's part is `submitnative!` |
| `SubmitChannel` | core type; fields change |
| `submitrecording!` | goes |
| `supports` | capabilities: fields of `caps(dev)` |
| `supports_batch_queue` | goes |
| `supports_geometry_stage` | capabilities: a field of `caps(dev)` |
| `supports_graphics` | capabilities: a field of `caps(dev)` |
| `supports_mesh_pipeline` | capabilities: a field of `caps(dev)` |
| `supports_procedural_traversal` | capabilities: a field of `caps(dev)` |
| `supports_rt_pipeline` | capabilities: a field of `caps(dev)` |
| `supports_tessellation` | capabilities: a field of `caps(dev)` |
| `supportspredicate` | becomes a fact in `caps(dev).execution` (conditional scopes and the command kinds they cover); the loop rewrite reads it (execution-contracts.md §3) |
| `Surface` | goes: a window is a target itself |
| `syncbackend` | goes |
| `target_extent` | goes |
| `target_format` | goes: `imageformat(dev, T)` |
| `target_image` | goes |
| `target_view` | goes |
| `Texture2D` | goes: an `Image` gets its table index on its first use by a shader |
| `timestamps` | timestampinfo/preparetimestamps/readtimestamps!/emittimestamp! for optional sampled profiling (execution-contracts.md §10) |
| `trace_closest_hits!` | goes: the immediate trace_* verbs |
| `trace_closest_hits_anyhit!` | goes |
| `trace_closest_hits_anyhit_indirect!` | goes |
| `trace_closest_hits_indirect!` | goes |
| `trace_rays!` | goes: a dispatch! that calls rayquery |
| `trace_rays_indirect!` | goes |
| `upload!` | goes: stores are pending changes (`Store`; inline ones written by `emitstore!`) |
| `use_bindings!` | goes: bindings compiled with the plan (`compilebindings`), textures through the device-wide table; draw-binding code whose last caller is the walked draw in `execute!` |
| `use_frozen_kernels` | goes: the `Kernel` at its `CodeInstance` holds the code and each device's native handle |
| `vertextouches` | stays: a shader stage's access at declaration |
| `waitfor` | verb: `waitfor(ch, value, timeout) -> Bool`, GC-safe; core's `waitfor(::Token)` calls it with an explicit host deadline; expiry is WaitTimeout, not inferred device loss |
| `waitfor!` | `waitfor!(::Stamp)` goes |
| `waitidle` | core token snapshot wait; native teardown idle is specified in execution-contracts.md §6 |
| `Window` | user: `Window(dev, w, h)` |
| `withpredicate` | becomes the backend launch `conditional_launch!(f, b, flag)`; core records one per trip or `when!` region, or rewrites to indirect or gated launches instead |
| `workgroupsize` | goes: KernelInfo's group size |

## Graph readback futures

```julia
g = Graph(dev)
a = MantleArray(g, Float32, 0; capacity=1024)
app_produce!(g, a)                 # application declares payload + device resize!
result = call!(g, Array, a)        # snapshot here in every run; no CPU array exists yet
run!(g)
value = fetch(result)             # owning Array of that run; fetch submits no work
run!(g)
next_value = fetch(result)        # the second run's snapshot
```

Array(a) at any time while g lives reads the state after all submitted runs and pending
host stores; it does not run a graph. call!(target,Array,a), target Graph/Group, always
declares a new snapshot position, before or after compilation. Multiple positions for one
source stay unambiguous.

Every run copies at each declared position. fetch(future) waits for the run that was
submitted last and returns its snapshot; a second fetch without a run in between returns
the same Array, and before any run it throws. There are no requests and nothing to rearm:
Readback(future) does not exist (user decision 2026-12-18). A result that is needed from
every run, also from runs submitted ahead, goes through a fetch block, which is called
once per run and in order.

To copy only in some runs, declare the position in a when! Group and use it through a
fetch block, delete the output after its fetch (one plan rebuild each way), or read
Array(a) between runs.

In repeat! and when! Groups a run may reach the position many times or never, so there the
future is used by a fetch block, which is called once per trip:

```julia
fetch(call!(step, Array, positions), iteration(step)) do data, i
    app_write(file, i, data)
end
```

fetch(future) without a block throws for a future declared inside such a Group.

Each run records capacity-bounded payload and size metadata in one ordered snapshot.
fetch returns the captured logical extent; no host scalar download chooses the transfer
size first. Capacity growth refreshes output placement via plan replacement, preserving
Graph/output identity and old submitted snapshots. Array(a) and call!(g,Array,a) share the
same copy/hold/visibility protocol.

isready(future) is false until the copy of the last submitted run completes or fails.
wait returns the future. A fetched snapshot belongs to the caller. One that nobody
fetched is dropped when a later run replaces it, so the number of runs cannot grow
retained history. Compatible recompilation keeps the output by its stable ID. After
free!(g) or deletion of the output, fetch still returns the last submitted snapshot.
If the copy of that run was not accepted, fetch throws the run's error and never returns
an older snapshot. A copy already accepted retains its token/storage and completes or
fails by that work's outcome; a later unrelated stage cannot erase its acceptance. Host
visibility/invalidation follows §6 of the execution companion. Readback remains a
memory kind.

### Warmup

Warmup runs copy like every other run. If that transfer matters, declare the output after
warmup; adding its node may require one plan rebuild. Warmup advances persistent state;
resetting simulation/history is an explicit application decision.

These are lifecycle requirements, not a claim that current runtime code passes them.
