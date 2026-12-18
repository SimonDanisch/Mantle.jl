# Execution, failure and retirement contracts

This is normative companion material to recording-plan.md and api.md §§4–5.
It fixes the submission boundary, the proof obligations behind the lock model,
and the native facts a backend must supply. api.md owns public signatures and
indexes the native boundary; this document supplies the linked native signature
extensions and detailed execution protocols. The pseudocode must agree
with both, including failure edges, even where helper definitions are omitted.
The ledger records implementation/qualification status; a contract here is a
target requirement, not evidence that the replacement already implements it.
Host-only models in `test/design/` check the abstract rules and the actual fault
wrapper. They do not validate a driver, GPU visibility or scheduling performance.

## 1. Synchronization and lifetime argument

An access retains canonical root allocation identity, with a proven byte span or
image subresource when known and whole-root overlap otherwise, including a view, a cell,
argument memory, indirect commands, build scratch, descriptors and composite
members. The argument depends on sound resource discovery and access inference;
unknown code is conservatively ReadWrite, never silently omitted. Metadata and
descriptor-slot epochs are separate uses. One frontier/hazard algorithm derives
internal edges, alias reuse, native barriers and external conflicts (§16). Atomic-only
Unordered uses may overlap each other; they still conflict with ordinary reads
and writes. Queue execution order alone does not imply memory visibility: core
also derives the required native memory dependencies and ownership transitions.

The unit that becomes visible to competing host submitters is a **submitted
prefix**, not an entire successful run. Every accepted segment must publish its
token and reader-update requests before releasing its resource and plan locks.

| Invariant | Linearization / argument | Adversarial gate |
|---|---|---|
| Conflicting accesses are ordered | The submitter locks naming plans, root resources and transitive readers in id order. It validates their immutable membership snapshots, computes waits, submits, and publishes before unlocking. The next conflicting submitter either preceded this critical section or sees its token. A new namer must lock and validate the same records. | THR/AP areas; host model's reader publication and snapshot negative controls. |
| Channel values reflect actual issue order | All aliases of one physical queue share one ChannelState: lock, next value, native timeline and device failure domain. Claim and native enqueue are serialized. Token equality/hash use this state's identity, never a wrapper's identity. | Host wrapper tests and channel model; native validation under two host tasks. |
| A next run follows all of the previous run | Every root segment in stage 1 waits on the previous lastrun snapshot, including roots on other queues. Recompile transfers that snapshot before unregistering the old plan. Update lastrun after each accepted segment, including partial runs. | recompile/run areas; partial-prefix model. |
| Changes are applied exactly once | Prepare from a versioned immutable snapshot; allocate before resource locks; validate versions and capacity after locking. Missing storage returns Again before claim. Remove only the submitted prefix of pending requests after acceptance. Later requests remain pending. | applying/stores areas; host snapshot model. |
| Consumers cannot miss reader updates | A segment writing geometry publishes pending BLAS/TLAS updates before releasing expanded locks, even if a later segment throws. Conservative updates after a partial run are allowed. | partial-prefix model; phase-3 fault and geometry race tests. |
| Replacement cannot release live storage | A hold is acquired before publication; zero holds cannot become nonzero. Last-hold release makes the resource Released under its expanded locks and captures the tokens of accesses outside runs, all naming plans' tokens and retired-plan tokens. Replacement commits retire old storage against the accepted copy/build token, which already waits for earlier uses. | holds/eviction/mutation areas; lifetime model. |
| Plan unregister does not erase uses | Before removing a weak namer, copy its latest tokens to each resource's retired-token set under naming-plan/resource locks. Prune passed tokens, retaining latest per ChannelState. | holds/recompile areas. |
| A host read sees one version | Direct unified reads wait outside locks, then validate an idle storage/shape/view/version snapshot and protect memcpy from submissions. Staged reads validate staging capacity against the applied state under locks, retain the copy's shape, and retire staging with its token. | READ-07; host capacity model. |
| Host failure preserves a submitted prefix | Cleanup distinguishes prepared-but-unused objects from accepted objects. Accepted objects and uploads retire against their actual tokens; no rollback or immediate free. The next run follows the retained prefix. | RUN-07/AP-05 recoverable preparation faults, RUN-18 partial acceptance; partial-prefix model. |

Deadlock argument: graph → arena holds by id → window → plans by id → resources
by id → ChannelState. Table/cache/pool bookkeeping locks are leaves. No GPU wait,
pressure, driver compilation or user callback occurs under plan/resource/channel
locks. An arena re-entry violating id order throws before waiting. Snapshot retry
must release the complete lock set before expanding it. This proves absence of
cycles for these locks, assuming callbacks obey the contract; it is not a
fairness or starvation proof. A changing workload can force retries.

Keep weak graph/plan references in resource namers and reader backreferences.
Nodes and plans hold the state of an array (ArrayState), never the MantleArray a user
holds. A user's MantleArray keeps its graph alive, but a node in another graph does not.
Removing weak references would make unreachable graph/resource cycles
retain GPU allocations until a different collector owns them. Only graphs have a
finalizer. It enqueues the idempotent drop of all holds of the graph's nodes; the
release engine performs the locked bookkeeping (§16.1).

The existing ordered locks remain the target. A per-device bookkeeping lock is
a useful reference implementation for stress tests, but is not a second
production policy or a prerequisite benchmark project. It cannot be held across
GPU waits or callbacks either. Compare throughput/latency only once both run real
work; the host model establishes no contention or speed claim.

## 2. Submission is prepare, claim, accept, publish

`preparesubmit(ch, parts, waits, signals) -> packet` runs before claim. It can
allocate CPU/native submission descriptors and throw. Its output owns everything
needed by the native enqueue. It neither submits nor changes resource state.
Call it after recording and before the channel critical section; do not run
pressure from it. Device allocations must already have been acquired outside
resource locks. Packets are reused when the recording and wait capacity allow;
steady-state allocation gates include this step.

Under ChannelState.lock: check device health, claim the next value, record
provisional accesses, and call `submitnative!(ch, value, packet)`. Return means
accepted, not completed. Publish notifications of accesses outside runs, plan last-token updates,
change commits and transitive reader updates before releasing enclosing record
locks. Publication storage must have been reserved before claim; no Julia
allocation, arbitrary callback or additional fallible driver operation is
permitted there. Bookkeeping faults after acceptance are terminal too.

A native enqueue can fail: Vulkan explicitly allows allocation failures, and
asynchronous errors can be reported by CUDA/HIP calls. A no-fail driver promise
is impossible. Any native enqueue exception after claim makes the device's
failure domain terminal; subsequent submit/wait/read operations throw the stored
failure without waiting for an unsignalled value. `passed` never lies by treating
failed tokens as complete. The release engine first checks the shared failure domain. When poisoned it
quarantines every native object/region from every Runtime sharing that domain,
including retire!(..., ()) from a finally block that never received its token.
It bypasses normal token polling and recycling until native device teardown
establishes safety. release! of unused prepared storage follows the same rule. Recoverable injected OOM belongs before claim, not here.
A poisoned device is replaced as an entire native context, never by resetting
just the counter. This also handles a driver accepting work before reporting an
error. Other independent devices remain usable.

Presentation is a separate operation: rendering is accepted and committed
first. Only then, outside plan/resource locks, does `presentnative!(ch, request)`
enqueue presentation under the physical queue's serialization lock. WSI calls
may block in the driver; they cannot satisfy a universal nonblocking promise.
No other native queue operation may race this call, including through a wrapper.
The graph lock serializes its window. No presentation result can undo rendering
or make its token disappear. The native present call is deferred until every GPU stage of the run has been
accepted and published. The per-image PresentNode only records the final image
layout/ownership transition. Later segments/host stages may finish before WSI;
none may touch that transitioned image. This keeps presentation retry from
skipping work after the rendering segment and needs no saved run continuation.

Swapchain creation is also a transaction: native creation using oldSwapchain
can retire it even if creation fails. A native creation exception records
`oldretired::Bool`; a fault injected before the call has false. Core preserves
the pending extent, clears a retired current generation, and retains its GPU/
present completion records before retrying. It never acquires from a retired
old generation after an unsuccessful replacement.

`presentnative!` returns `PresentOutcome{R}(status::PresentStatus,
enqueued::Bool, retirement::R)`. PresentStatus values are PresentSuccess,
PresentSuboptimal, PresentOutOfDate, PresentSurfaceLost, PresentHostOOM and
PresentDeviceOOM. Device loss/ambiguous enqueue throws and poisons the domain;
it is never an ordinary retry status. A not-enqueued OOM result produces the
core exception PresentationRetry(status) after preserving the rendered request.
A borrowed FaultDevice may inject that result without calling native present,
because it claims no native enqueue or completion.


- Success/Suboptimal: enqueued; retain the completion record, mark resize on
  Suboptimal, consume the acquired image.
- OutOfDate/SurfaceLost: native rules determine enqueued; Vulkan still enqueues
  the semaphore wait. Consume the image, retain its completion record, mark
  recreate/closed. SurfaceLost is an actionable window error after cleanup.
- Host/device OOM before enqueue: not enqueued, keep the already-rendered image
  and its signalled render semaphore for a presentation retry. Do not render or
  signal that binary semaphore a second time. The render token stays valid.
- Device failure or ambiguous enqueue: poison the failure domain and quarantine
  the request. Never keep such an image for normal reuse.

The next run! first retries a kept rendered request, before resize, recompile
or applying stores. Successful retry returns Submitted without new GPU work:
all stages of that logical frame were already accepted. New edits stay pending
for the following fresh frame. A retry does not increment sample counters or
replay the frame. free! can abandon the request using acquired-image release
and token-safe semaphore retirement, never a fake present completion.

If a later GPU preparation/host stage fails before WSI was attempted, the run
is a partial-prefix failure, not a presentation-only retry. Retire the rendered
semaphore with its actual GPU token, replace it before another signal, and keep
or release the acquired image under §4. Do not mark that incomplete run as a
fully rendered pending frame. No rendering semaphore may be signalled twice
without a consumed wait or replacement. WIN-30 checks the complete-frame OOM
retry and call counts. A retry of presentation itself does not re-run kernels. A failed host node also leaves
all previous accepted stages tracked. Reader updates must therefore be published
per accepted segment rather than once at the successful end of a stage.

## 3. Native boundary: factories, recording and destruction

The following completes api.md §4's vocabulary. Types are internal, not user
choices. A capability-gated family needs methods only when its path is enabled.
Every native object has one owner and one destruction method; policy stays in
core. Optional native acceleration cannot require users to pick a backend.

| Exact verb / fact | Input/output and ownership |
|---|---|
| `openchannels(dev, kinds)` | Create native queue endpoints and canonical ChannelStates. Core chooses kinds from queue facts. Multiple kinds returning the same physical queue return the same state. Construction is fallible initialization. |
| `channelstate(ch)` | Canonical core synchronization state; aliases and test wrappers return the identical object. |
| `preparesubmit(ch, parts, waits, signals)` | Prepared packet above; bindings, graph-exec parameter updates and descriptor arrays prepared before claim. Native graph updates must target an idle or new executable; never mutate an in-flight executable. |
| `submitnative!(ch, value, packet)` | Sole native work-enqueue site. No present call, compile, pool acquisition or host wait. |
| `recycle!(ch, objects)` | After tokens pass, return command buffers/allocators, graph executables and packets to that endpoint's free lists; do not destroy objects still held by a recording. CUDA/HIP graph instantiation belongs to finish/prepare, never enqueue. |
| `destroy!(dev, native)` | Destroy one already-retired native object by dispatch; includes images, reserves, pipelines, bindings, native graph executables, windows/surfaces, swapchains and decoder sessions. Never walk a Mantle graph or free composite members. |
| `objectbytes(dev, native) -> Int` | Explicitly known driver-object bytes, or zero when the API supplies no size; report unknown counts separately. Zero does not claim the native allocation is free. Pool accounting distinguishes placed storage from opaque objects. |
| `placeimage(dev, region, spec)` | Native image and view bound to region. spec includes format, extent, mip/layer/sample counts, usage and sharing families. Query `imagerequirements(dev, spec)` before acquiring a region. |
| `imagerequirements(dev, spec)` | Bytes, alignment, compatible memory types and required/preferred dedicated allocation. Required dedicated allocations are pool-owned blocks with one tenant; core cannot prohibit driver-mandated allocations. |
| `openwindow(dev, width, height, options)` | Native window + surface/layer, main-thread native work. Core owns Window and schedules main-thread creation/destruction. |
| `surfacecaps(w)` | Formats/colour spaces, present modes, extent limits, image counts, usage bits, present families, retirement mode. These are surface-specific facts, not just device flags. |
| `presentnative!(ch, request)` | Sole present enqueue; structured result above, prepared semaphores/fence/drawable, serialized against all native operations on this queue. |
| `presentpassed(record)` | Nonblocking retirement proof; neither a rendering-token query nor a display-timing promise. |
| `releaseacquired!(sc, indices)` | Maintenance1 release, or native drawable release; only after any acquire signal is consumed and image GPU uses have completed. Absent native support, keep acquired images with their generation until its legal destruction. |
| `foreignchannel(dev, stream)` | Endpoint for the explicit foreign stream. Same native stream returns the same ChannelState. No private counter for an already wrapped stream. Core owns its lease/retirement. |
| `streamwaits!(ch, tokens)` / `signal!(ch, value)` | Encode foreign-stream waits before the callback and completion after it, using the same channel serialization and terminal-error rules. No Mantle lock is held while user/vendor code runs. |
| `vendorview(dev, region, T, dims, strides)` | Borrowed native array view; owns no storage. Core validates device identity, acquires the resource lease and delays its hold drop until the foreign completion token. |
| `videorequirements(dev, spec)` | Supported profile/format, DPB/reorder limits, native session memory and bitstream alignment. Unsupported profile selects an eligible CPU decode path outside a GPU recording, not a late failure in emit. |
| `createdecoder(dev, spec, regions)` / `emitdecode!(b, node, cmd, deps)` | Native session bound to core-owned regions, and one already-parsed decode command. Session/DPB slots are resources; parser, seek policy and codec conformance stay in the video package. |
| `foreignallocation(dev, foreign)` | Retained allocation identity/context/generation, bound extent, strides and owner hold; core canonicalizes aliases and validates readiness/leases. Never adopt a foreign allocator as another Mantle pool. |
| `recordlibrary(dev, recipe, bindings, workspace, stream)` | Qualified closed native library recording; core supplied explicit effects/control bounds, private stream lease and pool workspace. Capture is local to this recipe, never consumer code or the surrounding Mantle plan. |
| `recordregion(dev, spec, emit)` | Native region builder setup/finish around core's emission callback. Core walks the child command DAG; the backend never walks Mantle nodes or chooses expansion. Returns a held native region recording. |
| `conditional_launch!(f, b, flag)`, `launch_loop!(f, b, flag)` | Record what core's `f` emits into one native conditional scope, or a native loop, on a GPU flag. Closed in the same recording. Only with the matching fact (§3). |
| `emitregion!(b, node, cmd, deps)` | Execute an already-recorded native region from frozen handles/buffers/sets and complete edges. No host walk of a Mantle command tree. |
| `transfercaps(dev, peer, spec)`, `emittransfer!(b, node, cmd, deps)` | Native bridge facts/encoding for an explicitly selected transfer; core owns source snapshot, destination publication, holds and any host-cut bridge. |
| `communicatorfacts(dev, native)`, `recordcommunication(dev, recipe, bindings)` | Native participant/library facts and one eligible closed communication recording; core validates participation, effects, ownership and failure protocol. |

`Builder`, piece builders and finish may allocate host/native command objects
from prepared capacity, but no device storage. Core must prepare all encoder,
recording, prefix and submission capacities before claim. Returning Again is
allowed only before claim. Commands and `deps` must be immutable during record;
resource-read probes check that record never consults live storage/shape fields.

Queue facts include native family/index and supported command kinds. Memory
barriers derived by core carry producer/consumer stages, access classes, layouts
and source/destination families. Different Vulkan families require release and
acquire barriers plus a semaphore edge, unless the resource was created with
concurrent sharing for exactly those families. Waits alone are insufficient.

### Buffer mapping capabilities

`caps(dev).sparseresidency` means **queue-ordered buffer page mapping**, not
merely native virtual-address support. The native facts also include
`hostvmm::Bool`, page granularity, mapping mode (`QueueMapping` or
`CommittedMapping`) and enabled native features. Vulkan sparse queues and an
actually supported Metal sparse-buffer path may supply QueueMapping. CUDA
`cuMemMap/cuMemSetAccess` and HIP `hipMemMap/hipMemSetAccess` have no stream
argument: host VMM alone does not enable QueueMapping. Initially use committed
pool/arena parts for them. VMM may prepare a new unused committed part; never
unmap or remap addresses reachable by in-flight commands. A later optimized
host-VMM protocol needs its own idle-range reservation proof before enabling
sparse arenas. Do not manufacture a token to turn a host mapping into a queue
operation. This retains functionality and removes an unimplementable fast-path
promise. See [CUDA VMM](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__VA.html)
and [HIP VMM](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/memory_management/virtual_memory.html).

### Execution features and bounded submissions

Kernels receive prepared plan slots on all backends. Source Cells remain internal;
Base.length/size read a dispatch descriptor, and inferred device resize! publishes
size (§16). Normal consumer code does not receive another metadata handle.

Retain nested loop/condition regions until core selects an eligible native region
encoding or the portable bounded expansion. Native facts describe legal node kinds,
nesting, update rules, geometry and budget behavior; API identity alone does not
select a policy. Native executables are immutable in flight. Core owns the fallback,
including control reset, stop latching and explicit command/argument slots.

Without indirect launch, capacity predication gates whole inactive workgroups.
Partial groups preserve collective participation with neutral lanes; no arbitrary
early exit before a barrier. Bounded expansion connects all body exits before the
next head, even when a kernel ignores iteration. Nested child controls reset on
each enclosing invocation. A when!-region samples/latches its condition at entry;
body writes to that source cannot retroactively change the current region predicate. Internal metadata prepares share the region's control.
Expanded size is maximum iterations times body size; native-loop alternatives
must be selected before this information is erased. Compile/plan/termination cost
is a required measurement, not a universal constant-size promise.

### Baking loops: core rewrites the graph, backends only launch

User ruling (2026-12-16): Mantle owns how a graph runs. A backend only implements
the launches its driver offers. Baking rewrites the graph for the device and decides
everything; recording walks the result and makes no choice.

Launches a backend implements (names provisional; they replace the launch modes
inside `emitdispatch!`):

| Launch | Meaning |
|---|---|
| `launch!(cmd, kernel, args, groups)` | Fixed size. |
| `launch_indirect!(cmd, kernel, args, counts)` | Size read from a GPU buffer, zero allowed. |
| `conditional_launch!(f, cmd, flag)` | Everything `f` records is skipped when the GPU flag is zero. Takes a block: one scope per launch cost 126 ms where one per trip cost 44 ms. |
| `launch_loop!(f, cmd, flag)` | The driver repeats what `f` records while the flag is nonzero (CUDA `WHILE`). |
| `launch_in_kernel!` | A kernel starts another kernel. Only where the driver allows the required chains. |

```julia
function bake(graph, dev)
    nodes = lower(graph)
    nodes = rewrite_loops(nodes, caps(dev))   # the ONLY place that decides how loops run
    place!(nodes)                             # scratch memory
    barriers!(nodes)
    return [record(part, dev) for part in submissions(nodes)]
end

record(part, dev) = record_into_cmd(dev) do cmd
    foreach(node -> record_launch!(cmd, node), part)
end

record_launch!(cmd, n::Launch) = launch!(cmd, n.kernel, n.args, n.groups)
record_launch!(cmd, n::IndirectLaunch) = launch_indirect!(cmd, n.kernel, n.args, n.counts)
record_launch!(cmd, n::Conditional) =
    conditional_launch!(() -> foreach(m -> record_launch!(cmd, m), n.nodes), cmd, n.flag)
record_launch!(cmd, n::NativeLoop) =
    launch_loop!(() -> foreach(m -> record_launch!(cmd, m), n.nodes), cmd, n.flag)
```

`rewrite_loops` is the stage `choose_region_encodings!`. It replaces a loop node by one
of these, all made of ordinary nodes:

| Rewrite | Result in the graph |
|---|---|
| native loop | One `NativeLoop` node holding the body once. |
| skipped trips | The body up to max times, one `Conditional` per trip. |
| empty trips | The same, with `IndirectLaunch` nodes whose counts the trip's first node sets to zero. |
| gated trips | The same, with plain launches whose kernels return when the trip is off. Needs no driver support. |
| split and batch | A few trips as their own part, submitted again until a finished part reports that the loop stopped. Combines with the others. |

1. The choice must be made before memory, barriers and submissions, because it changes
   all three. `record_launch!` therefore only dispatches on the node type.
2. A backend implements and reports every launch it has, also when another is faster.
   It never sees `repeat!`, a trip count or a rewrite.
3. `rewrite_loops` drops rewrites the facts do not allow and takes the cheapest by the
   device's measured costs (§6: `skipcost`, `launchcost`, `roundtrip`). Commands a
   conditional scope does not cover (copy, build on some drivers) become
   indirect or gated inside the same trip.
4. Equal facts and costs give equal graphs on every backend. The rewrite never reads
   `api`, a vendor or a device name. A broken driver path is removed from the facts.
   One GPU opened through two drivers is two Devices, which differ only in their facts.
5. The same tests run with each allowed rewrite forced in turn and must give identical
   results. Diagnostics report the rewrite and the trips per submission.

Measured on 2026-12-16 with today's Vulkan path: 25 of at most 80 trips, 80 launches of
2M items per trip, plus a recorded fallback loop (30 x 8 trips) that is not needed.

| Rewrite | RTX 4000 Ada | RX 7900 XTX |
|---|---|---|
| one conditional scope per launch (Mantle until 2026-12-16) | 126 ms | 36 ms |
| skipped trips, one scope per trip (Mantle now) | 44 ms | 31 ms |
| empty trips | 43 ms | 37 ms |
| skipped trips, split every 8 | 33 ms | 20 ms |
| exactly 25 trips | 33 ms | 19 ms |

Barriers of skipped trips still execute, about 0.4 us per skipped launch on both, so
splitting is a candidate on every device and not only where the others are missing.

Decided (2026-12-16): run! does not wait for a split loop. A core task waits for
the stop flag of a finished part and submits the next one. It keeps a second part in
flight where an idle GPU would cost more than a few skipped trips. Later runs that use the
same arrays are held back until the last part is in; the run's token completes with it,
so fetch and waits behave as for any graph. An error in the task reaches the next wait.

Multi-command heads, changes, build preparations and library recipes are lowered
to core command IDs and explicit internal predecessor edges BEFORE recording.
An empty node-predecessor list plus a memory barrier does not create native DAG
order. DAG backends translate these edges; linear backends encode the corresponding
barriers. Cross-recording dependencies become submission edges/waits.

A submission budget and calibrated roofline/IR costs are estimates. Partition only
at legal operation/iteration boundaries or with the caller's split=true workgroup
contract. Reduction partitions require a combine, and cooperative/cluster work
must retain its declared geometry/residency constraints. LaunchTooLong requires
a validated unsatisfied execution constraint or independently justified bound;
a heuristic estimate alone cannot prove that a launch is impossible.

waitfor(Token;timeout=Inf) separates a host deadline from watchdog facts. A finite
deadline expiring throws WaitTimeout, leaves work/holds pending and does not poison
the device. A semaphore wait can include an arbitrarily long chain of otherwise
legal submissions on other queues. Actual native device loss still makes the
failure domain terminal and quarantines objects. Diagnostics retain recent
submissions, estimated costs and their provenance. No arbitrary-kernel watchdog
guarantee follows. See the native distinction between
[VK_TIMEOUT and device loss](https://docs.vulkan.org/refpages/latest/refpages/source/vkWaitSemaphores.html).

#### Loops in loops

User decision (2026-12-17). A loop that contains a split loop is split too. The same core
task submits one trip of the outer loop after the other and reads its flag in between; the
inner loop runs in batches as described above. A when! region around a split loop keeps the
answer it had at its start for all parts. If it is skipped, its loops count as stopped.

A loop is split only where skipping its unused launches costs more than the round trips.
Short loops such as Hikari's 12 bounces per sample stay written out, and then the loop around
them is not split because of them.

Measured on 2026-12-17 (VideoEdit/experiments/loop-scopes/nested.jl): at most 64 x 200
trips with 10 small launches each, 5 x 80 of them needed, same result in all rows.

| Nest | RX 7900 XTX | RTX 4000 Ada |
|---|---|---|
| written out in full, 140,800 launches | 101 ms | 238 ms |
| outer loop split, inner one in batches of 8 | 10.7 ms | 42 ms |
| exactly the needed trips | 8.0 ms | 20 ms |

The price is a round trip per outer trip, and the GPU idles while no Julia thread is free to
submit the next part.

#### Long work next to a window

User decision (2026-12-17). While a graph with a higher priority exists on the device, core
bakes the graphs with a lower one so that they do not block it for long:

1. Their compute work goes to a compute-only queue in submissions of about 10 ms. Draws
   cannot run there. They stay on the graphics queue, in submissions of about 2 ms.
2. Where the device has one queue, as in WebGPU, all of their submissions take about 2 ms.
3. At most two of their submissions are queued at a time. The core task that continues
   split loops submits the next one.
4. A single launch is not cut, unless the caller allows it with split=true. On its own queue a
   long launch delays the window by a few ms, on a shared queue by its whole length.
5. Only the priorities of the existing graphs decide this, never timing. If creating or freeing
   a graph changes the answer for another one, that one is baked again at its next run!.

Median time from submit to done of a compute job of about 1 ms, once per 16 ms, while two
pieces of long work are always queued (2026-12-17, VideoEdit/experiments/window-latency).
Alone it takes 3.0 ms on the RX 7900 XTX and 1.3 ms on the RTX 4000 Ada:

| Long work runs on | pieces of 100 ms | 10 ms | 2 ms |
|---|---|---|---|
| the same queue | 105 / 195 ms | 9 / 21 ms | 4 / 5 ms |
| a second queue of the graphics family | 182 / 7 ms | 12 / 2 ms | 4 / 2 ms |
| a compute-only queue | 11 / 7 ms | 3 / 2 ms | 2 / 2 ms |

The long work on the Ada kept 96 to 100 % of its speed on the same queue and 83 to 94 % on
a second one. Not measured: a window that draws and presents, arrays shared between the two
queues, and Metal.

### Baking without the device, and export to a browser

Decided by the user (2026-12-16): WebGPU is a full device like the others. Mantle bakes a graph
without the target GPU being present and exports it with named inputs and outputs, so JavaScript
runs a whole graph by name. The names below are provisional, nothing here has been built.

```julia
dev = Device(facts)                        # a stored facts record, no GPU behind it
g = Graph(dev)                             # recorded with the same code as everywhere else
export!("flux/", (; denoise = g, decode = h);
        inputs = (; tokens, step), outputs = (; image))
```

```js
const flux = await loadGraphs("flux/", gpu)
flux.denoise.run({tokens, step: 3})        // writes both, then runs
const image = await flux.decode.fetch("image")
```

1. Such a device can record, bake and export. `run!`, `fetch` and reading an array throw.
   Constructing an array from host data keeps the data for the export.
2. Arrays shared by several exported graphs are one buffer in the browser. They keep their
   contents between runs, as in Julia. Only arrays listed as inputs or outputs get a name.
3. Baking chooses variants and rewrites loops from the facts record (§3, §9), with no special
   case for the browser. The export stores the facts each bake needs. It may hold bakes for
   several records; the page takes the first one its GPU satisfies, else reports what is missing.
4. Without Julia in the page, everything that would need the host during replay fails at export
   and names the node: `fetch` blocks, calls that run between two submits, growth past the capacity, baking a new size. `repeat!` and `when!` work, because baking already reduced them
   to launches the device has. A loop split into several submissions (§3) is resubmitted by the
   JavaScript side.
5. Weights are separate files. The page can load them piece by piece and show progress.
6. Julia driving a WebGPU device live and the exported graph use the same baked form, so one
   test can compare them.

A named input is an array or a GPURef of the graph. `run` is what `tokens[:] = x; step[] = 3;
run!(g)` is in Julia (§16.1).

Open: the page could supply a `fetch` block by name, in JavaScript.

## 4. Presentation retirement

A generation owns images, per-image rendered semaphores, native image views and
its completion records. Plan recordings referencing its images have separate
GPU last-use tokens. It is destroyable only after its window/run/kept-image
holds are gone, all GPU-use tokens passed, all acquire signals were consumed,
and all presentation-retirement records are ready. A completion record owns its
native fence/drawable and a generation hold until then. Never put these objects
on a rendering-token-only release list.

Vulkan preferred mode uses KHR or EXT swapchain maintenance1 present fences.
A fence proves payload release, not that the image was displayed on screen.
OutOfDate/SurfaceLost that enqueue the semaphore wait still have a retirement
record. Poll fences without record locks. Reset/recycle a fence only after it
signalled and its record was retired. See the
[present fence contract](https://docs.vulkan.org/refpages/latest/refpages/source/VkSwapchainPresentFenceInfoKHR.html)
and [present result rules](https://docs.vulkan.org/refpages/latest/refpages/source/vkQueuePresentKHR.html).

The legacy fallback uses one render semaphore per swapchain image. Associate
its previous present with the next acquisition of that same image; **completion
of the acquire wait**, not the host return of acquire, proves reuse. On resize,
chain older retired generations to the first present in the successor whose
retirement is proved by acquisition. Consecutive resizes splice the chains;
minimized windows keep them pending. This is the
[Khronos recreation fallback](https://docs.vulkan.org/samples/latest/samples/api/swapchain_recreation/README.html).
Coalesce pending resize events before creating a generation. Rapid successful
recreations can still accumulate resources until acquisition progresses; report
this separately from a pool leak and do not free them early under pressure.

There is an unavoidable qualification limit: unextended Vulkan supplies no
specification-level proof for final shutdown without another acquisition.
The practical legacy shutdown uses queue/device idle, as described by the
[Khronos guide](https://docs.vulkan.org/guide/latest/swapchain_semaphore_reuse.html),
but that is not a formal presentation-completion guarantee. Keep this fallback
for platform coverage; strict lifetime qualification requires maintenance1.
The design must not claim both unconditional legacy support and a fully proved
shutdown. Adding a CPU display bridge is separate engineering work, not an
invented native guarantee. No device-wide wait is introduced for normal resize.

Metal 4 orders drawable acquisition with waitForDrawable, submits all image
commands, then signalDrawable before present. Retain the drawable until GPU
uses and the native presentation lifecycle release it; completion callbacks only
enqueue retirement notifications. A timeline event covering rendering does not
replace drawable ownership. See
[Metal 4 drawable signalling](https://developer.apple.com/documentation/metal/mtl4commandqueue/signaldrawable(_:)).

Core selects surface format/colour space and usage before pipeline compilation:
linear shader output, sRGB presentation by default, FIFO/vsync on by default.
Prefer an sRGB attachment with native conversion. If storage writes or readback
usage are absent, use a pool-owned intermediate image and a supported final
render/copy conversion. Never request unsupported swapchain usages. Other colour
spaces require an explicit conversion path, not relabelling bytes. Minimized
windows submit nothing; screenshot waiters wake on skip/close with the documented
error. One presenting graph per Window, many independent windows per device.

## 5. FaultDevice is a native-boundary instrument

FaultDevice owns a fresh core Runtime (pool, counters, tables and channel views)
over the same underlying driver device. A wrapper channel stores its test owner
and inner endpoint and returns the inner endpoint's canonical ChannelState;
this preserves physical queue serialization and token numbering. Builder wrappers
intercept each emit/finish and forward to the inner native builder. No global
fault map, changes to a real backend, or fictitious independent queue timeline.
`device` and diagnostic/pool queries observe the wrapper Runtime. Native handles
created by inner methods remain attributed to that Runtime by core.

Recoverable failures are injected in compile, raw allocation, record or
preparesubmit, before claim. Native submit Throw is allowed only on an isolated
fake device/failure domain; poisoning a borrowed live queue would invalidate the
suite's base device. Block/count interception is allowed on borrowed endpoints.
Answer overrides cannot pretend an enqueue succeeded without submitting or
providing a fake completion source. A test scheduling a fault must assert its
call count increased and the fault actually fired; an untouched schedule is a
test failure. Wrapper tests run without the replacement API or a GPU.

The phase gates remain separate:

1. Host: actual fault-wrapper forwarding, shared ChannelState identity, fault
   hit counts, model interleavings with deliberately broken negative controls.
2. Foundation: nonempty phase cases on an implemented replacement device; lock
   probes, mutable-state reads during record, partial-prefix failure, staging
   growth, retirement/GC and descriptor reuse with native validation enabled.
3. Each native backend: capability-to-verb conformance, queue-family transfers,
   device failure on a disposable context, versioned graph execution, and
   allocation/latency/memory gates. CPU-only Lavapipe does not stand in for a
   discrete GPU, Metal, CUDA, HIP or a display.
4. Consumers: the concrete migrations and acceptance cases in
   `experiments/review-2026-10-20/consumer-coverage.md`, followed by real package
   correctness and performance runs against the frozen baseline.

A parser pass, a fake native endpoint or an abstract state proof cannot close
steps 2–4. Ledger rows distinguish a specified contract from implemented evidence.

## 6. Capability schema and qualification matrix

`caps(dev)` is an immutable named record with this required schema. Unknown
measurements are represented as estimates with provenance, not invented native
facts. The suite overrides named records by one shared helper; core does not keep a second copy of
KernelInterface's capability tables.

| Fields | Type / meaning |
|---|---|
| `api` | Native API identifier for diagnostics/fixtures (:vulkan/:metal/:cuda/:hip); production dispatch still uses endpoint/device types, never a Symbol switch. |
| `kernel` | Existing Shaders.DeviceCaps: matrix/subgroup shape and occupancy-budget facts. It does not contain general scalar or atomic support; those are separate fields below. Core supplies the vocabulary's query projections (matrix_shapes, wggranularity, supports(::MatrixShape), bestshape), plus scalar/atomic predicates from the additional tables. |
| `graphics`, `raytracing`, `rayquery`, `mesh`, `geometry`, `tessellation`, `display`, `videodecode`, `videorecordable`, `descriptorindexing`, `accelbyaddress`, `ser`, `software` | Bool, enabled and usable native paths. Software traversal remains available without raytracing/rayquery. display additionally needs a usable window-system fixture. |
| `sparseresidency`, `hostvmm`, `mappingmode` | Bool, Bool, QueueMapping/CommittedMapping, with the meanings in §3. Native sparse textures alone do not imply sparse buffers. |
| `maxdispatch`, `maximage`, `maxlayers`, `maxinstances` | Positive integer limits: 3-tuples of dispatch counts/image extents, image layers, instance count. Workgroup dimensions/product/shared-memory limits project from kernel facts; per-format image/sample constraints come from imagerequirements, not a duplicate global table. |
| `sparsepage`, `sparseaddressspace`, `maxalloc` | Positive Int granularities/limits; non-sparse devices still report ordinary allocation granularity. Checked multiplication/rounding; reject overflow before allocation. |
| `inlinestore`, `inlinealign` | Nonnegative Int byte limit, positive Int alignment. Zero limit selects upload-copy. |
| `throughput`, `bandwidth`, `crossqueuecost` | Immutable type→operations/second record, positive bytes/second, nonnegative seconds. Add `costsource` = :measured/:driver/:estimate; zero throughput means ineligible, never division by zero. |
| `skipcost`, `launchcost`, `roundtrip` | Nonnegative seconds for a skipped command with its barrier, an executed empty launch, and submit until the host sees the result. Measured per device, with `costsource`. Core's loop choice uses them (§3). |
| `transfer`, `displayattached` | Bool: useful transfer queue, watchdog/display risk. display means usable WSI and is independent of displayattached; headless use does not turn off a physical watchdog. queuekinds/openchannels carry family/index and command kinds. |
| `jobtimeout` | Seconds or Inf when unknown; this is watchdog risk, not a host-wait deadline or proof of unlimited execution. Core budgets conservatively; calibrated estimates do not prove an execution lower bound (§3). |
| `execution` | Immutable enabled facts for indirect dispatch/draw/count, conditional scopes with the command kinds they cover, nested native control, launches from a kernel, device graph launch, cooperative/cluster limits and dynamic shared-memory constraints. Core selects constructions; no backend policy table duplicates KI facts. |
| `libraries`, `bridges` | Eligible closed-recording/library workspace/control facts and peer/external/host-bridge transport facts, including visible host-cut requirements. Unsupported paths do not acquire dummy verbs. |
| `devicekey`, `compilerkey`, `enabledfeatures` | Immutable native identity/architecture, compiler+ABI version key, sorted enabled feature tuple. Compilation requires equality of relevant keys; device type identity alone is insufficient. |

Core owns dimension and byte-span validation before allocation, placement or
wrapping: reject negative dimensions and checked-product overflow, and test
subranges without overflowing offset + length. Copies check logical array ranges
as well as backing byte spans before host access or enqueue. Native verbs retain their
API-specific alignment/usage requirements rather than copying this policy.

Scalar numeric support is `scalars::Tuple` of supported scalar types;
`atomicfeatures::Tuple` carries operation/type/scope/ordering combinations using
the compiler's existing atomic operation/scope/order vocabulary. Fences have
explicit scope/order support too. A Bool supports_atomics cannot stand in for
this table. Lowering must preserve requested semantics or fail before enqueue;
CUDA/HIP/Vulkan/Metal names alone do not prove device-scope acquire/release.
Only reorder hints may become no-ops. No silent demotion of the atomic orderings
Vulkan supports. Sequential consistency is the one exception: `Atomix.@atomic`, and
with it portable KernelAbstractions code, requests it by default, and Vulkan does not
support SPIR-V SequentiallyConsistent semantics. Lava lowers it to the strongest
ordering Vulkan has: acquire/release for RMW, CAS success and fences, acquire for
loads and CAS failure, release for stores. That does not provide the requested total
order, so a kernel relying on one across locations (Dekker-style mutual exclusion) is
not correct on Vulkan, and compilation cannot detect that. It stays omitted from
atomicfeatures. CAS success/failure orderings remain separate, and fences need actual
lowering. F33's reproduced Lava demotion of supported orderings is fixed: atomic
loads/stores/fences with a supported ordering retain it, and Atomix's requested order
reaches the emitter.
Device scope must retain Device scope across queue families and enable its
native feature, rather than being narrowed to QueueFamily. Historical evidence
and the repair's compiler/native checks are indexed in the review's
native-evidence.md (F33). The native qualification covers same-Device-scope
message passing and release sequences; it does not establish arbitrary availability/visibility chains with different
scopes or all scalar/atomic types.

The published record and KI's existing vector-backed shape tables are read-only
by contract. Copy input tables once at device initialization to avoid aliasing a
backend's mutable construction buffers; retain one published KI table, not a
second Mantle matrix table. No per-query deep copying. Native enabled features
and table contents participate in the stable compiler key. Mutating caps in
place is not supported; tests create replacement records.

`config(dev,f)` is immutable and includes compilerkey, enabledfeatures, argument
ABI version, chosen group dimensions, math mode and kernel-specific specialization
options. The CodeInstance/code identity remains part of cache keys. KernelInfo
marks estimated register/occupancy/IR cost facts as estimates when native queries
are unavailable; no fabricated precision. Candidate requirements read these same
facts. Native library plans must specify non-owning workspace regions, allowed
stream/capture modes and all read/write effects before selection; otherwise
select a portable core candidate. Library-internal allocation is not hidden in
"zero allocations" diagnostics.

| Path | Required native qualification, in addition to common suite |
|---|---|
| Vulkan desktop | Synchronization validation; aliased queue endpoint stress; cross-family releases/acquires; dynamic rendering + actual sampled texels; sparse buffer qualification only when enabled; both maintenance1 and legacy present retirement fixtures. |
| Metal 4 | Slot ABI and barriers, ICB/resource residency, supported sparse-buffer path independently of sparse textures, drawable wait/signal lifecycle, allocator reuse after event completion. |
| CUDA | Recorded kernel/copy DAG and graph-executable versioning; slot-pointer capacity/predication baseline; explicit-stream views; committed arenas first; optional library candidates with caller-owned workspaces. Native graphics remains false. |
| HIP | Same portable DAG/slot/committed-arena contract; do not infer CUDA conditional-node availability; qualify each actual HIP graph/library entry point. Native graphics remains false. |

This is a conformance checklist, not evidence that these backends have been
implemented or that all native accelerators have portable equivalents. Native
feature availability and package integration must be measured on each target.

`waitidle(dev)` is a core snapshot wait: capture outstanding tokens, release all
locks, wait on those tokens. It does not close submission admission and does not
prove presentation retirement. Device teardown first closes admission for the
entire failure domain and drains host enqueue operations, then calls native
`waitnativeidle!(ch)` outside all Mantle locks before destroying children and the
native context. A borrowed FaultDevice cannot tear down its inner domain. Failed
contexts use driver-specific teardown; never wait on a claimed unsignalled value.

`nativeowner(ch, record)` defaults to identity and lets wrappers retain ownership
on native completion records. It changes no queue state or production policy.


Mapped host memory also has native visibility requirements. `flushhost!(dev,
region, range)` makes CPU-written upload bytes visible before enqueue;
`invalidatehost!(dev, region, range)` precedes CPU reads after writer completion.
A coherent region supplies no-op methods; noncoherent methods round to native
atom-size requirements within the allocation. Region facts retain mapping,
coherence, alignment and host/device access flags. Direct unified memcpy cannot
skip invalidation merely because the CPU can address the memory.

For retained external-API bridges, `externalcaps(dev, spec, handlekind)` reports
memory/semaphore compatibility, dedicated constraints and import ownership.
`exportmemory(dev, region, handlekind)` / `importmemory(dev, descriptor)` and
`exportsemaphore(dev, native, handlekind)` / `importsemaphore(dev, descriptor)`
create explicitly owned native handles. Descriptors include size, offset, format,
layout, device identity and ownership-transfer rules; core validates them before
acquisition. An fd consumed by a native import is duplicated for each importer;
a Win32 handle follows its native close rules. Imported memory is never placed
in the ordinary relocatable arena. Cross-API ownership transitions and fence
wait/signal operations are represented as resource accesses; one common pool or
physical GPU does not supply those edges. Missing compatible native handles
select an explicit copy bridge or the Mantle Window path. No zero-copy promise
is made across arbitrary drivers/OSes. GL context switching remains the host
UI package's responsibility. These verbs are required only for an enabled
external-memory family, not every device backend.

Video capability facts distinguish `videodecode` from `videorecordable`.
An asynchronous decoder that cannot be recorded returns resource-owned frames
with ready tokens through the external-channel boundary; it must not masquerade
as emitdecode!. Native session callbacks publish readiness and DPB ownership
through the release engine. Graph-recordable video candidates require a real
native command encoding path. Codecs/parsers remain in the video package.

## 7. Shader arguments and ray queries

Shader intrinsics live in KernelInterface, below Mantle and its compilers; Mantle
owns resources and pipeline descriptions. Do not add one Mantle→Lava bridge per
builtin. `vertex_index()` and `instance_index()` are one-based. Draw index buffers
are explicitly zero-based UInt32 wire indices; the vertex builtin adds one.
GeometryBasics face indices used by BLAS remain Julia one-based and core converts
native records. This is an ABI distinction, not permission for backend-dependent
shader indexing.

### Ray tracing is ray queries in kernels

User decision, 2026-12-16: the plan has no ray tracing pipelines. There are no raygen,
closest-hit or miss shaders, no hit groups, no shader binding table, no trace! and no
thread reordering extension. A kernel calls rayquery like any other function, writes what
it hit into a queue per material, and one dispatch per queue shades it.

Mantle had the pipelines until 2026-10-27. Hikari, ms per sample at 640x480, depth 8:

| Scene | GPU | Pipeline | Ray query and queues |
|---|---|---|---|
| Classic materials | RTX 4000 Ada | 4.49 | 4.69 |
| Principled | RTX 4000 Ada | 4.89 | 4.98 |
| 400 instances | RTX 4000 Ada | 7.56 | 6.05 |
| 2M triangles | RTX 4000 Ada | 5.09 | 5.01 |
| Classic materials | RX 7900 XTX | 1.57 | 1.90 |
| Principled | RX 7900 XTX | 7.59 | 2.46 |
| 2M triangles | RX 7900 XTX | 2.03 | 2.62 |

- On NVIDIA the pipelines were only fast because the driver sorts threads by what they hit.
  Queues per material do the same.
- RADV compiles a whole pipeline into one shader with at most 144 vector registers, which
  makes heavy materials three times slower. Light scenes are 20-30% faster with it.
- Metal has no such pipelines.

Pipelines come back only if a scene we care about needs them, with numbers. They would be
one more way to run the same queries, chosen by device facts.

### rayquery

    rayquery(tlas, origin, direction, args::Tuple=(); tmin=0f0, tmax=Inf32, mask=0xff,
             accept=AcceptAll(), intersect=BoxIntersection(), anyhit=false,
             attributes=Nothing, capture=nothing) -> RayHit{attributes}

This is device code inside an ordinary kernel on Vulkan, Metal and software. It finds the
closest accepted hit. anyhit=true takes any accepted hit and may stop early.

| Function | Contract |
|---|---|
| accept(hit, ray, args...) -> Bool | Filter for triangle and procedural hits, for example an alpha test. Runs before a hit is taken. |
| intersect(report, candidate, args...) -> nothing | Finds the hits inside a procedural bounding box. |
| capture(hit, ray, args...) -> Q | Attributes of a triangle hit, when attributes=Q. |

These functions are pure: they write no shared memory, no RNG and no traversal state. How
often and in which order they run is not specified. Behavior per instance or geometry is
ordinary code: hit.customindex and hit.geometryid index arrays of materials or geometry
data, which the GPU can write like any other array.

Resources come from args and from what the functions capture. Core discovers both, so a
buffer used only in a filter still gets holds, readonly validation, placement and barriers.

origin + t*direction defines distance; never normalize a transformed direction.
Validate finite origins/directions, nonzero direction and legal t interval. Masks
are eight bits and an instance participates iff instance-mask & ray-mask != 0.
No default facing cull. A filter must see every candidate that could win, including
triangles marked opaque in storage: core selects a construction that offers them, and
opacity never skips an alpha test.

Rays are Float32. Another precision needs a qualified extension, never silent narrowing.
RayHit{Q} keeps hit::Bool, distance::Float32, UInt32
instanceid/customindex/primitiveid/geometryid/kind, barycentrics::NTuple{2,Float32} and
frontface::Bool. Index fields are one-based on a hit; miss has zero IDs/barycentrics,
frontface=false and distance=tmax. Triangle barycentrics are (u,v), with weights
(1-u-v,u,v). Equal-distance ties may pick either equivalent accepted primitive.
customindex is the stable logical range slot; instanceid is the logical instance,
independent of native split/packing. rangeoffset retains its within-range mapping. Native
index conversions and actual width limits are checked internally. Preserve logical geometry
IDs if a native lowering splits a logical structure; no scene-wide geometry concatenation
is required.

Attributes: attributes=Q is one concrete isbits type for the query, without GPU resource
handles or pointers. intersect reports values of type Q and hitattributes(hit) returns the
one of the accepted hit. Triangles only have barycentrics, so a query that can hit
triangles and asks for a Q needs a capture. A missing capture is a compile error, not a
zero(Q). hitattributes on a miss signals an error. The default Nothing uses no storage.
Core keeps only the attributes of the current best hit, next to the native query, and
checks the committed identity before returning them: a later triangle never gets the
attributes of an earlier box. No heap box and no Union over the scene's geometry.

### Transparent hits

A ray that passes through several see-through surfaces needs more than one hit, and a
filter cannot collect them because it may not write. Raycore.transparent_hits(tlas, ray,
mask, Val(N), limit) stays as it is today: it records the nearest N hits of instances that
are not opaque and stops at the first opaque one. The caller shades them in order and
traces again if there were more than N. push!(...; opaque=false) and opaque!(tlas, range,
bool) set the flag. Core owns this loop on every device, hardware and software.

### Geometry

TriangleGeometry(vertices,faces) and ProceduralGeometry(bounds) are typed source
descriptions. BLAS(target,geometries::AbstractVector;scratch=false) retains a logical
ordered geometry list; the existing single-geometry constructors normalize to it.
Core handles compatible native grouping/splitting once, preserving logical IDs,
or selects its shared traversal construction. Native restrictions cannot force
backend-specific scene representations. The geometry list is an indexed value
collection with typed emission barriers, not a tuple type encoding scene size.

A TLAS does not depend on who traces it: no ray types, record strides or material tables.
It has one native structure, the driver's or the shared software tree.

### Procedural intersections

intersect(report,candidate,args...) -> nothing. RayCandidate exposes logical
IDs plus worldray and objectray (origin,direction,tmin,tmax,mask), and the instance
transforms needed to convert geometry results. objectray already applies the
inverse instance transform exactly once; its direction is not normalized, so t
has the same meaning in both spaces, including nonuniform scale. Report distances
in that parameterization. Normals in the attributes stay in the space the function
computed them in; transforming them is explicit shader math.

report(t,attributes) -> Bool offers one candidate; report(t) uses Nothing
attributes. The result means continue reporting: it is false only when an
anyhit=true query has accepted a hit and is finished, otherwise true. It does not say
whether this hit was accepted. A callback can use report(t,a) || return nothing
to avoid unnecessary root work. Ignoring the result remains correct;
core ignores later reports after termination.
A procedural function may call report repeatedly, in any order, with finite in-interval
roots. Core validates each report, runs accept before it takes the hit, and retains the
closest accepted one, or the first for anyhit=true. A rejected near sphere root must leave
its far root eligible.
Attributes are invocation-local values: they cannot retain report/candidate or
hide GPU resources. Infinite procedural loops retain ordinary shader watchdog
obligations; no per-hit allocation, root-count type specialization or host callback.

The default BoxIntersection streams the finite in-interval entry/exit surface
roots of the box, deduplicating a tangent; it does not mistake a clipped tmin
inside a box for a surface. Attributes are Nothing. AABB bounds are
minimum/maximum Float32 triples; updating bounds is a refit,
changing geometry kind/count is a build. Inactive padding is valid geometry/masks,
never NaNs.

### One traversal for every device

Native references: [Vulkan ray queries](https://docs.vulkan.org/spec/latest/chapters/raytraversal.html)
and [Metal intersection queries](https://developer.apple.com/videos/play/wwdc2021/10149/).

The baseline is Hikari 407f9b2, Makie 42e6355fb and Mantle 3e9943f. Mantle's core
query_record/query_transparent owns the traversal loop over thin Vulkan/Metal query
verbs. Preserve Hikari's typed lobe/material queues, cut-set specialization and
compile/cache improvements.

The pushed Metal query_begin specialization uses a single Metal.intersect call
when no candidate processing is required. The target plan preserves that native
construction but moves its eligibility/cost choice to the shared selector (§9).
Core checks the complete query requirements: geometry kinds, closest/occlusion
mode, opacity, filters, procedural reports and requested result attributes. A
missing intersect function alone must not bypass required alpha/filter work.
Metal reports enabled native/compiler facts and encodes the selected intrinsic;
Vulkan supplies its applicable native query operations. Shared core owns filter,
report/commit, closest-hit/result and fallback policy once. Native call differences
are adapter mechanics, not permission for a second traversal/renderer algorithm.
A pure capture may execute after a native complete result if that result supplies
all necessary fields; capture alone need not force a candidate loop. Required
candidate-time filtering/reporting must never be bypassed. An eligible
complete-result call can bypass the candidate loop without duplicating
that loop or adding consumer backend branches. Preserve the optimization and
qualify its completed-work benefit; do not treat the source's timing comment as
new measurement evidence.

For kernel closures/functors, resource discovery includes `(kernel,args...)`:
callable fields containing arrays or GPURefs are explicit ABI arguments too.
Location validation, holds, access inference and argument packing must traverse
them. A kernel capturing an array from a second device is rejected before graph
mutation. Untracked mutable global GPU handles/pointers are rejected; there is
no implicit current device or resource hidden outside the discovered arguments.

## 8. Raster state without duplicated policy

Keep stage outputs declared once and derive the next stage's input interface
from them. Named outputs interpolate by perspective unless Flat{T}; integer
outputs must be flat. A fragment gets `(inputs,args...)`, where args is the same
draw tuple as the vertex stage. One result per colour attachment is required;
integer attachments are written unblended. Depth/stencil are typed attachment
state, not an extra colour result. Image storage sample count determines the
native pipeline sample count; do not duplicate it in two user declarations.

Preserve the existing `PerAttachment(modes...)` and `NoWrite()` state used for
picking/FXAA metadata. Opaque replaces. AlphaBlend uses src.a*src.rgb +
(1-src.a)*dst.rgb and alpha=src.a+(1-src.a)*dst.a. Premultiplied uses
src.rgb+(1-src.a)*dst.rgb with the same alpha equation. Additive adds channels.
Colour blending happens in linear space; integer attachments reject blending.
General `Blend(rgb,alpha;write=(true,true,true,true))` uses per-channel
`BlendChannel(srcfactor,dstfactor,op)` with standard factors Zero/One,
SrcColour/DstColour/SrcAlpha/DstAlpha and their complements, and operations
Add/Subtract/ReverseSubtract/Min/Max. Singleton modes lower to these values in
core, leaving one native state encoder per API. No second blend algorithm in a
backend. Destination reads are part of the attachment's access contract.

`Image(...; samples=1)` requests an exact supported sample count through
imagerequirements; unsupported format/count fails before allocation/declaration.
All attachments in one pass must match extent and sample count.
call!(target,copyto!,dst,src) copies between images and returns dst. A
multisampled colour source with matching single-sample destination selects a
resolve construction (internally CompiledCopy(ResolveImage(...))), never a byte
memcpy or implicit host transfer.
The resolve consumes the source's GPU uses and produces a normal image use;
compile/liveness derive barriers and aliasing. Sampling or Array on a
multisampled image requires an explicit resolve first. Sample count enters the
pipeline cache key. Depth/stencil resolves require an explicitly supported
resolve mode; do not quietly average depth or stencil.

`Rasterizer(...; stencil=StencilOff())` enables stencil with
`Stencil(front,back)` values. Each `StencilFace(compare,fail,depthfail,pass;
reference=0,readmask=typemax(UInt32),writemask=typemax(UInt32))` uses CompareOp
and StencilOp values; native enums remain backend details. CompareOp covers
Never/Less/Equal/LessEqual/Greater/NotEqual/GreaterEqual/Always. StencilOp covers
Keep/Zero/Replace/IncrementClamp/DecrementClamp/Invert/IncrementWrap/DecrementWrap.
Enabled stencil requires a DepthStencil attachment; format facts specify valid
read/write mask bits. Reference and masks are pipeline values, not GPURef fields
that a native command could magically read. Pipeline changes obey normal cache
and piece replacement rules. The existing Float32 depth attachment remains a
depth-only format. These additions share render, dependency and recording paths;
they do not create a separate pass or backend policy model.

## 9. Selection, tuning and default launch geometry

The shared Mantle operation layer owns the ONLY candidate eligibility/selection
policy for call! operations. Direct calls on KernelAbstractions arrays may use the
same policy. A backend
reports enabled native facts and encodes the selected commands/intrinsics; it does
not choose algorithms/workspace/fallbacks or keep an independent operator policy.
Intersect hardware facts with actual compiler support, semantic precision/ordering,
argument shape/layout/alias constraints, workspace and graph/control eligibility.
Reuse KI tables. Capability presence alone is not a measured performance win.
Graph compile materializes the retained recipe
using final region requirements. Replay does not probe, tune or reselect. Only
invalidation/explicit tuning affects a later compile. Per-function Julia frontends
are shared across hardware, not a matrix of duplicated per-backend overloads.
Reuse existing common GPUArrays/KA/Julia algorithms where possible. call! records them
as they are (§16.1); only operations that need variants are written as an Operation.

### Kernel variants: packages offer, baking picks

User ruling (2026-12-16): Mantle has one API for capability-based kernel generation
and tuning, and every package uses it. A package describes an operation and the ways
to compute it. Mantle picks one while baking. Names are provisional.

| A package defines | Meaning |
|---|---|
| `struct Scatter <: Operation` | What to compute: operands and parameters, no kernel. |
| `operation(f, args...; kw...)` | The operation that calling `f` means. |
| `variants(op, facts)` | The legal ways to compute it on a device with these facts, best guess first. Plain structs, generated lazily. |
| `launches(variant, op, scratch)` | The kernel launches of one variant. `scratch(T, dims...)` gives temporary memory. |
| `fits(variant, op, facts)` | Whether a stored or requested variant may run. Default: it is among `variants`. |
| `output`, `withoutput`, `matches` | For tuning: the written array, the operation with another one, and whether a result is right. |

```julia
struct Scatter{G,C,M} <: Operation
    grid::G; cell::C; mass::M
end
operation(::typeof(scatter!), grid, cell, mass) = Scatter(grid, cell, mass)

variants(op::Scatter, facts) =
    supportsatomic(facts, +, Float32) ? (FloatAtomics(), FixedPoint(20)) : (FixedPoint(20),)

launches(::FloatAtomics, op::Scatter, scratch) =
    (Launch(clear!, (op.grid,), length(op.grid)),
     Launch(scatter_float!, (op.grid, op.cell, op.mass), length(op.mass)))
```

`supportsatomic` asks the `atomicfeatures` table of §6 for one operation and type; there is no
single flag for float atomics.

Baking has the matching rewrite, before `rewrite_loops` (§3):

```julia
nodes = rewrite_operations(nodes, dev)    # stage "materialize regions"

function rewrite_operations(nodes, dev)
    flatmap(nodes) do node
        node isa Operation || return (node,)
        launches(choose(dev, node), node, scratch(dev))
    end
end
```

1. `choose` takes, in this order: the caller's `variant = ...`, a choice measured by
   `tune!` on this device, the package's shipped table, the first of `variants`. A
   stored variant that does not fit is skipped; a requested one that does not fit throws.
2. Facts say what is possible, only a measurement says what is fast. Scattering 2M
   particles with float atomics against Int32 fixed point: 0.49 and 0.36 ms on the
   RX 7900 XTX, 1.57 and 1.59 ms on the RTX 4000 Ada. Both report float atomics.
3. `variants` gets facts and not a device, so a choice can be made for a GPU that is
   not present: a browser, or kernels compiled ahead of time.
4. A choice is stored under plain data: facts, operation name, sizes, element types,
   strides, and `functionname(f)` for functions such as gelu. A function without a name
   runs but cannot be tuned. A vendor library variant recognises functions by the same
   name. A package may override `tuningkey(op)` to group sizes.
5. Shipped tables are constants of the package (`shipped(::Type{Op})`), written by
   `savetuning(path)`. The device owns what this session measured. There is no global
   table. The driver version is stored with an entry but is not part of its key; a
   shipped entry would otherwise never match. Compiled-kernel caches keep it.
6. The operation defines where results are rounded. Variants round there. `matches`
   sets the tolerance, and `tune!` drops variants that miss it.
7. A direct call on KernelAbstractions arrays may use the same `choose` and `launches` and
   start the kernels through KernelAbstractions. It remembers the choice per device. Replay
   never chooses.
8. Inside loops and conditions, a variant that needs the host (some vendor libraries) is
   taken only if nothing else fits, because it splits the loop on every trip.
9. Growth past a bound, or changed code, makes the next bake choose again. The whole
   launch list and its scratch are replaced together; output arrays stay the same.

`tune!(dev, f, args...)` runs every variant on private copies, compares with a
reference, then measures completed work. It needs MantleBLAS's protocol against clock
drift (lead-in runs, bracketed reference samples), moved here once for all packages.
It publishes only if the code is unchanged, and never touches a baked graph.

These replace the earlier sketch: `Operation` for `recipe`/`MatMulRecipe`, `variants`
for `candidates`/`Candidate`, `launches` for the emit functions, the stored key for
`SelectionKey`. Other sections still use the old words for the same parts.

`call!` puts the operation into a Graph or Group. `gemm!(C, A, B)` without a graph is for
KernelAbstractions arrays; a package defines it in one line from its `operation`.

`mul!` comes from GPUArrays (user decision 2026-12-16). Mantle has no kernel of its own for
it: call! records GPUArrays' method, and improvements to its kernels go into GPUArrays.
MantleBLAS defines an `operation` with faster `variants` when it is loaded, for the operands
it supports. 2048 x 2048 Float32, recorded on today's Mantle: GPUArrays 1.31 ms (XTX) and
3.25 ms (Ada), MantleBLAS 0.82 and 1.28 ms. Products with transposes, factors, Symmetric and
vectors record too and are correct on both.

### Library functions: record, adapt or launch

User decision (2026-12-16). Kernels of GPUArrays, AcceleratedKernels and other
KernelAbstractions packages are reused. What has to change is at most the code around them.
In this order:

1. **Record it as it is.** Sizes are GPUInts (§16.1), so a launch size calculated from
   length(a) or size(a) follows the array, also when the GPU writes its size. Code that
   decides something by the size records as it is when the CPU knows that size.
2. **Change the library a little.** Needed when only the GPU knows the size: scratch and
   block counts come from capacity(a) instead of length(a), and nothing else is decided by
   the length. KernelAbstractions would define `capacity(a) = length(a)` for other arrays.
3. **Write a launcher.** Needed when the setup code itself has to differ: buffers laid out
   by block count, another algorithm per device. It is a method for recorded arrays and
   launches the library's kernels where possible.
4. **Run between two submits** (§16.1). The fallback for everything else.

```julia
AK.sort!(v::Recorded; rev = false) = addnode!(graphof(v), RadixSorting(v, rev))   # an Operation

function launches(alg::AK.RadixSort, s::RadixSorting, scratch)
    tile   = alg.block_size * alg.items_per_thread
    hist   = scratch(UInt32, 256 * cld(capacity(s.v), tile))
    blocks = cld(length(s.v), tile)                         # kernels get an Int
    layout = GPUValue(AK.FlatLayout, length(s.v))           # kernels get FlatLayout(length)
    range  = blocks * alg.block_size
    # per pass: AK's histogram kernel, a scan of hist, AK's scatter kernel
end
```

Mantle brings launchers for fill!, broadcast, map! and reverse! of arrays whose size only the
GPU knows. GPUArrays asks isempty(a) or compares axes first, which would need the number on
the CPU. isempty must not simply answer false: for length 0, the fill! of GPUArrays then
divides by zero.

A launcher is found by dispatch on recorded arrays, so also deep inside a recorded
function. If it has several ways to compute the result, it adds an Operation as above and
baking picks one; a single way can launch its kernels directly. Inside call! Mantle also
answers the library's own tuning questions (AcceleratedKernels' scan_tuning, sort_tuning)
from the device facts instead of a backend type.

Tested on today's Mantle with an RX 7900 XTX and an RTX 4000 Ada
(VideoEdit/experiments/recording-device):

- Every size a GPUInt, known to the CPU: five mul! cases, matrix-vector product, broadcast,
  sum!, AcceleratedKernels' sort! and accumulate!, and an own @kernel record and give the
  right result. GPUArrays needs no change. AcceleratedKernels needs three signatures that
  accept any Integer: scan_setup, merge_dims, reduced_dims_of.
- Size written by a kernel of the same graph: an own @kernel unchanged, AcceleratedKernels'
  scan with changed setup lines, and a launcher for its radix sort, with unchanged kernels.
  One recording each ran with seven lengths from 0 to 1 000 000, all correct.
- A number calculated from a size is calculated once by a small kernel. Doing it in every
  thread made the sort 15 to 20 % slower on the XTX.

| ms per run | XTX | Ada |
|---|---|---|
| scan, 2^25 elements, length known on the CPU | 0.69 | 1.31 |
| scan, same length known only on the GPU | 0.67 | 1.32 |
| scan, capacity 2^25, length 2^16 | 0.07 | 0.07 |
| sort, 2^24 Int32, launcher, length known only on the GPU | 4.0 | 12.0 |
| sort, capacity 2^24, length 2^16 | 0.35 | 0.68 |
| sort, AcceleratedKernels' radix sort called directly | 4.3 | 13.6 |
| sort, its default for Mantle's Vulkan device (merge sort), recorded | 15.2 | 15.9 |

Open: whether KernelAbstractions takes capacity; arrays with more than one dimension whose
size the GPU writes; reductions and minimum/maximum of such arrays; sort with by/lt, with
values (sort_by_key!), along a dimension, and without shared-memory atomics; skipping sort
passes whose digit is equal everywhere. AcceleratedKernels' kernels are internal names, so
its version is pinned until it separates setup and launch officially. CUDA, HIP, Metal and
WebGPU are not tested.

The initial default workgroup is a bounded core heuristic, not an unresolved
backend knob: target 256 invocations, capped by the kernel/device product and
per-dimension limits; 1-D starts (target,1,1), 2-D starts (16,16,1), 3-D starts
(8,8,4). Reduce dimensions by powers of two until legal, preserve contiguous
first-dimension lanes where possible, and use occupancy/shared-memory facts when
known. Zero range submits no dispatch. Collective/matrix kernels contribute a
validity predicate and preferred group and are not forced into a generic shape.
Explicit caller group sizes are never rounded or replaced: illegal ones fail
before compilation/enqueue with the offending limit. Tuning can replace heuristic
choices only within kernel-declared legality. F32 is a performance qualification
gate for these defaults, not permission to discard caller geometry.

## 10. Profiling and counters

`Graph(dev;profile=false)` is the default and creates no timestamp objects.
profile=true records normal and instrumented variants at compile. There is one
in-flight instrumented sample per plan; while it is pending, subsequent runs use
the normal variant. Completed samples are harvested by a nonblocking
`readtimestamps!(dev,objects,destination)` into preallocated host storage before
those objects are reused. No profiling wait or per-run recording/allocation.
Normal runs never overwrite an unharvested sample. This is sampling, not a claim
that every submitted frame has a measurement.

Timestamp layout has a begin/end pair per compiled operation (a render pass is
one operation, not one new pair per inserted draw), grouped by channel/segment.
Native `timestampinfo(dev,kind)` reports availability, period, valid bits and
clock comparability; `preparetimestamps(dev,layout)` creates counted query/event
objects before record; `emittimestamp!(builder,location)` encodes a marker.
Compilers may produce two execution variants; their code/pipeline objects share
the same caches and placement. CUDA/HIP event objects are not reused while their
instrumented executable is in flight. Native query/event results are read only
after its actual token passed. Unsupported queue timing reports unavailable,
never a fabricated zero-duration GPU sample.

Core keeps a bounded host ring of 64 completed samples per graph, overwriting
oldest completed samples and reporting dropped/skipped sample counts. `timings(g)`
returns an allocated immutable snapshot of harvested samples and counters, without
waiting; querying it may harvest an already-completed sample. Each row includes
run id, node id/origin, stage/segment/channel, interval seconds and availability.
Intervals on unrelated clocks are not subtracted, and overlapping node intervals
are not summed into a fictitious frame duration. GPU wall latency, host submit
latency and estimated cost are distinct fields. Timestamp interval wrap uses the
reported valid-bit width; an ambiguous interval is unavailable. Calibration may
influence a later compile, never reorder the active plan mid-run.

Native timestamp objects of a replaced plan retire against its tokens; completed
samples may be copied to the graph's host ring, but profiling does not keep an
otherwise unreachable graph alive. Any new device memory required by timing is
pool-owned/countable. Diagnostics.records counts persistent plan recordings, including pieces/build
replacements and profile variants; prefixrecords counts temporary
change-prefix encoding separately. Performance reports include both,
so zero plan re-records cannot conceal per-frame prefix work. There is no duplicate
Plan rerecord counter. Plan.compiles retains its graph-wide compile count as already
specified. The former Profiler/passbegin!/passend!/gpupasstime!/collect!/timestamps surfaces
converge on Graph(profile=true), timings(g) and the shared diagnostics, not a
second recording/profiling subsystem.

## 11. Texture restoration, samplers and device reset

Restore of an evicted image prepares a fresh native image and an unused table
entry before locking. The applying submission restores texels/layout and writes
its new index/extent to the cell; subsequent sampling waits for that token. Old
indices/native views retire against every old use token, not the new image's
lifetime. A cached native image handle cannot silently survive eviction. The
non-indexed fallback follows the same resource/version protocol for its buffer
representation. Restoring alone never recompiles a shader.

A Sampler is a pure immutable value. First compiled use interns a core
SamplerEntry resource (native object and table index); bindings/recordings take
holds on that entry. The value-to-entry cache is weak and cannot keep every
historical slider value alive. The last compiled holder retires the index and
native sampler with its GPU tokens; a concurrent first user either takes a
nonzero hold or creates a new entry under the ordinary cache-publication rule.
No 0→1 resurrection. Images do not own sampler entries merely because both were
used by one shader.

Anisotropic sampling needs a footprint. `sample(...;gradients=(duvdx,duvdy))`
provides it explicitly in any shader stage; a fragment's implicit derivative
form may supply it natively. Explicit fixed-LOD sampling without gradients allows
anisotropy=1 only. An unsupported native anisotropy request selects the core
footprint sampler when available, otherwise fails during candidate selection;
it cannot invent derivatives from coordinates or silently change the filter.
api.md §2.6 follows this same footprint requirement.

`reset_device!(dev)` is explicit debugging teardown, not an in-place resurrection.
Core closes admission for the whole native failure domain, drains outstanding
host enqueues and foreign leases, waits for accepted native work outside all
Mantle locks, releases presentation according to §4, destroys children/context,
and removes that exact object from the registry. A later Device()/devices()
creates a fresh device/context generation. Every old array, graph, pipeline and
borrowed view remains invalid and reports DeviceClosed/DeviceLost before native
use. free! of old handles is idempotent and never calls a destroyed driver twice.
Finalizer inboxes of a closed pool discard CPU bookkeeping safely. A reset from
that device's own fetch block or foreign lease throws before closing admission;
waiting for itself would deadlock. Registry mutation does not hold the registry
lock across waits/driver destruction. Borrowed test wrappers cannot reset their
inner native device. Legacy WSI's final-shutdown limitation remains explicit.


Suite queue fixtures use `channelinfo(dev)` from core Runtime: entries expose
canonical state identity plus compute/graphics/transfer eligibility. A list of
queue-kind labels can alias one native endpoint and does not prove multiple
queues. :multicompute requires two distinct compute-capable states;
:transferqueue requires a transfer endpoint distinct from a compute endpoint.
This is a diagnostic view of existing facts, not another backend verb. Queue
count alone does not guarantee overlap/preemption; latency cases qualify that
scheduler/hardware behavior against their baseline rather than redefine API
correctness. Explicit driverpairs supplied to runsuite identify verified
CUDA/Vulkan pairs; equal display names do not identify one physical adapter.

## 12. Memory classes, pageable eviction and explicit transfers

Restoration uses a qualified direct transfer: a native import/registration of
retained host pages, or a CPU copy into the final CPU-visible device allocation
(the same construction already allowed for initial array upload). Core selects
from validated source/memory-class facts, not by catching arbitrary failures.
Core-owned HostCopy has suitable backing/alignment. Neither construction creates
a second array-sized upload allocation. Do not substitute permanent remote host
access for device-local storage without the operation's placement contract.

Prepare source access and destination storage before record locks. A native GPU
copy retains both through its accepted copy token and orders the cell write and
later uses after that copy. A CPU copy initializes only a private, unpublished
destination; finish host visibility/flush before publication, then validate its
snapshot and extent under record locks. Its source is no longer needed by GPU
work after the CPU copy, while the prepared destination remains held through
acceptance. Preclaim failure/retry releases unused leases/destinations without
consuming Evicted state or pending changes. Accepted work retains the native
objects it uses until retirement. Import lifetime must not leave idle eviction
copies permanently pinned. F74/P4.A31 tracks replacement integration, source and
capacity coverage, and performance qualification. Local primitive evidence is
in experiments/direct-host-2026-10-21; it does not close the replacement gate.

No staged restore fallback is prescribed or justified by the current evidence.
A failed direct transfer is first treated as an implementation bug: follow the
plan's [debug-before-design-change rule](recording-plan.md#debug-before-changing-the-design),
fix the implementation and repeat the original test. Only overwhelming evidence
of a genuine target/source limitation, after that investigation and exhaustion
of direct-path fixes, can justify a fallback for an actual required workload.
Extension availability is not successful-transfer evidence; a failed import or
historical claim is not proof of an unavoidable limitation. An unqualified source
path remains an explicit qualification gap, never a silent staged workaround or
a reason to drop a required consumer case. Bounded eviction below is a separate
protocol; it does not mandate staging for restore.

Budget bytes are not interchangeable across native memory heaps. Core receives
`memoryclasses(dev)` facts (native class/heap key, host visibility/coherence,
device-local flag, alignment/granularity and applicable usage constraints).
Core chooses a compatible class for Buffers/Unified/Readback/Images/Accel;
rawalloc receives that chosen class in its constraint, rather than choosing a
second allocation policy in the backend. `budget(dev,heap)` reports ADDITIONAL available
bytes, excluding current allocations, for that heap and its published provenance says driver/OS/estimate.
`budget(dev)` is core's aggregate over distinct eligible device-local heaps;
shared UMA memory counts once. Host readback/pinned allocations on a different
heap have their own bound and are not charged as discrete VRAM. Metal's working
set is an estimate/recommendation, not an exact measurement of all other apps.
Normalize Vulkan heapBudget-heapUsage, CUDA/HIP free bytes, and Metal's
recommended working set minus current native allocations (an estimate). Compare
only the next block size to this headroom; used+next <= free double-counts this
process's allocations. FaultDevice BudgetLimit dynamically returns
max(0, ceiling-reserved) rather than a constant free-byte answer.

A budget check is advisory: allocation failure remains possible and recoverable
before claim. Pool statistics report heap/class and opaque-object bytes, rather
than claiming an allocation-free backend when a driver owns unmeasured objects.

A writable eviction copy must become pageable CPU storage. The portable baseline
uses one core chunk-copy algorithm with at most 8 MiB of reusable Readback staging
per device, prepared/reserved at initialization before pressure. Its host
HostCopy contains bytes plus original applied extent/format; a device-written
length cell is copied in the same snapshot before publishing the host copy. Allocate that host
copy and acquire the staging lease before freezing a resource. The staging
lease is released without any record lock. Snapshots are captured under expanded
locks before host allocation and validated again when freezing; no unlocked
storage/shape read is assumed stable. There is no pinned Readback buffer
as large as each evicted tensor, no hidden driver staging allocator and no GPU
wait under resource locks.

Core represents an in-progress copy by `SyncState.transfer::Union{Nothing,
HostCopyJob}`. Under expanded locks, verify eviction eligibility and take a
resource hold, snapshot storage/applied extent/versions, and publish the job.
A new native user/register of a handle-dependent plan sees the transfer and
retries after its completion outside all record locks. Scheduled stores/resizes
may still append pending changes; they do not mutate the frozen physical source.
Only the job's private read submissions may use that source until completion.
For each chunk, submit an ordinary tracked GPU copy, release locks, wait for its
token, invalidate noncoherent staging, and memcpy into pageable HostCopy. Copying
is synchronous within the already-blocking pressure step; no new device worker
or backend eviction algorithm is required. CPU/GPU storage overlap is explicit.

After all chunks, under the same validated expanded locks, replace storage with
Evicted(host,nothing), retire old storage against every old use token, mark all
current namers for restore, clear transfer and publish completion. Pending
changes remain ordered for the next restore/apply. Old concurrent readers can
finish; old writers were waited before the first copy. On a preclaim/CPU failure,
keep the old physical storage, clear the job and wake waiters with failure. On
ambiguous native failure, quarantine storage/job holds for device teardown.
Finalizers/free cannot release the source while the job owns its hold. The job
never needs a graph lock: a graph waiting with its own graph/arena holds cannot
block the copy from completing. This is the extra linearization rule required
for a bounded staging fallback; a comment saying "memcpy after the token" is not
a complete pageable-copy protocol.

Read-only arrays retain a source that the caller promises to keep immutable as long as
the array lives. They need no copy out. The source may be a memory-mapped file. `readonly=true` cannot make an ordinary Julia Array immutable; mutating
that borrowed source while retained violates the source contract. A writable
unified allocation copied into pageable HostCopy still occupies system RAM until
the OS reclaims/compresses/swaps it. Do not promise that two 90%-of-budget graphs
always fit a UMA system without sufficient host backing. Native external-host
imports may optimize the same copy job when qualified; that is not a different
lifetime/commit protocol.

Empty native blocks can be cached within a bounded core warm-cache policy;
The private core helper `trim!(dev)` releases empty caches after passed retirements
without waiting for live uses. It is neither exported nor declared public, and is
not an application maintenance step. It never unmaps an array's live pages.
Explicit array-backing trimming is deferred, outside the initial public API;
logical shrinking retains capacity.
Memory/leak fixtures wait/sweep/trim before comparing physical reservation;
normal run latency is not forced to pay rawfree/rawalloc for every reusable block.
Under pressure, empty caches are trimmed before evicting live resources.

### Which array leaves the card first

User decision (2026-12-16), not implemented or tested. All graphs of a device share one
pool. Available memory is what the driver reports, so other programs count. Before any
array moves, core drops idle caches, waits for retiring storage, and asks CUDA.jl,
AMDGPU.jl and Metal.jl to release the memory their pools keep (a KernelAbstractions array
in the same process may have left it there). Then, in this order:

1. The array that is needed again last. Inside a graph the order of the nodes gives this
   exactly. Between graphs the queued runs give it.
2. Without queued runs: arrays of the graph with the lower priority, then the least
   recently used.
3. Among equals, arrays whose source is still in system memory or in a file.

The same rule applies inside one run. If the arrays of a graph exceed its share of the
memory, baking inserts copies out and in, as ordinary copy nodes:

- A copy in starts early enough to finish before its first use, by measured bandwidth. It
  runs on a transfer queue where the device has one.
- Read-only arrays with a source need no copy out. Their uses split into intervals, and a
  later interval loads them again. This covers a model larger than the card.
- Arrays the GPU wrote are copied out before their memory is reused. A host source never
  silently replaces contents the GPU changed.
- The share can shrink while a plan is in use, for example when another graph gets a
  queued run. The next run! bakes the copies for the new share; a running plan finishes.
- Two graphs that do not fit together take turns in larger pieces, at submission
  boundaries. A long run is split into submissions for this. A graph waiting for its turn
  has nothing pinned except arrays of submitted work.

timings(g) reports the bytes moved and the time spent waiting for them. Only a single
launch whose own arrays do not fit throws OutOfDeviceMemory. Measure the result against
the same work at full residency; this rule is not a promise about speed.

### Copies between devices

An input may name an array of a graph on another device (§16.1). Core copies it after each
run of the producer that writes it. call!(target,copyto!,dst,src) is the explicit form.
Both take one coherent snapshot of the source through the shared snapshot/copy/hold
protocol, go through host memory where the devices share none, and publish the
destination with a token. Neither blocks the caller or idles unrelated work. Qualified
peer/external-memory candidates may replace the staging while preserving snapshot,
publication and holds; no zero-copy claim is made for arbitrary driver pairs.
Arithmetic that mixes devices remains an error, and scratch cannot be the source after
its run.

Reservation statistics have fixed units: reserved is physical bytes in
Mantle-owned native blocks (including caches); mapped is the subset currently
bound to sparse virtual ranges; virtualreserved is reserved GPU address space,
not physical bytes. Never add mapped to reserved to estimate physical usage.
Opaque/external handles and host-copy bytes are reported separately with known/
unknown provenance; imported aliases are not counted as a second owning block.

## 13. Cache ownership and pressure

A native cache hit must return a live held object, not a raw handle whose last
owner can retire it concurrently. The same core cache-publication machinery
serves graphics pipelines and samplers: per-key serialization, no compilation
or device allocation while the map lock is held, and explicit object holds for
plans/bindings/submitted work. Keys contain code/config/layout/fixed state;
GPU resource addresses and captured array objects are never cache-key roots.
Captured shader data belongs in argument slots and resource holds.

One bounded device-owned idle-object policy may retain native objects for warm
reuse after the last active use by a plan. It is shared policy, not one LRU per
backend. Initial limits are 64 idle objects, 64 MiB of known native bytes and
8 idle objects of unknown size, whichever binds first. This is a measurable
cache bound, not a claim that an unknown-size native pipeline costs zero.
Pressure first drops idle cache holds and trims empty blocks, before evicting
live array data. Active plan/token holds keep objects alive independently.
Invalidation removes the cache hold; destruction still waits for last GPU uses.
CodeInstance owns compute code/metadata and its per-device entry; pressure can
drop an idle native entry without erasing Julia code or introducing another
kernel dictionary. A later native rebuild uses the same owner/key and reports
its cost.

Weak owner links prevent an idle list from retaining every dead CodeInstance or
consumer program forever. Native object finalizers enqueue drops through the
existing release engine. A ready weak entry pointing to an object whose hold
count reached zero is a miss; it cannot resurrect the old handle even before
the final driver destroy. Release checks do not acquire cache locks while a
resource/channel lock is held. The compile/record separation is unchanged.

Native raw allocation reports `RawMemoryExhausted(heap,bytes)` for recoverable
GPU allocation exhaustion before claim. Core tryacquire catches this typed
condition, runs pressure outside pool locks, and retries boundedly. Base
OutOfMemoryError (CPU bookkeeping allocation) and other driver errors propagate;
this is typed error handling, not a feature-detection try/catch probe. All
postclaim enqueue failures still use terminal quarantine, regardless of error
name. Cache creation/pressure also happens before claim.

## 14. Enforce recording purity and cell isolation

`checkrecord!(dev,true)` enables a device-owned debug guard. record! enters it
for the recording task and leaves it in finally. All semantic resource reads
used by compile/run pass through typed snapshot accessors; the guard rejects
reading storage, dimensions, pending changes, membership, cells or live native
handles while recording. Direct getfield on those mutable representations is
restricted to their owning accessors; the source/typed-IR audit enforces this,
including generated helpers. A backend emitter receives immutable commands,
slot addresses and deps, never a live ArrayState to inspect. Read counters alone
cannot prove purity if arbitrary getfield bypasses remain.

A negative control `withrecordguard(dev) do; readresourcesnapshot(a); end` must
throw RecordStateRead. A failed guard must unwind before a subsequent valid
record. `cellaccesses(g)` exposes compiled memory-origin facts (node id/role,
source-cell reads/writes), derived from the actual selected code's taint/IR
analysis and checked against resource uses. It distinguishes source Cells from
ordinary argument slots and GPURef data slots. Only head/prepare, TLAS record/offset preparation and compiler-inferred device
resize! metadata writers may access source Cells;
ordinary launch/raster/shade kernels read prepared slots. Cell pointers cannot escape through an opaque native argument or an untracked raw-pointer cast.
The public launch API does not expose source-cell addresses; only the compiler-owned resize! intrinsic lowering receives an internal write capability.
A backend must qualify the check against its compiler output rather than merely
stamp every ordinary kernel with "no cell reads". THR-04 and KL-10 define the
executable acceptance cases; debug checking is off on performance runs.

## Graph-declared readback snapshots

Array(array) is the standard blocking conversion of accepted device work/ordered
pending resource changes; it never chooses or runs a graph. call!(target,Array,array),
target Graph/Group, declares a recorded position and returns a future, regardless of
prior compilation. Both use one shared snapshot/copy/hold/visibility recipe. There is
no Readback(array) and no Readback(future) (user decision 2026-12-18); fetch starts no work.

Every run copies at each declared position. There are no requests. An output that is
wanted only in some runs is declared in a when! Group, deleted after its fetch, or read
with Array(array) between runs.

A future that a fetch block uses (§16.3) may be declared inside repeat! and when! Groups;
the block is called for every trip that reaches the position. Outside a block,
fetch(future) is only defined for a future declared outside of loops and conditions; in
one it throws and names the block form. It waits for the run that was submitted last when
fetch was called and returns that run's snapshot.

The copy has an explicit source-read and
destination-write dependency, so source liveness reaches the copy and later
source writes follow it. Readback destinations do not alias explicit scratch storage.
Vulkan's recorded copy includes a transfer-write to host-read visibility barrier;
coherent host-cached staging is read only after the captured execution token.
The shared-memory implementation uses a normal graph copy kernel.

Graph owns stable output IDs. Each plan generation owns its output bindings and
reusable staging slots. Compatible plan replacement keeps outputs by ID. Each run
publishes a snapshot carrying that run's token and a hold on the slot's resource.
`fetch` waits for the captured token and makes an owning CPU array; no submission is
made. Before a run overwrites a staging slot, core materializes the snapshot in it if a
fetch waits for it, and drops it otherwise. Internal plan retirement remains nonblocking
and drops its slot holds, while a snapshot that a fetch waits for keeps its storage.
A skip or failure before a copy is accepted makes fetch throw for that run; fetch never
returns the snapshot of an earlier run in its place. Already accepted copies retain their
published token/storage and complete or fail according to that work; later unrelated
stage/present failure cannot erase acceptance. A moved native source binding is
recompiled/recorded before replay; a changed logical size is captured with payload using
capacity-bounded storage. Exceeding the recording/placement bound rebuilds the affected
plan/output slot, preserving Graph identity and already submitted snapshots. The public
lifecycle is run!(g)/free!(g); Plan and record! remain internal.

Warmup runs copy like any other run. Warmup can mutate persistent state and has no
implicit reset. The Graph keeps no history of completed results: retention is bounded by
the staging slots plus the arrays that callers hold. Native staging/CPU memory bounds
still require the existing F117 qualification.

## 15. AScanner qualification of the existing GPU-size model

The 2026-10-29 AScanner/Bosgame review adds consumer migration and qualification
coverage to an already settled design. It does not introduce a new array-shape abstraction or general overflow policy.
Public spelling now follows Base.length/size and Base.resize!; Cells/preparation
remain the same internal size model. Explicit storage lifetime follows api.md.
Source fingerprints and inspected paths are recorded in
`experiments/review-2026-10-29/ascanner-gpu-extents.json`. The consumer already has
working retained-frame and CUDA qualification evidence; the observations below
are source-level migration gaps, not newly executed failures.

### Settled representation and compaction

An array's capacity is its allocation bound. Its logical size is GPU-resident
resource metadata: the Cell/compiler-inferred device resize! model already specified in the plan,
conceptually `a.size::GPURef`. Head/prepare nodes propagate that size into
consumer argument slots and launch commands. Ordinary numerical kernels use
the prepared descriptors (§14); this is not a second unrelated user-managed
counter that must be threaded through every array operation.

A stable application builder `app_compact!(target, active, particles, predicate)`
emits declarations to evaluate flags, scan them,
scatters selected values and publishes the resulting count with
`resize!(active, selected_count)`. Reserve output capacity for the maximum input count: a
correct selection cannot produce more outputs than inputs. Scratch is declared
explicitly. A final count writer executes even for an empty input and publishes
zero; numerical work and the count write are ordered before consumers.
No host count readback or automatic growth/retry is required for this operation.
The builder is illustrative application/library composition, not a public Mantle
compact! overload or a recorded-call registration requirement.

`length`/`size` inside subsequent kernels observe the logical GPU size. Composed
operations plan scratch and maximum work from capacity, then consume that live
size on the GPU. Changing it within the allocation bound does not require shader
compilation or plan rebuilding. On the CPU, Base.length/size return a GPUInt (§16.1):
graph nodes that use it follow the size, and the CPU reads it only when it needs the value.
Int(length(a)) is a fixed number. call!(target,Array,a) captures a graph position; Array(a) captures
accepted work without a graph position. CPU results use ordinary host length/size.

A view used in a kernel can be constructed there from its parent and GPU bounds.
The parent and bound resources remain dependencies. Composed operations over
such a subrange must carry those bounds to their internal kernels; a local
view does not convert an integer-only host planning helper into a dynamic one.
This review does not require a new public `dynamicview` constructor or array type.

### Concrete consumer migration

In the inspected `MatrixConverter.ge2sym!` source, `select_flagged!` returns a
GPURef, the next `loose_resize!` method accepts only `Integer`, and later arguments
call `Int32(m)`. That is a consumer conversion gap: the resulting logical size
must remain GPU state and downstream operations must use it. Adding a hidden
scalar download would defeat the retained computation. This source path was not
executed by the review.

The working contact path uses full-size views, separate GPU counts and inactive
sentinels. Preserve its validated results while migrating appropriate operations
to the canonical array-size metadata. The `cub.jl` reduction/scan/sort helpers
currently accept host integer lengths; their dynamic-input paths need the same
migration. P6.A24 and P11.G94 track this work rather than a new core design.

### Additional consumer qualification

These are **specified, unimplemented** acceptance cases for the existing
P4.A3/A10/A11/A12 contract and its composed operations. They are not native test
passes. Use independent expected values and poisoned inactive storage; retain
KL-01–10's underlying size/bounds/growth/readback invariants, migrating their
old explicit size-handle calls to inferred device resize! effects. KL-05's
out-of-capacity publication becomes a checked rejection, not a permitted invalid
logical descriptor; no automatic growth/retry is introduced.

| Gate | Required behavior |
|---|---|
| KL-11 | One recorded compaction replays through counts 0, 1, G-1, G, G+1, capacity, 0 and active again. Kernel-visible size and consumer work agree; count publication handles empty input, tails remain outside the logical result, and compile/record counters stay unchanged within bounds. |
| KL-12 | Compaction → scan → stable key/value sort → run reduction/unique → gather/copy/reduction composes without host count reads or integer conversion. Empty identities, ties, maximum-valued keys and poisoned tails have exact expected results. |
| KL-13 | A kernel constructs views from GPU-produced offsets/counts; composed consumers receive those same bounds. Parallel COO rows, columns and values use a consistent logical count. No extra public view/array abstraction is introduced. |
| KL-14 | A repeated/conditional body publishes an extent more than once before different consumers. Cover active, empty, skipped, zero-trip and reopened executions. Prepared descriptors refresh after each producer, not only at the run's head; partial workgroups preserve collective participation. |
| KL-15 | Producer/consumer graphs share an array and its logical-size state. Plan replacement, retained handles and host snapshots preserve matching payload/size and their existing synchronization/lifetime contracts. |
| KL-16 | A CUDA.jl allocation imported into a CUDA graph uses its existing storage with retained ownership and explicit stream ordering. GPU-size changes reach downstream descriptors without host readback or mutation of an in-flight native graph. |

P4.G4/P6.G4 require the relevant cases on every joined backend, including native
indirect launch and capacity predication. Extent dependencies include aliases,
callable captures and library-internal launches; extend the existing KL-10
compiler-origin audit to these consumers. A predicated launch must preserve
workgroup barriers and reduction identities for its partial tail.

Phase 11 must exercise the actual sparse-conversion and retained contact paths,
not only toy kernels. Keep the same-GPU interleaved performance comparison at
capacities 32/128/512 and a large sparse-live case. Bosgame's saved report already
shows slower larger frames despite one native graph launch. Distinguish live
work from capacity/padding work, and record scratch peak and complete frame
latency. Fixing host-count assumptions is not itself a measured speedup.

## 16. Composable regions, resource effects and review corrections

This section supplies execution protocols for api.md's reconciled entry points.
It replaces the old early-expansion/kernel-only/lifetime-by-location restrictions;
it does not create another runtime. Existing atomic, WSI, pressure and direct-restore
evidence/rulings remain in force. Implementation and native qualification are open.

### 16.1 Graph ownership, inputs and calls

User decisions of 2026-12-16. They replace device-owned arrays, the creator hold and
hostcall!. Not implemented yet. The recording device inside call! is tested as a prototype
(VideoEdit/experiments/recording-device). Limiting it to call! is a proposal; the user has
not confirmed that it replaces the ban of 2026-10-29.

#### Arrays belong to one graph

1. MantleArray, GPURef, RNG, Image, BLAS and TLAS are created on a Graph and belong to it.
   A Group may be given instead; it only matters for scratch=true, where it names the
   region whose trip the scratch belongs to.
2. Nodes keep an array alive: nodes of its own graph, nodes of other graphs through an
   input, and BLAS/TLAS objects that contain it. Submitted runs, unfetched futures and
   vendor leases keep the memory until they are done.
3. An array that no node has used yet stays until a node uses it or the graph is freed.
   Once used, it is freed when its last node is deleted. This is judged at the start of
   the next run!, so an edit may delete the only node and add another one. Nothing waits
   for the garbage collector.
4. A variable that still names a freed array throws ArrayFreed, with the name of the
   deleted node, on any use.
5. free!(g) and the finalizer of g delete all nodes of g. There is no free!(array) and no
   array finalizer. Arrays that another graph uses through an input survive.
6. The memory of a deleted array retires against the tokens of its last uses. Only free!(g)
   waits for the GPU.

free!(g) during a run (user decision, 2026-12-17):

1. It stops all further submissions of g, waits until the GPU has finished what was submitted
   and the fetch blocks that got results from it have returned, and then deletes the nodes.
   When it returns, nothing of g runs any more.
2. The wait is short for a run that is split, and as long as the launch for one long launch.
   wait(g) before free!(g) finishes the run first.
3. If a run was cut short, the arrays hold what its submitted parts wrote. That includes arrays
   that other graphs use, so their contents may belong to an unfinished step.
4. A run! or wait(g) in another task, and the fetch of a result that was not computed, then
   throw that g was freed. An error of g that no wait has shown yet is thrown by free!(g),
   after everything is freed.
5. An unfinished run keeps its graph alive. A graph whose last variable is gone finishes its
   run, and the finalizer never has to wait.

Persistent creation data initializes once. Host data is copied at construction unless
readonly=true, which keeps the caller's array or memory-mapped file as the source.
scratch=true asks for run-local memory. Scratch with data initializes on every execution
of its owning region; type/dims construction leaves bytes undefined until written. A raw
Write effect is not proof of full initialization; high-level recipes declare coverage and
raw authors retain their ordinary obligations.

Scratch lives for one run, or for one trip if its owning Group repeats. Core may keep
several instances for trips in flight. A scratch handle cannot be an input of another
graph, be read by Array(a), or be held by a persistent composite.
call!(target,Array,a) copies it before its lifetime ends. readonly=true and imported
arrays are persistent; conflicting options reject atomically.

#### Inputs connect graphs

```julia
points = input(render, pos)                        # an array of another graph
frame  = input(render, RGBA{N0f8}, 1920, 1080)     # must be given to every run
keys   = input(chat, Float16, 64, 0; capacity = 64 * 4096)  # a run may bring another size
run!(render, frame => cached[17], points => cached_pos)
```

1. An input is a node of its graph and a MantleArray to everything else. It stands for an
   array of another graph or another device, or for a KernelAbstractions array. Arrays of
   other devices are copied in, the others are used in place. A CPU array is rejected and
   the error names `a[:] = data` (next part).
2. An input with a default uses it whenever run! names nothing else. A run without a value
   for an input that has no default throws before submission.
3. Another value needs no new bake. Another size repeats only the recordings that looked at
   it (see "Sizes are GPUInts"); diagnostics count them. Kernels read the address, size and
   strides from argument slots that belong to the run. Vendor libraries, acceleration
   structures and render targets that fix an address are rerecorded or given a copy;
   diagnostics report it.
4. A run sees the output of another graph as of the producer's last submitted run. Later
   runs of the producer that write it wait for the reader. This is the normal hazard
   order of §1, also for runs that are split into several submissions.
5. The array given to a run is held until the run's token passes.
6. Rejected before submission: more elements than the capacity, another element type, rank
   or device, and an array that overlaps another argument of the same run when one of the
   two is written. Overlap is judged by allocation, not by object identity.
7. length and size of the input, in kernels and as launch sizes, follow the array given to
   that run.

A fast graph that reads a slow one, such as a window that shows a simulation, would wait for
the run being computed (rule 4). It reads a finished result instead (user decision,
2026-12-17). This needs nothing new:

```julia
shared = Graph(dev)                                # owns what the window reads
shown  = MantleArray(shared, Float32, n)
call!(shared, copyto!, shown, input(shared, level))
while isopen(window)                               # in the task of the simulation
    run!(simulation); wait(simulation)
    run!(shared)                                   # the window waits for this copy at most
end
```

- All arrays copied by one run of `shared` belong to the same step. Copying 200 MB took 0.6 ms
  on the RX 7900 XTX and 1.3 ms on the RTX 4000 Ada. It costs the memory of the copy.
- An image that is written completely in every run needs no copy. It is an input of the writer
  and of the reader, and three images take turns with run!(g, picture => images[i]). After
  wait(g) the writer publishes the index. With three, the image being shown is never the one
  being written.
- There is no input(g, a; wait=false). Its result would depend on timing, and its spare
  copies would be hidden.

#### Data from the CPU: write, then run

User decision (2026-12-17). It replaces inputs with a function and inputs without dims.

```julia
positions = MantleArray(render, Point3f, n)
camera    = GPURef(render, firstcamera)
for k in frames
    positions[:] = newpositions(k)                 # queued, the data is copied at the call
    camera[] = newcamera(k)
    run!(render)                                   # uses everything written above
end
```

1. `a[r] = data`, `copy!(a, data)`, `copyto!(a, data)`, `ref[] = x` and `resize!` from the
   CPU queue a change. Any task may do it at any time. Nothing is submitted at the call.
2. A run takes exactly the changes made before its run! was called, in the order in which
   they were made, for all of its arrays. run! notes the current number of the device-wide
   order, and all parts of a split run stop there. A change made later waits for the next
   run, also if the run before it has not started on the GPU.
3. Take the newest state right before run!, in the task that calls it. RayMakie does this:
   its render loop asks ComputePipeline which nodes are dirty, writes those arrays and runs.
   However often the state changed since the last frame, each array is written once, and
   everything in a frame belongs together. Writes of another task are safe, but a run may
   start between two of them.
4. A write never waits for a run. With a minimized window no run comes, so it would wait
   forever. Instead the waiting data is bounded: a change replaces waiting ones that it
   covers, and the waiting data of one array never takes more memory than the array. Partial
   writes that would exceed this are merged into one.
5. run! waits when the CPU is too fast. Graph(dev; ahead=2) allows that many unfinished runs,
   one on the GPU and one behind it. run! submits first and then waits until the limit holds
   again, so the state that the caller takes next is as new as possible. A run is unfinished
   until its fetch blocks have returned (§16.3), so a slow encoder slows the loop down too.
   The wait lets other Julia tasks run. `ahead` is larger for a loop whose reads take an
   uneven time. The default of 2 is not measured.
6. A loop that needs new data from the CPU in every trip is a Julia loop with one run! per
   trip. repeat! is for loops that have their data on the GPU. Numbers known in advance, such
   as a step size per trip, are an array that kernels index with iteration(group).
7. CPU work for several frames at once is ordinary Julia: Threads.@spawn and fetch(task).

Costs on 2026-12-17 with today's Vulkan path (VideoEdit/experiments/queued-writes):

| | RX 7900 XTX | RTX 4000 Ada, PCIe x4 |
|---|---|---|
| a run with a small write per trip, against repeat! | +6 us | +14 us |
| GPU time for a 12 MB write, one 4K video frame | 0.6 ms | 2.1 ms |
| GPU time for a 200 MB write | 8 ms | 31 ms |
| 60 runs queued without a limit | 242 ms in run! | 0.5 ms in run!, 1.2 s left to do |

The copy to the GPU runs after the previous run of the graph, and the GPU does nothing else
meanwhile. Core may start it earlier, into a spare copy of the array, without a change of the
API. This is not part of the first version.

Centroids streams its vectors this way today, with windows of about 1 ms, and reports the
RX 7900 XTX as 98 to 99 % busy.

#### Sizes are GPUInts

User decision (2026-12-16). The size of an array lives on the GPU (§15), and kernels may
change it. length(a) returns a GPUInt and size(a) a tuple of them, for every MantleArray and
everywhere. GPUInt <: Integer. GPUInt(counts, 3) is the third entry of an integer array,
GPUInt(ref) the value of an integer GPURef, GPUInt(n) that of iteration(group).

1. +, -, *, div, cld, fld, rem, min and max give another GPUInt and read nothing.
2. A node that gets a GPUInt, as a launch size, an argument or inside an argument (a struct,
   a closure, the axes of a broadcast), depends on the array it comes from. Every run uses
   the size the array has when the node's turn comes. The launch is indirect if a kernel
   writes the size. The kernel receives an Int.
3. Everything that needs the value on the CPU reads it: Int(n) and other conversions,
   `n::Int = length(a)`, comparisons, isempty, indexing, hash, print. If the CPU set the
   size, Mantle knows it and nothing waits. If a kernel wrote it, the read waits for the
   submitted runs that write it.
4. The value read is the size after the changes and runs that were submitted when length(a)
   was called. A later run! does not change it; core keeps the number while the GPUInt exists.
5. The size of scratch that a kernel writes cannot be read on the CPU. It throws.
6. While call! records, every size the CPU sets can be read. Mantle notes that the recording
   depends on it and records again when it changes: after a resize!, or when a run brings an
   input of another size. Only a size that a kernel writes cannot be read while recording;
   way 3 below is used. capacity alone makes no difference here.
7. GPUValue(f, xs...) is f(xs...) for other isbits types, such as a small struct that holds a
   length. f runs on the GPU once. Only launchers need it.

A GPUInt is not an Int. Methods typed ::Int or ::Dims throw a MethodError, `n === 4` and
`n isa Int` are false. Mantle's own methods accept Integer. A library that rejects a GPUInt
is patched to accept Integer (user ruling 2026-12-16: no fallback on errors); own code may
also pass Int(length(a)).

Recording again, with baking, took 1.5 ms for mul!, 0.5 ms for a broadcast and 6.6 ms for
AcceleratedKernels' sort on both GPUs of §9 (today's Mantle, a graph with this call only).

Not built yet: the lazy read, keeping old numbers, and recording again after a change.

#### call! puts a Julia function into a graph

call!(target, f, args...; writes, kwargs...) takes the first way that works:

1. **Launcher.** A package defined operation(f, args...) or a method of f for recorded
   arrays (§9). An operation stays a node, and baking picks a variant.
2. **Recorded.** f runs once, now, on arrays that carry a recording device. Every
   KernelInterface or KernelAbstractions launch, copy and fill on them becomes a node of
   target, with effects from the normal inference. similar gives scratch; an array f
   returns becomes persistent. Nodes are collected first and published together. If f
   reads a GPU value, indexes a scalar, or passes an array to code Mantle cannot see, the
   recording is dropped and way 3 is used. An error in f is thrown to the caller of call!
   and adds no node. It never leads to way 3.
3. **Between two submits.** In every run, core ends the submission before the node, waits
   until the arrays are ready, calls f with the device's own array type (withview), whose
   sizes are Ints, waits
   for its stream and continues. All arrays count as read and written unless writes names
   the written ones. submissions(g) shows each such place with the reason.

Rules for the recording device:

- It exists only while call! runs f. Returned arrays are ordinary arrays of the graph, and
  an array f stored somewhere else throws on the next use.
- f runs once. Host branches on values that were known while recording are fixed, as for
  any code that builds a graph. CPU values that change per run are written before run!.
- Sizes are GPUInts as everywhere else. capacity(a) is an Int the CPU always knows. How
  library code deals with both: §9, "Library functions".
- KA.get_backend(a) returns the Mantle device of the graph, or the recording device inside
  call!. Launching a kernel on a MantleArray outside of call!, dispatch! or draw!
  throws and names them. So do mul!, broadcasting and similar methods.

Results: a function returns what its body returns. mul! gives back C itself. A CPU value,
such as sum(a) or Array(a), becomes a future. A ! in the name says nothing about this.
In-place reductions with a device destination, e.g. call!(group,sum!,r,A), keep the value
on the GPU, where a later kernel reads r[1]. Empty input still publishes the identity.

Target-aware graph builders, e.g. PrintSim.step!(group,world,state,dt), are called
directly with a Graph or Group. They add nodes during construction and need no call!. A
function that submits runs or waits is host code and belongs in neither.

A host-to-device copy in a graph, call!(target,copyto!,a,data), takes its data at
declaration and replays it. Data that changes per run is written with a[:] = data before run!.

For GPU-sized operands, operation providers keep shape dependencies
before generic host axis instantiation and prepare/validate descriptors on device.
Two sizes that come from the same array are equal without reading them.

#### Compiling before the first run

User decision (2026-12-18). `compile!(g)` does everything the first run! does before it
submits: inference of every kernel, baking, native code and recording.

```julia
g = Graph(dev)
app_declare_tracer!(g, scene)             # arrays and nodes; nothing is submitted
ready = Threads.@spawn compile!(g)        # the window's graph keeps running meanwhile
```

1. compile!(g) submits nothing and changes no array. Afterwards peakbytes(g) is known, and
   run!(g) compiles nothing until the graph is edited or a run brings an input of another
   size.
2. It may run in any task, also on another thread while other graphs of the device run.
   A run!(g) of the same graph waits for it. A second call does nothing.
3. Creating arrays and declaring nodes submits nothing either and needs no channel, as for
   writes (above). So the task that compiles a graph can also build it. This matters: more
   than half of the cost of a new kernel is paid when its node is declared, because the
   declaration infers its reads and writes.
4. A kernel is compiled once per device. Another graph with the same kernels bakes without
   compiling them.
5. Errors of inference and baking throw at compile!(g), as they do at the first run!.

Costs on 2026-12-18 with today's Mantle (VideoEdit/experiments/missing-points), in ms:

| | RX 7900 XTX | RTX 4000 Ada |
|---|---|---|
| new small kernel: declare / bake / record / first run | 54 to 55 / 38 to 44 / 0.3 / 0.1 | 53 to 56 / 44 to 46 / 0.3 / 0.1 |
| the same kernel in a new graph: declare / bake | 1.1 / 0.1 | 0.4 to 1.1 / 0.1 |
| worst frame of a 1 ms job every 16 ms, alone | 2.2 | 11.2 |
| the same while 40 new kernels are baked in a task of its thread | 35.7 | 61.6 |
| the same with the bake in a task of another thread | 6.5 | 12.9 |

Today only the bake can move to another thread: creating a Buffer there fails with
"SubmitChannel is single-writer". The first graph of a session also pays for Julia compiling
Mantle itself, 944 ms to bake and 649 ms to record here.

The three frame times of the RTX 4000 Ada are at its idle clock. The card lowers its clock
when it has little to do: 2280 MHz under continuous work, 435 MHz with 50 ms between runs,
210 MHz after seconds without work. The job's time follows the clock, 1.05 ms at 2280 MHz and
11 ms at 210 MHz, and a job of 1 ms every 16 ms does not raise it again. Work back to back has
the full clock after about 100 runs. So a paced measurement on this card depends on what ran
before it. This first looked like a slowdown by baked plans, because the card has no work
while Julia compiles (ledger F160; VideoEdit/experiments/ada-slowdown). The RX 7900 XTX
takes 0.9 ms back to back and 1.9 ms with any pause.

#### Without a graph

Code that wants to run something once, directly, uses the arrays of a KernelAbstractions
backend (CuArray, ROCArray, ...) and no Mantle arrays. input(g, x) brings such an array
into a graph, and call!(target, f, a) lends a graph's array to such code in every run. Reading and setting
the contents of a graph's persistent arrays from the host stays possible at any time:
Array(a), copyto!(host,a), a[r] = data, copy!(a,data), resize!, length.

Declaration validates all generated nodes/controls/effects/captures/holds together,
reserves publication and commits once. Failure leaves nodes/holds unchanged. An
inferred resize writer and its prepares cannot be published partially.

### 16.2 Size effects and producer descriptors

Device resize! is a metadata-write intrinsic. Inference supplies its ABI-internal
write capability; ordinary device arrays expose no Cell pointer or separate public
size handle. It validates dimensions/capacity, changes that invocation's descriptor
and publishes metadata without changing address or allocating. Aliases of the same logical root header in
that invocation observe the local size update; independent headers/ordinary views retain their
own extents. Compiler alias/effect lowering must qualify this without adding
source-Cell reads to ordinary length queries. Other invocations
retain entry descriptors; no grid-wide barrier is implied. Subsequent dependent
dispatches receive prepared dimensions, including aliases/captures/library kernels.
Static views retain their own extents; device-local views from GPU bounds are normal
views with explicit parent/bound dependencies.

Compaction uses one canonical root and size. Checked internal producer descriptors
cover available capacity while its previous logical length may be zero. Flags ->
scan -> scatter -> final resize publisher are explicit command dependencies, and
consumer descriptors follow both payload and metadata. Empty input still executes
a single count publisher. Scratch partials track their actual live block count,
not their allocation capacity. This is the implementation protocol for the settled
size model, not another public array type or capacity-overflow policy.

Appending (user decision 2026-12-18). `i = reserve!(a, n)` takes n slots after the end of a
and returns the index of the first one, or 0 when they do not fit into capacity(a).
`push!(a, x)` is reserve!(a, 1) and a store; with a full array it is a kernel error (§16.3).
reserve! is a provisional name.

```julia
function app_collide!(contacts, bodies)
    i = KI.get_global_id().x
    for j in app_neighbours(bodies, i)
        app_touch(bodies, i, j) && push!(contacts, Contact(i, j))
    end
end
dispatch!(g, app_collide!, (contacts, bodies), length(bodies))
dispatch!(g, app_resolve!, (bodies, contacts), length(contacts))   # follows the appended size
```

1. It is a size write like resize!, found by inference. Later dispatches get the new size,
   and a launch over length(a) reads it on the GPU.
2. A reservation that fits is one atomic addition to the size, without a lock or a loop.
3. A reservation that does not fit takes nothing. From then on every reservation of that
   launch returns 0, also a smaller one. The size after the launch counts exactly the
   reservations that fit. For this a failed reservation writes the size it saw into a
   second cell with an atomic minimum, and the next prepare publishes the smaller of both.
4. Inside the kernel length(a) stays the size at entry, for every invocation. Indexing a is
   checked against capacity(a), because the reserved slots lie behind the size at entry.
5. The order of the elements is not specified and may differ between runs. A kernel that
   needs the order of its input uses flags, scan and scatter (above).
6. Not on views. reserve! and resize! of the same array in one kernel reject at declaration.
7. Several lists in one array, such as Hikari's queues per material, keep their counter
   array and launch with GPUInt(counts, i).

2^25 invocations of which a share appends one Int32, on 2026-12-18 with today's Mantle
(VideoEdit/experiments/missing-points), in ms for the RX 7900 XTX / RTX 4000 Ada:

| | 1 % append | 50 % | 100 % |
|---|---|---|---|
| each writes its own slot, no list | 0.19 / 0.22 | 0.20 / 0.86 | 0.20 / 0.42 |
| one atomic addition per element | 0.26 / 0.24 | 0.50 / 0.69 | 0.52 / 0.72 |
| one atomic addition per subgroup (Hikari today) | 0.27 / 0.24 | 0.51 / 0.69 | 0.52 / 0.95 |
| per element, list already full | 0.25 / 0.22 | 0.41 / 0.57 | 0.41 / 0.57 |

Not measured: several lists in one kernel, reservations of more than one slot, the second
cell of rule 3, WebGPU, where the size cell has to be declared atomic.

The authoritative applied dimensions live in the Cell once a GPU writer exists;
host requested dimensions describe only ordered pending host changes. Never restore
or validate a store using stale requested dimensions as if they were the GPU result.
Host stores with unknown logical bounds use a prepared descriptor and checked store
kernel, not an unconditional inline/copy command. Invalid ranges record an error
without writing. copy!(a,data) can establish known dimensions through its atomic
discard-resize/store sequence. For rank > 1, host resize!(a,n) requires known prefix
axes; otherwise provide explicit dims rather than implicitly downloading size.

Capacity is the usable allocation bound, including backed page rounding rather
than the larger unbacked virtual reserve. Unplaced/evicted resources retain that
bound as an allocation/restore requirement; the field is not a resident-byte count
and capacity(a) does not allocate or execute work. Placement/restore must establish
backing of at least that bound before publishing address/capacity descriptors. If
it cannot, fail preparation rather than expose an unbacked producer range. Native
storage and its prepared capacity version remain held for all submitted users.
Device resize and producer bounds use that prepared backed capacity. Explicit trim
captures/validates one logical-size version, may require a visible metadata checkpoint
before host-native page binding, and reduces capacity only at accepted unmap commit.
Later host growth may remap the existing virtual range. Resizes/uses cannot race a
checkpoint's version lease. Candidate output-capacity requirements are revalidated;
an explicit trim cannot leave a checked producer writing unmapped pages.

Host growth after a GPU size writer also retains an ordered preserved-prefix
extent. Prepare the old descriptor and copy min(old logical bytes, new logical
bytes) before publishing the new dimensions/address. Do not freeze a keepbytes
integer from stale requested dimensions when queuing Resize. Known extents use a
native copy; GPU extents use the shared bounded copy recipe or a qualified native
equivalent without a host scalar roundtrip. New elements beyond the old logical
extent remain uninitialized until explicitly written, even when their backing
already existed. This uses the same shape/metadata preparation and copy protocol.

Eviction HostCopy retains the coherent GPU dimensions as well as bytes. Restore
publishes that saved shape and the new address/capacity, then applies later pending
host resizes in sequence. It never overwrites saved GPU dimensions with the stale
host requested shape. These use the existing snapshot/transfer-lease protocol;
no independent size counter or backend restore algorithm is introduced.

### 16.3 Regions, recipes and native control

RegionNode retains a semantic operation recipe, arguments, code/eligibility key,
effects and stable outputs. Compile materializes it with fresh plan-owned scratch;
an invalid shape domain re-emits the recipe,
not just the old kernels. Retained recipe shape dependencies are validated at their origin. Ordinary host
shape integers are fixed snapshots, never silently assumed to remain dynamic.

Nested Group/Loop/condition trees remain structured until core selects an enabled
encoding. Native candidates report supported node families/nesting/update limits;
portable expansion is one shared core algorithm. Control resets follow lexical
invocation, not just top-level run. Internal prepare/build/library work participates
in region predicates and exit frontiers. Fetch blocks and calls
between two submits are allowed at any depth; core splits the loop where the GPU has to
wait for the CPU (§3). Library eligibility is
actual recordability, effects, caller workspace and control support, not a blanket
kernel-only rule. Private-stream closed capture can supply a library subgraph.

References: [CUDA conditional/device graph constraints](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html),
[cuBLAS graph support](https://docs.nvidia.com/cuda/cublas/index.html#cuda-graphs-support).
These establish available native mechanisms, not universal eligibility or a HIP
equivalent. Measure expanded/native compile time, executable/slot bytes, stop cost
and full workload time; a native region that cannot meet budget semantics declines.

#### Flags of repeat! and when!

User decisions (2026-12-17). A flag is a GPURef, a one-element array, a size such as
length(rays), or the result of a fetch block.

1. A flag on the GPU is tested before every trip, also before the first one. A loop can run
   zero times. PrintSim's conjugate gradient needs this when the start is already good enough.
2. The result of a fetch block inside the loop has no value before the first trip, so that trip
   always runs. Put the loop into a when! region to skip it.
3. A flag on the GPU keeps its value between runs. Set it again before the loop, as all loops in
   PrintSim and Hikari do. Otherwise the loop that stopped in one run is skipped in the next.
4. A size as flag means "run while not empty", without a kernel and a GPURef for it. Hikari's
   three loops over ray queues work like this today. Other conditions need a flag of their own.

#### Results to the CPU: fetch blocks

User decisions (2026-12-16 and 2026-12-17). The CPU writes data before a run (§16.1), and a run
gives its results to fetch blocks. What a block returns is only a flag, so inside a run
nothing goes to the CPU and back.

```julia
fetch(call!(frame, Array, yuv), frameno) do yuv, k
    app_encode!(writer, yuv, k)                  # the GPU works on the next frame meanwhile
end
again = fetch(call!(solve, sum, residual)) do r
    r > tolerance && !cancelled[]
end
repeat!(solve, 200; while_nonzero = again)
```

| | fetch(f, values...) |
|---|---|
| Values | At least one future from call!. iteration(group) and GPURefs may come with it; f gets the value they had in that trip. Without a future it throws and names `a[:] = data`. |
| Result | A Bool or integer, usable only as the flag of when! and repeat!. Any other use throws at declaration. Blocks that only write a file or a log return what they like. |
| Called | Once per trip of the innermost Group among its values, if all its futures were computed in that trip. |
| When | When its futures have reached the CPU. Core copies them together with the part that computes them. |
| Who waits | Only what depends on the flag, and run! if too many runs are unfinished (§16.1). |

1. The calls of one block never overlap and follow the order of trips and runs. Different
   blocks may run at the same time. They run on another thread, without any graph, plan,
   resource or channel lock.
2. A submission ends before the first GPU node that needs the flag of a block which waits for
   GPU work of this run. A device that can wait for a host signal may get the later part
   early; otherwise a core task submits it.
3. run!, free! and wait on the same graph throw inside a block. So does Array(a) if the
   running graph writes a. A write is allowed and reaches the next run, like any other.
4. After an error nothing of the run that is not submitted yet will be, and no further block
   of the graph is called. Submitted work finishes, and the arrays hold its results. The next
   run!(g), wait(g) or fetch throws the error with the name of the block. It is thrown once;
   after that the graph runs again (Errors in kernels, rule 3).
5. A run is finished, for wait(g), fetch and the limit of §16.1, when its last submission and
   its last block are done. Later runs that need an array of an unfinished run are held back
   until its last part is submitted, as for split loops.

What the GPU computes and the GPU needs again stays there. A language model picks its next
token on the GPU, and a fetch block shows the text or stops the loop. An application that has
to choose on the CPU writes its choice and runs the graph again, so the round trip is visible
in its own code.

#### Errors in kernels

User decision (2026-12-18). A kernel reports an error as other Julia code does: `error(...)`,
`throw`, a failed check, push! into a full array.

```julia
function app_step!(x, dt)
    i = KI.get_global_id().x
    isfinite(x[i]) || error("the simulation broke")
    x[i] += dt
end
# wait(g): KernelError in solver/app_step! (app.jl:3), element 4711: the simulation broke
```

1. Every graph has one error record on the device. Each place of a kernel that can throw
   gets a number when the kernel is compiled, and the graph keeps a table from that number
   to node, source line and message. GPUCompiler makes this table already (ExceptionSite),
   and Metal.jl reports with it.
2. An invocation that fails writes its number and its index into the record with one
   compare-and-swap, if the record is still empty, and ends. Without an error a kernel pays
   nothing.
3. Core reads the record when a submission of the graph is done. Then rule 4 of the fetch
   blocks holds: nothing more of the graph is submitted, no further block is called, and the
   next run!(g), wait(g) or fetch throws a KernelError with node, source line, message and
   index. KernelError is a provisional name.
   The error is thrown once. A run!(g) that throws it submits nothing. Afterwards the graph
   runs again, with the arrays as the failed run left them, for example after the
   application made a full list larger. If the cause is still there, the next run fails in
   the same way. Metal.jl and today's Mantle do the same: they clear the record when they
   throw.
4. Other invocations and the nodes that are already submitted still run, and the arrays
   hold what they wrote.
5. Only the first error of a graph is kept. If several invocations fail, which one is first
   is not specified.
6. Other graphs of the device are not affected.
7. The message is the constant text of the call. Values that the kernel computed are not
   part of it in the first version.
8. Indexing checks bounds by default, as Julia's arrays, Metal.jl and CUDA.jl do. `@inbounds`,
   or `@kernel inbounds=true` for a whole kernel, removes the check. A failed check is an
   error like any other.
9. A repeat! loop on the GPU stops at the trip after an error, because its test also reads
   the record. Nodes behind the loop in the same submission still run (rule 4).

Today (both GPUs of §9, VideoEdit/experiments/missing-points): `error("list full")` in a
kernel makes the wait throw a LavaError that names the device only, from one flag for the
whole device. Lava's device array checks no bounds: a write through a view of 1000
elements, launched over 1024, writes 1024 elements of the parent and reports nothing.

Costs on 2026-12-18 with today's Mantle (VideoEdit/experiments/missing-points/bounds.jl).
Bounds checks written by hand for every access, 2^24 Float32 elements, kernels that are
limited by memory:

| | checks per element | RX 7900 XTX | RTX 4000 Ada |
|---|---|---|---|
| saxpy | 3 | +1 to +3 % | +1 to +2 % |
| gather, `y[j] = x[index[j]]` | 3 | 0 % | 0 % |
| 5-point stencil with clamped neighbours | 6 | +16 to +18 % | 0 to +2 % |

The test of a repeat! loop that reads one more cell costs 0.15 us per trip on both GPUs
(2000 trips of one small launch: 9.1 against 9.4 ms and 33.6 against 33.9 ms). On Mantle's
WebGPU device a run with its wait takes 1.64 ms at best, and the same with 16 bytes read
back, so copying the record with every submission costs nothing next to the round trip to
the page. Not measured: kernels with much arithmetic per element, Metal.

### 16.4 One command DAG and complete alias frontiers

Each emitted command, including within a head, change prefix, build preparation or
closed recipe, has identity, declared effects and explicit predecessors. A builder
does not reconstruct order from a barrier or drop an edge merely because it points
outside its local native recording; core represents that edge as a segment wait.

Maintain maximal writer/reader frontiers per proven byte span/subresource and
descriptor epoch, retaining the union needed by both conditional outcomes. Unknown
uses fall back to the root. A linear chain therefore retains a frontier, not O(N²)
historical conflicts. Canonical root ownership is unchanged. Composite AnyWrite
reservations remain conservative where membership is dynamic, with cost reported.

For alias reuse, every maximal old user must precede every minimal new user, or
an equivalent join/entry. Interval position in a topological list is insufficient:
two independent readers can finish in either order. sharing! adds those edges and
revalidates queue waits/scheduling. Every command rewrite/split subsequently rebuilds
affected hazards, costs, lifetimes and summaries before recording.

### 16.5 Derived acceleration versions

Core models geometry writes as versions and inserts a matching build/refit before
the first dependent AS read in a graph, including a write and trace in one segment.
A fixed recorded build can execute every replay without host rediscovery. Native
representation-only builds may execute in a disabled region only if logical query
results are preserved and the count/activity/topology constraints remain valid;
otherwise choose an eligible kernel/native region construction before recording.

External writes publish transitive BLAS/TLAS dirty versions per accepted segment.
Only an accepted build consuming that version removes it. A build elsewhere in the
graph, a later geometry write or a future unsubmitted build cannot justify clearing
it. Failed host/preparation stages therefore retain the updates needed by another
graph. Member/backreference snapshots and accepted tokens use the existing ordered
locks and retirement rules; no per-backend dirty/version owner is added.

#### Acceleration storage, growth and maintenance

Logical BLAS/TLAS lifetime, source-array backing, native AS bytes and operation
workspace are different resources under one core allocator/retirement policy.
Retain geometry/transform inputs for future builds/refits and shader reads; a
native build having copied some inputs does not revoke logical resource holds.
Native generations additionally retain the exact child BLAS objects, instance mapping
and descriptors they may traverse. Logical removal
alone cannot release a child still named by an old native TLAS/recording.

| Change | Required action |
|---|---|
| Vertex/AABB coordinates or instance transforms change | Update/refit only if creation flags, topology/activity, source/destination size and native rules permit; otherwise Build. |
| Primitive/geometry/instance counts, index topology, geometry kinds or deleted membership change | Revalidate the exact native build signature; use Build unless update legality is proved. Backing spare alone never authorizes Update. |
| Logical instance count changes within a prequalified padded bound | Update can reuse builtcount only under the existing active/mask-zero/valid-geometry rules; otherwise Build. A zero logical count still has a valid native construction or skips traversal safely. |
| Host input storage grows or a BLAS native address/object changes | Refresh prepared descriptors/instance records and invalidate every parent native TLAS that embeds the old child. Propagate transitively; bounds unchanged is insufficient. |
| Required native bytes exceed the current destination | Acquire a replacement from core before publication, build/copy by a legal native operation, then publish its generation/dependencies. Preserve logical handles/ranges. |
| Logical shrink/deletion | Rebuild when needed, but retain usable capacity by default. No automatic shrink/compaction every frame. Removed members survive through old generation leases/uses. |

Counts/capacities bound inputs and prepared native records; AS storage size is
queried from the full geometry/layout/count-bound/build-flags signature. It is not
sizeof(input) or a linear guess from instance count. Native facts include storage
bytes/alignment/backing class, separate build/update scratch bytes/alignment and
legal update/copy/compaction modes. Core caches requirements by that complete
signature. One common bounded growth policy can reserve count headroom to amortize
reallocation; its padding must remain native-legal and its byte cost is budgeted.
Do not equate array growth/reserve with reallocating an opaque AS by memcpy.

An eligible in-place update/build waits on every old reader/writer of that native
storage. Under the normal queue/resource dependency graph it needs no device-wide
idle or host wait under locks. An eligible out-of-place build may overlap old
readers when the shared budget/scheduler selects that construction. Preclaim
allocation/preparation failure preserves the old usable generation and dirty
versions. An accepted maintenance/build prefix publishes tokens/holds even if a
later phase fails. Only the matching accepted build consumes its covered
versions; ambiguous native failures use existing quarantine rules. Publish no new
address/member snapshot without its readiness token. A parent may keep using its
old child generation until an ordered parent replacement is ready; never retarget
its embedded reference in flight. Idle recordings holding an old generation must
be invalidated/rebound before that generation's hold is dropped.

Build/refit scratch is operation workspace, not permanently reserved per BLAS or
TLAS. A structure stores requirements; core places scratch from the
same run arena as other workspace. Alias it only after all
build/update users finish; simultaneous builds need disjoint live workspace or
explicit serialization. Use update-scratch requirements for an Update, build
requirements for Build, and a proven maximum when one prepared slot serves both.
Do not retain max(build,update) for every long-lived scene object by default.

Buffer/heap-backed and opaque native AS objects are separate native allocation
facts, not separate memory policies. Buffer-backed AS uses compatible committed
storage; an array's sparse virtual reserve is not automatically legal AS backing.
For opaque/heap-native allocation, core admits/account budgets before creation and
retains/retire its native allocation ticket. Report known sizes and unknown driver
overhead separately; do not double-count a heap/region and its placed object.
Native wrappers create/bind/destroy supplied objects but own no allocator/cache/
eviction strategy. Residency registrations leave at retirement, not through an
uncollectable strong-reference/finalizer cycle.

compact!(as) is explicit scheduled maintenance of the same logical BLAS/TLAS.
It does not change geometry counts, instance IDs, capacity promises or bindings'
semantics. Core chooses a qualified native compact-copy or equivalent smaller
rebuild; an already tight representation may remain unchanged. A native size-result
query, if needed, is tracked work followed by a visible metadata/host checkpoint
outside locks; it is never submitted during pure compile/requirements/recording.
Charge old plus destination bytes, workspace and unreclaimed generations at peak.
Do not free the source first to make a compaction fit. Preserve old storage on
preparation failure. Publish the replacement with a readiness token, repair parent
references/descriptors by the common version protocol, and retire the source after
all old users. A compacted destination is refittable only when its actual flags,
provenance and destination/scratch sizes satisfy native Update rules; otherwise a
later edit rebuilds/replaces it. Compaction is not promised to preserve cheap refit.
No native compact path may silently memcpy an opaque representation.

Pressure does not initiate compaction or a surprise size-download checkpoint.
Release bounded idle recording caches first. A reconstructible native AS
can be discarded only after active uses/leases end and idle plans are invalidated;
retain source/version metadata and rebuild before reuse. Native AS is not an array
HostCopy blob: eviction/restore uses reconstruction or an explicitly qualified
native serialization scheme. Report old/new overlap, scratch and pinned
children. An acceleration structure belongs to its graph like an
array: it goes when the last node or TLAS that uses it is deleted. That
retires native objects and residency after all tokens, not at host return.

Qualify the existing MWE-05 lifecycle profile with growth beyond a native bound,
in-bound deformation, topology rebuild, shrinking/deletion, one BLAS in two TLASes,
relocation/compaction while an old query is pending and failed replacement. MWE-03 supplies controlled accepted-prefix faults;
MWE-08/B5 supplies allocation/steady-state memory and frame cost. Check peak and
post-retirement bytes, not just final object count. This is one core policy for
Metal/Vulkan/software paths; native legality comes from the actual providers.
Native size/refit/compaction facts are grounded in the
[Vulkan AS contract](https://docs.vulkan.org/spec/latest/chapters/accelstructures.html)
and [Metal AS sizes](https://developer.apple.com/documentation/metal/mtlaccelerationstructuresizes).

### 16.6 Imported allocations and explicit device communication

Import validates native context/device/generation, byte bound and strides, retains
the allocation owner itself and canonicalizes payload aliases in a weak per-device root
registry. Stream readiness and later lease/completion edges are tracked. External
mutation/reallocation outside this handoff is a boundary violation; retaining only
a mutable vendor header does not protect its old allocation. Imported storage is
nonrelocatable/non-evictable, cannot grow beyond its bound, and is never pool-freed.

Canonical payload identity and logical header identity are separate. Independent
foreign arrays/views/reinterprets may cover the same allocation with different
shapes, offsets, strides or element types. They share payload byte hazards, holds,
physical ownership and restrictions, not a dimensions cell solely because the
allocation key matches. Ordinary Mantle views retain their logical parent state;
independent logical headers keep independent size metadata. Resize effects update
aliases of that logical root, not all headers that overlap the same bytes. External
vendor header dimensions are not silently patched. A new foreign import captures
its supplied header geometry, while sharing canonical byte hazards; use
input(g,a) of the existing MantleArray to share its GPU-written logical size across graphs. A lease
requiring exact host dimensions takes a coherent metadata/version checkpoint
outside locks and retains its matching storage lease; zero-copy payload is not a
zero-synchronization promise. Capacity is not a substitute for those dimensions.
An arbitrary external callback is conservatively read/write; a qualified closed
library recipe may state read-only effects. readonly aliases cannot be exposed
through an unchecked writable callback. Data uses key the canonical
allocation/byte span; metadata uses key the relevant header/epoch. One core
frontier/retirement engine handles both; there is no separate import scheduler.
Element/byte conversions and address spans use checked arithmetic and alignment;
never treat a capacity counted in one header's T as another header's capacity.
The captured native allocation/version must back every published view span. A
readonly or outstanding lease restriction belongs to the aliased payload owner;
a second imported header cannot bypass it.

Explicit asynchronous transport alone may name roots in different domains. Order
plan/root lock IDs by (device identity, local ID), and never acquire a second Graph
lock while holding these locks. Core transport owns source snapshot, retained
buffers, any host-cut bridge and destination publication. A peer path can avoid the
host copy; unsupported peers use the shared bridge with visible costs. No implicit
mixed-device arithmetic or universal zero-copy claim is introduced.

Communication recipes declare communicator participants, input/output/root ranges,
readiness/completion and collective sequence. Each rank must enqueue matching
participation; cancellation/failure becomes communicator failure, never a locally
successful token while peers wait forever. Native qualifications include launch
ordering and library deadlock restrictions; no unconditional nonblocking promise.
See [NCCL graph constraints](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html).

### 16.7 Conditional render reset and image subresources

Condition the whole clear+draw region. The active path resets and redraws, the
inactive path preserves the old image. A native region candidate or core conditional
clear-draw candidate implements this. The latter uses Keep loads, replacement color
writes, Always depth/write and the exact stencil/reset/sample/rectangle rules needed
for the selected attachment. Gate the clear and following draws by the same GPU
predicate. Eligibility must prove the clear conversion/format semantics match the
ordinary clear; unsupported combinations decline before record. Measure tile/bandwidth
cost instead of claiming all native pass-level work disappears.

Typed image views share root ownership and refine mip/layer/aspect ranges. Public
mip/layer/range indices are Julia one-based; sample lod=0 is a continuous level
offset relative to the view's base mip, not a Julia array index. Infer the aspect
from an unambiguous format rather than defaulting a depth image to ColorAspect.
Float32 retains the existing depth-only attachment convention (§8); RGBA color
volume examples must not silently construct a 3-D depth image. Window-sized Image
construction has the same explicit lifetime as fixed-size Image construction. Native
requirements validate formats, samples, storage reads/writes/atomics and feedback;
sampling/storage intrinsics belong in KI, not Mantle-to-each-compiler shims.
3-D/array/cube/mip paths, storage atomics and feedback have individual qualification
gates; existing 2-D sampling cannot close them. Unsupported raw semantics reject;
eligible high-level sampling can choose a core implementation with measured costs.

### 16.8 Indirect draws and modern launch requirements

DrawCommand is a typed semantic command, not user-authored native bytes. Core maps
counts, first index/vertex, signed base vertex and base instance into native wire
layouts and checks declared bounds. A GPU producer publishes live command count
through normal array size metadata. Validate/fuse command checks before native execution
where producer safety is not proved. Native multidraw and Metal ICB share those effects,
dependency, lifetime and counter semantics
([Metal GPU ICB encoding](https://developer.apple.com/documentation/metal/encoding-indirect-command-buffers-on-the-gpu)).

A command changes counts and offsets, never the pipeline or the resources. Streams in
which the GPU also picks the program (ExecutionSet, Vulkan's generated commands) are cut
(user decision, 2026-12-16): nothing uses them. Work with several possible programs is one
indirect dispatch or draw per program. One without work costs 0.3 us on the RX 7900 XTX and
0.6 to 1.3 us on the RTX 4000 Ada.

Reuse the vocabulary's (`Shaders`) matrix/tensor facts. Runtime requirements additionally describe cooperative/
cluster launch geometry/residency, dynamic shared memory, asynchronous descriptor
resources and device-launch/region legality. config/compile keys and effect inference
include these facts. No native API name implies availability and no arbitrary
workgroup split may invalidate cooperation. F34's native PTX/Vulkan evidence carries
forward; production integration remains a candidate/qualification gate.

### 16.9 Explicit stochastic state

RNG owns a core counter/seed resource. call!(target,rand!,rng,a) declares reads/
writes at that target. Replay and executed loop invocations
advance it; disabled work does not. Recompile preserves it; seed! schedules explicit
reset. Private tuning copies state without consuming user randomness. Promise exact
counter stream behavior only for the qualified algorithm/version/type; floating
distribution transforms may have their documented cross-device numerical tolerance.
Shared RNG instances order through their effects; independent streams are explicit.
A logical random-fill operation reserves its declared counter interval once,
indexed by logical elements rather than padded threads/queue scheduling. A zero
or disabled operation consumes no interval. Pure local/counter RNG values inside
user kernels remain ordinary values; existing Hikari sampling need not be replaced
by global atomic RNG state. Preserve its baseline numerical contract.

### 16.10 Qualification and scope

Every MR-01–24 resolution maps to an open ledger item and independent acceptance
case in plan-reconciliation.json. Required cases include slow parallel alias readers,
same-segment deformation/trace, failure before a pending build, nested GPU size
publication, candidate-domain growth, deadline-with-live-dependencies, conditional
shadow reset, imported-alias lifetime, ordinary Group broadcast/library composition,
RNG replay and actual FEM/particle/LLM programs. Existing consumer evidence remains
baseline evidence; this specification does not close replacement/native gates.


### 16.11 Representation and performance qualification

The architecture's Compile and runtime performance rule applies to declaration,
compilation, native encoding and replay, measured separately. Array rank/element
layout, device/compiler configuration and kernel callable/argument ABI justify
concrete specialization. Graph/node/resource identities, raw dynamic sizes, maximum
loop iterations and runtime binding indices do not. A selected kernel may use a
value-specialized variant only when its validity domain/cache bound and measured
benefit are explicit; misses have a correct generic implementation or trigger
ordinary supported compilation, never incorrect reuse.

Keep graph topology and region bodies in indexed runtime structures. RegionNode's
typed recipe/argument payload is not a tuple encoding its child graph. Core owns
the same traversal over typed payload tables for every device; a function barrier
may dispatch once to a concrete recipe/native encoder. Do not trade that boundary
for per-node Julia specialization on topology, giant union inference or Symbol/isa
switches. Any heterogeneous cold declaration container must stop before hot
argument packing, numerical loops or unchanged baked submission. Walked encodings
still use the single core typed command walk; no per-backend interpreter is allowed.

An unchanged baked run consumes already prepared immutable recordings/bindings
without visiting its internal command nodes. Boundary work can still scale with
modified inputs, written-root/inbox summaries, native submissions, host cuts,
present pieces or snapshot transfers. Measure those counts separately; this is
not an unconditional constant-time promise for a graph with growing external
outputs or submission boundaries. Avoid
unnecessary host allocation, scalar download, resource scan, inference, recording
or tuning on replay. Kernel/device code retains concrete layouts and no dynamic
host-language dispatch. Native handle refresh follows invalidation edges only.

MWE-08 and the batch benchmark record cold load/first compilation, warm graph
compilation/recording, method-instance/cache growth, plan/workspace/peak host bytes,
steady host submission and GPU completed time. Compare equivalent numerical work,
same precision/layout and enabled capabilities, with warmup and interleaved A/A
noise. Near-linear frontier storage on chains does not promise a linear general
DAG: report interval fragmentation, fanout and conservative composite edges too.
Use actual consumer latency/throughput to settle competing representations; a toy
microbenchmark alone cannot justify a runtime regression. Search shared caching,
typed function barriers, bounded variants and structured native regions before
accepting a compile/runtime tradeoff. If unavoidable, runtime performance wins.
The fixed catalog and batch schedule in recording-plan.md govern when to collect
this evidence; the eight specifications and this document are not runtime passes.


#### RT regression acceptance

F125 and F126 cannot close on expressibility/correctness alone. Compare against fetched
Mantle 3e9943f / Hikari 407f9b2 / Makie 42e6355fb (or a recorded newer matched
baseline), on the same actual device/compiler with identical completed work,
precision, sample counts and alpha/media semantics. An incorrect opaque shortcut
is never a filtered-render baseline. Source timing comments are not measurements.

The cheap path is a structural requirement before timing:
- Nothing result attributes occupy no result storage. Do not expand compact Hikari hit records into
  full surfaces. Candidate context/attribute packing must be eliminated when unused;
  inspect generated IR/native resource statistics rather than assume inlining.
- Preserve eligible opaque closest/occlusion complete-result native constructions
  under the shared selector. Selection/requirements analysis is compile-time work;
  no device-family tests or host callbacks per ray/replay.
- Stable scene versions reuse recordings. Type changes affect only relevant
  entry-point code/resources; keep current lobe/cut-set specialization and record
  method-instance/cache growth explicitly.

Use MWE-05 capability profiles and MWE-08 compile/resource measurements at their
existing batch boundaries, then actual Hikari/RayMakie B5 gates. Cover opaque
closest/occlusion, alpha camera/transparent shadow, procedural reports/attributes
and animated refits. Record cold/warm compile and cache footprint,
GPU registers/private stack/spills where exposed, TLAS/scratch bytes, host
allocation/submission work, steady-state latency and complete frame throughput.
Do not start a full suite after each edit or replace end-to-end gates with a toy
kernel score. Costs of newly requested features are reported separately; callers
using existing semantics must not pay unused generality costs.

Interleave warmed A/B runs with A/A noise controls, using the same inputs/seeds and
completed GPU work. A repeatable regression outside that measured noise blocks
closing the affected profile; investigate codegen/packing/selection and improve the
shared implementation. Do not hide it in an aggregate, lower quality, remove alpha
checks or restore a parallel backend renderer. If a tradeoff remains, record its
workload/device impact and alternatives; it is not a no-regression pass. Unavailable
hardware, unresolved measurements and new unqualified native paths remain open.
These are acceptance requirements, not proof that the target API has no overhead.

### 16.12 Consumer composition contracts

These boundaries complete the interface requirements for the existing F115–F122
gates; they do not claim implementation, measured performance or passing consumer
ports. Domain algorithms/data models stay in their libraries and use one common
Mantle operation/resource/control layer. api.md owns the entry signatures.

**Operator and sparse composition.** mul!/ldiv! of an operator type has a definition
with variants, or call! records the kernels its method launches, or a domain builder
emits them. submissions(g) shows a method that could not be recorded. A definition follows the same typed recipe,
return/effect/shape and shared-candidate protocol as core operations.

A supported sparse composite must state scalar/block shape, one-based logical
row/column convention, index width, duplicates/coalescing rule, symmetry/triangle
and diagonal interpretation, sortedness/pattern identity, live entry count and
root/view mapping. These are layout/semantic facts for shared algorithms and
candidate eligibility, not native-vendor API choices in consumer code. Existing
Julia/library composite types may hold MantleArrays; no second device-array family
or universal sparse format is required. Conversion is an explicit shared recipe
with real workspace/traffic cost. A native candidate requiring unavailable exact
host counts cannot silently read GPU lengths back to become eligible.

For AScanner's block COO, values/row/column arrays use the same logical triplet
count and block indexing convention. Compaction/conversion computes that count
once; one publishing invocation resizes all three after checked scatter, including
zero input. Every following consumer depends on all three payload/size writes.
It must not zip independently changing lengths or call an Integer-only host resize
on a GPU counter. Index-width overflow, invalid indices and insufficient output
capacity are checked before invalid memory access. Duplicate/symmetric operations
must match the declared mathematical operator, including not doubling diagonals.

Symbolic-analysis reuse depends on the declared pattern/shape version; numerical
factor/preconditioner reuse depends on value/configuration dependencies too. Shared
resource/derived-work ordering supplies those dependencies; each backend must not
invent its own cache/invalidation policy. A GPU-written changing pattern does not
become an exact host-known shape through a cached integer. Matrix-free operators
need no assembly/conversion merely to fit the graph interface.

**DNN allocation/escape map.** The source-level migration classifications are:

| Existing emitter role | Target ownership/lifetime |
|---|---|
| make for nonescaping intermediates, including zero-size outputs | MantleArray(target,...;scratch=true); unused/zero-byte scratch is legal and allocates no native payload. Do not preserve the old zero-size persistent-buffer workaround. |
| make for escaping output IDs, saved cross-run activations or session results | Persistent output/caller-supplied destination; preserve its identity and hold across plan replacement. |
| scratch and activationbuffer prepared representations | Explicit scratch with root/version-aware liveness across all consumers; a returned owner-graph handle/view remains legal. |
| Bound input/output resources | Reuse the exact supplied root/lifetime; do not promote/demote, copy or adapt to Group. Reject an actual scratch escape. |
| Declared views/tuple projections | Ordinary metadata aliases retaining the classified parent; a view does not turn scratch into persistence. |
| residentweights/imported arrays | Persistent existing allocation or explicit device import/copy. Inference may keep the source with readonly=true, also from a memory-mapped file; mutable training weights must remain writable persistent data. |
| MemoryBank key/value/history/sensory state | Persistent arrays of the model's graph, or inputs given per session, with GPU live bounds where applicable; never frame scratch. |
| Noise state | Explicit persistent qualified RNG resource, reset only by an explicit seed/reset operation. |

DNNKernels make/scratch/emitgraph!, activationprep activationbuffer and memory
MemoryBank/recordmemread are the concrete source seams. Constructor substitution
must follow these roles, not replace every old resource with persistent arrays or
infer lifetime by escape guessing at runtime. Keep exporter/model liveness hints
as semantic input, not a replacement allocator/hazard policy. Emission failure
cleans up resources/contributions owned by that emitter, never caller-bound roots.
The existing F116 module-composition/memory/native checks qualify the actual port.

**Simulation control and parameters.** PrintSim's Graph-only launch/recording
classification must support Group by dispatch; otherwise it can accidentally take
the immediate convergence-readback branch during construction. Each nested solver
loop resets its predicate/state at the specified enclosing invocation; CG and line
search are sibling regions where the algorithm says so, not a fabricated product
of their bounds. A parameter stored in GPURef is a per-run input only when all
consumers, including derived setup, support that dependency. Current FEM/coarse
data are timestep-dependent: a dt change requires affected setup recomputation/
rebuild or explicit rejection, preserving retained physical state as appropriate.
No generic scalar update can repair a stale factorization. CPU diagnostics use
fetch blocks, which show up as submission boundaries in submissions(g). Native versus expanded nested solvers require realistic compile bytes,
slot/workspace memory, stop/predicate overhead and completed-work measurements;
one native launch or one tiny loop does not establish a fast simulation path.

**Frames, picking and snapshots.** A window capture is an explicitly recorded
Array output in its presenting graph, after the final window writer and before
present; it copies that acquired generation while held. Array(win) does not wait
for an unsubmitted future frame. A requested run that cannot acquire/render/present
its frame before accepting the copy rejects that request. If the copy was already
accepted, preserve its token/staging and follow the ordinary prefix/failure contract;
its pixels describe the rendered image, not proof of scanout/presentation completion. An eligible native copy or shared
capture construction must satisfy surface usage/format requirements before
recording. No new backend output scheduler or consumer surface workaround exists.

A renderer captures its color/ID/depth outputs after their matching producers and
retains the frame's immutable extent, pixel scale, format and plot-ID map alongside
the requested results. Cache rebuild/rebind cannot attach a new plot map to old
pixels. Subsequent frame writes follow snapshot reads. Frame-owned outputs and
frozen metadata must remain held until capture finishes; arbitrary external
writes are not an atomic multi-array snapshot promise. Image snapshot axes use
Julia source order and the same coordinate convention as device image access;
native pitch/channel/format conversions belong to the common copy/layout protocol.
The Makie adapter owns its documented CPU layout conversion once. A picking ROI
uses a source view/region copy or a small device extraction kernel into an ordinary
array, followed by the same recorded Array output; it does not require full-frame
readback or a new Mantle picking API. Qualify actual WSI resize/retirement separately
from headless color/ID agreement.

**LLM cache layout.** Bonsai's current kv_page rounds contiguous capacity; that is
the initial contiguous decode/prefill gate, not evidence of paged attention. A
logical paged cache belongs to the LLM library: ordinary device arrays hold cache
pages, block tables, positions and quantization scales, and its target-aware
builder/qualified attention definition declares those resources. Logical paging
does not require sparse hardware residency. Native attention candidates must
support that layout/precision or decline to the common kernel candidate. Explicit
page-table/scale version ordering and page leases prevent reuse while any old
reader can access the page; aliases follow the same root/span hazards. GPU-selected
membership must be covered conservatively by the declared resource set. Record
any lost concurrency from coarse root spans, page traffic and per-token overhead;
packed contiguous fixtures cannot close the shuffled-page/continuous-batching
profile. No Mantle-wide KV-cache class or per-backend cache manager is introduced.

**External AD and saved state.** Differentiate numerical definitions or an external
AD library's model before emitting forward/backward operation builders. No promise
is made that differentiating run!, mutable node bookkeeping, native handles or a
ReadbackFuture differentiates the GPU program. A library's ordinary-function rules
can emit qualified operation recipes through the same target-aware boundary.
Forward activations needed by backward in the same run may be explicit scratch;
values crossing runs/graphs must be persistent or copied into persistent storage.
Effects/holds preserve the saved version until its backward reader; an optimizer
or another forward pass must not overwrite it early. Gradient arrays, optimizer
state and RNG use the normal resource/version model, with no backend AD policy.
The training gate needs an actual external AD integration and independent gradient
reference; handwritten backward kernels or inference/optimizer-only runs alone
are insufficient evidence. This is an extension boundary, not a new public AD API.
