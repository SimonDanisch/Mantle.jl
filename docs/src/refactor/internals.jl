# Design sketch; not executable runtime code.
# api.md owns signatures; execution-contracts.md owns full failure/lifetime rules.
# Helpers below denote single core algorithms, not backend policy hooks.

abstract type Device <: KA.Backend end
abstract type Resource end
abstract type Node end

struct MantleArray{T,N,D<:Device} <: AbstractGPUArray{T,N}
    graph::Graph{D}                   # the owner; its node uses decide when the array is freed
    state::ArrayState
    view::Union{Nothing,ArrayView{N}}
end
struct ArrayView{N}
    offset::Int                       # byte offset from canonical allocation root
    dims::NTuple{N,Int}
    strides::NTuple{N,Int}             # byte strides; native element strides convert explicitly
end

# ArrayState/storage/resize are in resizing-and-raytracing.jl.
# Data hazards/ownership use the canonical allocation root; logical-size metadata
# uses its own header identity/epoch. Independent imported headers may share data
# without sharing dimensions. Ordinary Mantle aliases retain their logical parent.
# One frontier algorithm handles both data-byte and metadata uses.
# Persistent, scratch and imported are runtime storage/lifetime facts.
# Typed payloads preserve recipe/argument ABI, not graph topology or resource IDs.
# One indexed core walk uses typed function barriers; baked replay walks no nodes.
struct RegionNode{F,A,O} <: Node
    recipe::F
    args::A
    outputs::O                        # stable public roots, not replacement temporaries
    origin::Origin
end

struct LoopNode{B,C} <: Node
    body::B                           # RegionId/indexed region, NOT a tuple type of child nodes
    maximum::Int
    count::C
end
struct Bound{R,E}
    resource::R
    epoch::E                          # descriptor slots belonging to one use epoch
end

# ---------------------------------------------------------------------------
# 1. Explicit targets and atomic declaration
# ---------------------------------------------------------------------------

KA.get_backend(a::MantleArray) = a.graph.device
checkowner(g, args...) = foreach(r -> belongs(g, r) || throw(NeedsInput(g, r)), discoveredresources(args))
# Includes callable/keyword resources. An array of another graph, device or vendor is
# used through input(g, x).
# adapt(g, x) moves the arrays inside x into g.

function declare!(target, declaration)
    graph = graphof(target)
    declaring(graph) do
        snapshot = declarationsnapshot(target, declaration)
        # Include all generated metadata prepares, callable captures and child uses.
        # Reject freed/lent/foreign roots, illegal controls, readonly writes and
        # lifetime escape BEFORE publishing any node or changing holds.
        expansion = validateexpand(snapshot)
        reservation = reservepublication(expansion)
        publishdeclaration!(graph, target, expansion, reservation)
    end
end
# A failure before publish leaves nodes/holds unchanged. Allocation failure during
# publication cannot leave half a kernel+prepare pair: publication is reserved first.
# Internal prepares/copies/builds are region children, not forbidden user node kinds.

# What a package can define for a function. Without a definition call! records the function;
# mul! is then the one of GPUArrays, with its kernels.
operation(f, args...; kw...) = nothing
LinearAlgebra.mul!(C::MantleArray, A::MantleArray, B::MantleArray) = throw(NeedsGraph(mul!))

function call!(target::Union{Graph,Group}, f, args...; writes = nothing, kw...)
    op = operation(f, args...; kw...)
    op === nothing || return addnode!(target, op)          # returns the operation's output
    recorded = record(target, f, args; kw...)              # runs f once on tagged arrays
    recorded isa NotRecordable || return recorded          # its launches became nodes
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

# Recording: the arrays carry the recording device only inside this function.
function record(target, f, args; kw...)
    recorder = Recorder(target)                            # collects nodes, not yet published
    result = f(map(a -> tag(a, recorder), args)...; kw...) # KernelInterface launches add nodes
    stopped(recorder) && return NotRecordable()            # f read a GPU value or left Julia
    publish!(target, recorder)
    untag(result)                                          # a graph array, or a future
end
# f may call mul! or sort! inside. Those find the same launcher by dispatch:
LinearAlgebra.mul!(C::Recorded, A::Recorded, B::Recorded) =
    addnode!(recorder(C), operation(mul!, untag(C), untag(A), untag(B)))

# Sizes: f(args...) over sizes, array entries and Ints. Rules: execution-contracts.md §16.1.
struct GPUInt <: Integer
    f::Any
    args::Tuple
end
struct SizeOf                                              # dimension d of an array
    state::ArrayState
    d::Int
    version::UInt64                                        # changes and runs submitted so far
end
Base.size(a::MantleArray{T,N}) where {T,N} =
    ntuple(d -> GPUInt(identity, (SizeOf(a.state, d, version(a)),)), N)
Base.length(a::MantleArray) = prod(size(a))
Base.cld(n::GPUInt, m::Integer) = GPUInt(cld, (n, m))      # the same for + - * div fld rem min max

# The CPU reads it only here. readsize returns at once if the CPU set the size, and waits for
# the run that wrote it otherwise. While call! records, it notes the dependency, or stops the
# recorder if a kernel writes the size.
value(x::Int) = x
value(s::SizeOf) = readsize(s)
value(n::GPUInt) = n.f(map(value, n.args)...)::Int
Base.Int(n::GPUInt) = value(n)
Base.:(==)(n::GPUInt, m::Integer) = value(n) == m          # the same for < <= hash print

# A node reads the size of its turn, not of SizeOf.version. The prepare step calculates each
# number once and writes it into the argument slot or the launch command.
prepared(s::SizeOf) = descriptor(s.state).dims[s.d]        # runs on the GPU
prepared(n::GPUInt) = n.f(map(prepared, n.args)...)
prepared(x::Int) = x
# A launch on an untagged array, a scalar read and a vendor call stop the recorder; the
# collected nodes are dropped, so nothing half recorded stays in the graph.

# OutsideSubmit: baking ends the submission before it and starts a new one after it.
# A core task waits for the arrays f reads, calls f with the device's own array types
# (withview) and then lets the next submission go. All arrays count as read and written
# unless writes = (...) names the written ones.

# Baking: each operation node becomes the launches of one variant.
function rewrite_operations(nodes, dev)
    flatmap(nodes) do node
        node isa Operation || return (node,)
        launches(choose(dev, node), node, scratch(dev))
    end
end

# Broadcast is an operation like any other.
struct Broadcasting{D,B} <: Operation
    dst::D; bc::B
end
operation(::typeof(copyto!), dst::MantleArray, bc::Broadcast.Broadcasted) = Broadcasting(dst, bc)
# Dotted syntax on MantleArrays outside call! throws NeedsGraph, like mul!.
# The known broadcast!(f,dst,args...) frontend shares this implementation too.
# A library helper emits call!(target,f,args...) and raw dispatch! explicitly.

# Results on the CPU. The values decide the region: the innermost Group among them.
# Futures, iteration(group) and GPURefs are GraphValues.
function Base.fetch(f, values::GraphValue...)
    any(isfuture, values) || throw(ArgumentError("fetch needs a result of the GPU; write CPU data with a[:] = data before run!"))
    target = innermost(map(groupof, values))
    addnode!(target, HostBlock(f, values, Flag(target)))   # returns the Flag
end
# Only when! and repeat! have methods for a Flag, so a result cannot go back to a kernel.

Base.Array(a::MantleArray) = hostsnapshot(a)               # blocking read, never runs the graph
call!(target::Union{Graph,Group}, ::Type{Array}, a::MantleArray) =
    snapshotrecipe!(target, a)
# Both use one copy/hold/visibility recipe. The recorded form returns a ReadbackFuture.
# Every run copies there; fetch(future) returns the last submitted run's snapshot.
# No Readback(array) and no Readback(future).

# ---------------------------------------------------------------------------
# 2. Compile: structured regions -> one explicit command DAG
# ---------------------------------------------------------------------------

function compile(g::Graph)
    s = snapshotspecification(g)
    materialize_regions!(s)            # retained operation recipes; select now
    normalizecontrols!(s)             # nested loops/conditions still present
    formpasses!(s)
    choose_region_encodings!(s)        # core selects native/capacity/expanded construction
    lower_command_recipes!(s)          # EVERY internal command has identity and edges
    ensurebuilds!(s)                   # geometry version -> build -> AS read
    prepare_metadata!(s)               # inferred resize! writes -> subsequent descriptors
    dependencies!(s)
    costs!(s)
    schedule!(s)                      # order by the graph's policy; kind/family and logical lane
    hostcuts!(s)
    presentspan!(s)
    revalidate_command_dag!(s)         # inserted/split/moved commands participate
    liveness!(s)
    renderstores!(s)
    place!(s)
    sharing!(s)
    revalidate_schedule!(s)
    barriers!(s)
    submissions!(s)
    summary!(s)
    bindings!(s)
    Plan(s)
end

# Capability facts select a native loop/conditional region before fallback expansion.
# Portable bounded expansion resets the stop latch per enclosing invocation,
# gives iterations distinct argument/control slots, and connects every body tail
# before its next head. Internal PrepareNodes share the enclosing predicate.
# Native regions have the same externally visible effects/control contract.
function expand_bounded_loop!(sink, loop::LoopNode)
    control = startcontrol!(sink, loop)
    previous = exits(control)
    for i in 1:loop.maximum
        head = emit_loop_head!(sink, control, i, loop.count; after=previous)
        body = materializeiteration!(sink, loop.body, control, i; after=exits(head))
        previous = exits(body)         # all tails, including metadata/library work
    end
    finishcontrol!(sink, control; after=previous)
end

# A false control skips logical writes and RNG advancement. A native AS build
# may run unconditionally only when core proves representation-only equivalence
# and native legality; software build kernels can use ordinary predication.
# Conditional render clear lowering is a shared operation recipe (§16).

function dependencies!(s)
    frontier = AccessFrontiers()
    for command in commands(s)
        uses = mergeduses(command)     # include captures, aliases, metadata and slot epochs
        before = snapshot(frontier, uses)
        predecessors = conflictingfrontier(before, uses)
        # Check all uses first; aliases and AnyWrite cannot create self edges.
        addedges!(s.dag, predecessors, command)
        after = advancefrontier(before, command, uses)
        mergefrontier!(frontier, conditional(command) ? unionpaths(before, after) : after)
    end
    validateacyclic!(s.dag)
end
# Read depends on prior writers; write depends on writers and outstanding readers.
# Conditional union retains effects needed on either path. Unordered atomic groups
# still conflict with ordinary accesses. Proven spans split interval frontiers;
# unknown spans use the root. A linear chain does not retain all historical uses.
# The same hazard algebra supplies barriers and external-use conflict summaries.

function sharing!(s)
    for (old, new) in aliasedlifetimes(s.placement)
        prior = maximalusers(s.dag, old)
        following = minimalusers(s.dag, new)
        addfrontierorder!(s.dag, prior, following)
    end
end
# addfrontierorder! adds all required pairs or a join/entry equivalent.
# A single last index in a topological list is NOT a completion frontier.
# Reuse remains legal when an earlier-listed reader is slow on a different queue.

function ensurebuilds!(s)
    versions = geometryversions(s)
    for access in ordered_as_accesses(s)
        required = requiredgeometry(access, versions)
        coveredbyacceptedbuild(access, required) ||
            insertderivedbuild!(s, access, required)
    end
end
# Fixed graph writes compile to explicit write -> build/refit -> query edges.
# Dynamic members retain conservative membership dependencies. Native commands are
# frozen from prepared snapshots. Graph edits/member changes invalidate relevant
# recipes/recordings, not a second per-backend dirty-state algorithm.

function costs!(s)
    for command in commands(s)
        command.estimate = estimatewithprovenance(s.device, command)
        enforcevalidatedconstraints!(command)
        # Estimates guide scheduling/eligible partitions, never prove device loss.
        partition_if_legal!(s, command)
    end
end

# ---------------------------------------------------------------------------
# 3. Recording and native boundary
# ---------------------------------------------------------------------------

function record!(pl::Plan)
    for segment in segments(pl)
        builder = Builder(pl.device, segment.kind)
        for command in commands(segment)
            emit!(builder, command, Deps(predecessors(command), barrier(command)))
        end
        installrecording!(segment, finish(builder))
    end
end
# Builder receives immutable command descriptors and stable command IDs.
# A multi-command head/prefix/build recipe already exists in the core DAG.
# Native DAG emitters translate predecessor IDs; linear APIs encode the derived
# barriers. Missing an internal edge is an error, not permission to infer order.
# Inter-segment predecessors are represented by segment waits, never dropped.

function emitdispatch!(b::CudaBuilder, node, cmd::CompiledDispatch, deps)
    predecessors = local_native_predecessors(b, deps)
    handle = cuGraphAddKernelNode(b.graph, predecessors, kernelparams(cmd))
    register_native_command!(b, cmd.id, handle)
end
function emitdispatch!(b::VulkanBuilder, node, cmd::CompiledDispatch, deps)
    emitbarrier!(b, deps.barrier)
    bindcompiled!(b, cmd)
    emitlaunch!(b, cmd.extents)
end

# record! may acquire prepared native/host command objects, but no device memory,
# compile, upload, submit, pressure or live ArrayState/membership read.
# Library native recording consumes a closed eligible recipe and frozen bindings.

# ---------------------------------------------------------------------------
# 4. Submission, accepted prefixes, and coherent reads
# ---------------------------------------------------------------------------

function submit!(channel, parts, waits, signals, publication)
    packet = preparesubmit(channel, parts, waits, signals)   # fallible preclaim
    st = channelstate(channel)
    lock(st.lock) do
        checkhealthy(st.domain)
        token = Token(channel, nexttoken!(st))
        try
            submitnative!(channel, token.value, packet)
            publishaccepted!(publication, token)             # reserved/no allocation
        catch err
            poison!(st.domain, err)
            quarantine!(st.domain, packet, token)
            rethrow()
        end
        token
    end
end
# Enclosing ordered plan/root locks remain held through accepted publication.
# An enqueue exception after claim has ambiguous acceptance: no rollback/recycle.
# Prepared-but-unused objects clean up; accepted objects retire by actual tokens.

function pendreaders_locked!(written, version, publication)
    for root in written, reader in transitive_readers(root)
        penddirtyversion!(reader, root, version, publication)
    end
end
function publishbuild_locked!(structure, buildversion, token)
    acceptbuildversion!(structure, buildversion, token)
    consumeonlycoveredversions!(structure, buildversion)
end
# Never suppress dirtiness merely because builtby(plan) contains the structure.
# A write after that build, or before an unsubmitted later build, remains dirty.

function run!(g::Graph, inputs::Pair{<:MantleArray}...)
    cut = currentsequence(g.dev)      # changes made later wait for the next run
    outcome = lockgraph(g) do
        checklive(g)
        throwerror!(g)                # a kernel or fetch block of an earlier run failed: throw once, clear
        freeunused!(g)                # arrays whose last node was deleted since the last run
        bindinputs!(g, inputs)        # checked against overlap, type, size; held until the run is done
        retrycompletedpresent!(g) && return Submitted()
        applywindows!(g)
        planinvalid(g) && replaceplan!(g)
        updatepieces!(g)
        runplan!(g.plan, cut)
    end
    # After submitting and outside the lock, so the caller takes its next state after the wait.
    waituntil(() -> unfinishedruns(g) <= g.ahead)
    outcome
end
# Every part of a split run applies changes up to cut only. A run is unfinished until its
# last submission and its last fetch block are done. The wait lets other tasks run.
# runplan! is core's prepare/lock/validate/claim/accept/publish stage loop.
# It preserves earlier accepted stages on failure. Retry waits release complete
# lock sets; WaitFor releases graph/arena holds before waiting/restarting stage 1.
# Run roots wait on the graph's previous-run snapshot across all lanes.
# Presentation happens only after all stages accepted and outside record locks.

function replaceplan!(g)
    new = compile(g)
    record!(new)
    registervalidated!(new)
    old = g.plan
    inheritlastrun!(new, old)
    rebindoutputs!(g, new)             # outputs keep their ID; old-plan retirement cannot cancel them
    g.plan = new
    retireoldplan!(old, new)
end
# If compile/record/register fails, discard only the unaccepted NEW plan and
# leave g marked for retry. Persistent output arrays and RNG state never reset.

# Public: everything run! does before it submits. Any task; submits nothing.
function compile!(g::Graph)
    lockgraph(g) do
        checklive(g)
        planinvalid(g) && replaceplan!(g)
        updatepieces!(g)
    end
    g
end

# A kernel error: the failing invocation claims the graph's record and returns.
#     claim!(record, site, index)    # one compare-and-swap; site numbers a throw site
# Core reads the record when a submission of the graph is done:
function finished!(g::Graph, submission)
    site, index = errorrecord(g)
    site == 0 || fail!(g, KernelError(g.plan.throwsites[site], index))   # node, line, message
end
# fail!(g, err) also takes errors of fetch blocks. After it nothing of g is submitted.

function waitfor(t::Token; timeout=Inf)
    checkhealthy(t.state.domain)
    waitfor(t.channel, t.value, timeout) || throw(WaitTimeout(t, timeout))
    t
end
# Native wait errors still propagate DeviceLost. Deadline expiry leaves all tokens/
# holds valid and pending; it does NOT poison a healthy domain.
# Native driver waits are GC-safe, outside plan/root/channel/pool/window locks.

# Host read:
#  - capture pending/applied dimensions, view mapping, versions and writer tokens
#    under ordered naming-plan/root locks; allocate outside locks;
#  - apply changes/copy payload+device metadata in one ordered submission;
#  - wait outside locks, invalidate host mapping, use captured shape;
#  - direct unified memcpy revalidates an idle snapshot and excludes new writers.
# Readback futures use recorded snapshot nodes and do not submit at fetch.
# The Graph keeps the output descriptor and no history; callers own fetched results.
# Detailed retirement, capacity-retry and HostCopyJob protocols remain in §§1/12.

# ---------------------------------------------------------------------------
# 5. Ownership, pool, and queues
# ---------------------------------------------------------------------------

# A graph owns its arrays. What keeps an array's memory: nodes that use it (also nodes of
# other graphs, through an input), composites, vendor leases and submitted futures/runs.
# There is no creator hold and no array finalizer. An array without a node so far is kept by
# its graph. Zero holds cannot resurrect. Data+Cell+descriptors retire against every last use.
# free!(g) and the graph's finalizer delete all nodes. free!(g) first stops the core task that
# submits the parts of a split run, then waits for submitted parts and their fetch blocks.
# That task holds g, so the finalizer runs only after the last run.
# Scratch metadata points only into its live plan/run; exports reject before mutation.
# Imports hold the allocation owner and drop that hold, never rawfree foreign bytes.

# One acquire! pressure path, in order:
# drop idle native caches -> unmap idle scratch -> trim empty blocks -> wait retirements ->
# reclaim vendor pools -> bounded pageable eviction -> OutOfDeviceMemory.
# Eviction order: needed again last (node order inside a graph, queued runs between graphs),
# then lower priority, then least recently used; data with a host source first among equals.
# Direct restore retains §12/F74's debug-first/no-speculative-staging rule.
# QueueMapping and host VMM are separate facts; initially committed CUDA/HIP arenas.

# Queue mapping:
# schedule! assigns family/kind + logical lane, run maps lanes to native endpoints.
# Endpoint aliases share ChannelState lock/timeline/counter/failure domain.
# Arenas are keyed by priority: equal priorities share one and take turns, others never share.
# While a higher priority exists, lower compute lanes use the compute-only family and short
# submissions, at most two queued (execution-contracts §3). One graph stays serial.
# Proven disjoint spans may avoid data conflicts while metadata uses still order.

# Lock order:
# graph -> arena holds -> window -> plans -> root resources -> ChannelState.
# Plan/root IDs use (device identity, local ID) when explicit transport spans devices.
# Pool/cache/table locks are leaves. No callback/compile/pressure/GPU wait under
# plan/root/channel locks. Finalizers enqueue idempotent releases only.
# Explicit foreign stream leases never hold a Mantle lock across vendor code.

# api.md §4 is the native vocabulary; execution-contracts defines its extensions.
# A backend never walks a Mantle plan, decides lifetimes, or chooses a fallback.
