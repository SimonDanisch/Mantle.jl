"""
Mantle's WebGPU backend. The GPU is a WebGPU device in a web page (a Bonito
session: an Electron window, or any browser tab); this module decides everything
and the page's executor (`executor.js`) only carries it out.

Memory is a few storage buffers per device, the heaps, each one binding of at most
the device's storage binding size: an array is a byte range of one of them, and a
kernel reaches it through `Lava.HeapPtr`, a heap and an offset (Lava's WebGPU
target). Kernels are compiled by Lava with `TargetFeatures(webgpu = true)`, printed
as WGSL for the device's number of heaps (`Lava.spirv_to_wgsl`) and compiled by the
page.

An extension because Bonito is optional. Every method is written `Mantle.x`/`KI.x`:
a missed qualifier silently defines a new function in this module.
"""
module MantleWebGPUExt

import Adapt
import Bonito
using Bonito: @js_str
import GPUArrays
import KernelAbstractions as KA
import KernelInterface as KI
import Lava
import LinearAlgebra
import Mantle
import Shaders
using Mantle: WebGPUAPI
using Base.ScopedValues: ScopedValue, with

const WEBGPU_EXECUTOR = Bonito.Asset(joinpath(@__DIR__, "executor.js");
                                    name="mantle-webgpu-executor", es6module=true)

# Serve this standalone module by content. A proxy may still retain bytes for
# an older bundle registered under the same file key.
Base.include_dependency(joinpath(@__DIR__, "executor.js"))
webgpu_executor_asset() = Bonito.BinaryAsset(read(joinpath(@__DIR__, "executor.js")), "text/javascript")

executor_import(::Nothing) = js"$(WEBGPU_EXECUTOR)"
executor_import(url::AbstractString) = js"import($(url))"

# The executor's binding window for one dispatch's arguments (`ARGS_WINDOW` there).
const ARGS_WINDOW = 4096
# The argument buffer: the argument blocks of one submission, each at a multiple of
# `HEAP_ALIGN` with a whole window after it.
const ARGBUFFER = 1 << 20
# Heap ranges start at this alignment (WebGPU's minStorageBufferOffsetAlignment).
const HEAP_ALIGN = 256
# The most bytes one upload message carries (a multiple of 4, so chunks stay whole words).
const UPLOAD_CHUNK = 64 << 20

# ── heap ──────────────────────────────────────────────────────────────────────

"""First-fit allocator of `HEAP_ALIGN`-aligned byte ranges of one heap."""
mutable struct HeapAllocator
    free::Vector{UnitRange{Int}}
    size::Int
    # The end of the highest range handed out: the bytes of the heap in use.
    peak::Int
end
# The first `HEAP_ALIGN` bytes of every heap are the device's: words 0 and 1 of heap
# 0 are the exception word a kernel that throws raises and the sink its later writes
# go to (Lava's `WEBGPU_EXCEPTION_WORD`, `WEBGPU_SINK_WORD`), and no array starts at
# offset 0, so no heap pointer is the null address.
HeapAllocator(size::Integer) = HeapAllocator([HEAP_ALIGN:Int(size) - 1], Int(size), HEAP_ALIGN)

heapbytes(n::Integer) = cld(max(Int(n), 1), HEAP_ALIGN) * HEAP_ALIGN

freebytes(h::HeapAllocator) = sum(length, h.free; init = 0)

"""The offset of a free range of `n` bytes, taken from the heap, or `nothing` if no range is that long."""
function allocate!(h::HeapAllocator, n::Integer)
    n = heapbytes(n)
    for (k, r) in enumerate(h.free)
        length(r) >= n || continue
        rest = first(r) + n:last(r)
        isempty(rest) ? deleteat!(h.free, k) : (h.free[k] = rest)
        h.peak = max(h.peak, first(r) + n)
        return first(r)
    end
    return nothing
end

"""No free range of the heap holds a request; core's pool reclaims and retries on it (`isoutofmemory`)."""
struct HeapExhausted <: Exception
    requested::Int
    free::Int
    ranges::Int
end
Base.showerror(io::IO, e::HeapExhausted) =
    print(io, "WebGPU out of memory: $(e.requested) bytes requested, $(e.free) free in $(e.ranges) ranges of its heaps")
Mantle.isoutofmemory(::HeapExhausted) = true

"""Where the free range at the end of the heap starts: its size when the last bytes are in use."""
tailstart(h::HeapAllocator) = !isempty(h.free) && last(h.free[end]) == h.size - 1 ? first(h.free[end]) : h.size

"""Grow the heap to `size` bytes; the new bytes join its free ranges."""
function grow!(h::HeapAllocator, size::Int)
    release!(h, h.size, size - h.size)
    h.size = size
    return h
end

function release!(h::HeapAllocator, offset::Int, n::Integer)
    push!(h.free, offset:offset + heapbytes(n) - 1)
    sort!(h.free; by = first)
    merged = UnitRange{Int}[]
    for r in h.free
        if !isempty(merged) && last(merged[end]) + 1 == first(r)
            merged[end] = first(merged[end]):last(r)
        else
            push!(merged, r)
        end
    end
    h.free = merged
    return nothing
end

# ── what the page holds besides the heaps ─────────────────────────────────────

"""
What a compute pipeline is printed from: the kernel Lava compiled and, where
`Mantle.webgpu_shader_source` has one, a hand-written source. Lava keeps a kernel
with its code, so two lookups give the same `KernelCode` (`===`) until a method
the kernel uses is redefined.
"""
struct KernelCode
    compiled::Lava.LavaGPUKernel
    override::Union{Nothing, String}
end

"""Compute pipeline `id` of the page, built from `code`, which was the kernel's code in `world`."""
struct ComputePipeline
    id::Int
    code::KernelCode
    world::UInt
end

"""Render pipeline `id` of the page, built from these stages, which were the shaders' code in `world`."""
struct RenderPipeline
    id::Int
    vertex::Lava.LavaGfxShader
    fragment::Union{Nothing, Lava.LavaGfxShader}   # `nothing` without color targets
    world::UInt
end

"""The argument layout of a kernel's code, or of one render stage."""
arglayout(c::KernelCode) = c.compiled.push_info
arglayout(s::Lava.LavaGfxShader) = s.push_info
arglayout(::Nothing) = nothing

"""How a compute pipeline's WGSL was made, to print it again for another number of heaps."""
struct ShaderSpec
    kernel::Any
    arguments::Any
    items::Dims{3}
    linear::Bool
    width::Int
end

"""How a render pipeline was made, to print it again for another number of heaps."""
struct RenderSpec
    vertex::Any
    vtt::Any
    fragment::Any                # `nothing` without color targets
    ftt::Any
    flip_y::Bool
    request::Vector{Any}         # the page's `createRenderPipeline` arguments after the shaders
end

"""
The page's buffers other than the heaps, its plan recordings and the shaders of its
pipelines, as the executor calls left them: what [`Mantle.export!`](@ref) writes out
and what [`reprint!`](@ref) prints again. `capture` collects the calls a run makes
while an export records it.
"""
mutable struct PageState
    buffers::Dict{Int, Vector{UInt8}}    # storage buffers (plan arguments), their bytes as written
    readbacks::Dict{Int, Int}            # mappable buffers, their sizes
    recordings::Dict{Int, Vector{Dict{String, Any}}}
    shaders::Dict{Int, ShaderSpec}
    renders::Dict{Int, RenderSpec}
    capture::Union{Nothing, Vector{Tuple{String, Tuple}}}
    uploads::Dict{Tuple{Int, Int}, Int}  # (heap, byte) => bytes of each upload piece, for `export!`'s sources
end
PageState() = PageState(Dict{Int, Vector{UInt8}}(), Dict{Int, Int}(), Dict{Int, Vector{Dict{String, Any}}}(),
                        Dict{Int, ShaderSpec}(), Dict{Int, RenderSpec}(), nothing, Dict{Tuple{Int, Int}, Int}())

"""Note executor call `name(device id, args...)` in the page state."""
function track!(p::PageState, name::String, args::Tuple)
    p.capture === nothing || push!(p.capture, (name, Base.tail(args)))
    track!(p, Val(Symbol(name)), Base.tail(args))
    return nothing
end
track!(::PageState, ::Val, args) = nothing
track!(p::PageState, ::Val{:createBuffer}, (id, size)) = (p.buffers[id] = zeros(UInt8, size); nothing)
track!(p::PageState, ::Val{:createReadback}, (id, size)) = (p.readbacks[id] = size; nothing)
track!(p::PageState, ::Val{:record}, (id, commands)) = (p.recordings[id] = commands; nothing)
track!(p::PageState, ::Val{:forget}, (id,)) = (delete!(p.recordings, id); nothing)
function track!(p::PageState, ::Val{:destroyBuffer}, (id,))
    delete!(p.buffers, id)
    delete!(p.readbacks, id)
    return nothing
end
function track!(p::PageState, ::Val{:writeBuffer}, (id, offset, data))
    bytes = get(p.buffers, id, nothing)
    bytes === nothing || copyto!(bytes, offset + 1, data, 1, length(data))
    return nothing
end

# ── device ────────────────────────────────────────────────────────────────────

"""
    WebGPUDevice

A WebGPU device in a Bonito page. Its heaps hold every array. Launches and
heap writes collect in an open batch, in order, which the next wait submits as one
command buffer (`submitbatch!`), a heap read or a plan's run carries in its own
submission. The batch's argument blocks are written to one argument buffer before
it (WebGPU orders a buffer write after the submissions before it, so the batch
still reading the previous arguments sees them). Arrays freed by the GC are only returned to the
heap after the next [`KI.synchronize`](@ref), when no submitted kernel can still be
reading them.

Mantle's pool carves its blocks from the same heaps (`rawalloc`), so a `Buffer`, a
graph's transients and a `KI.allocate`d array are all heap ranges. The heaps grow on
demand ([`makeroom!`](@ref)): a heap is replaced by a larger copy, which keeps every
heap pointer, and only at the largest binding size a heap is added, which prints the
pipelines again for one more heap. The timeline
counts submissions; the page reports no per-submission completion, only that all
submitted work is done (`finish`), which a token passes with.
"""
mutable struct WebGPUDevice <: Mantle.Device
    session::Bonito.Session
    id::Int
    heaps::Vector{Int}              # buffer ids in the page: heap k is `heaps[k + 1]`
    args::Int
    maxheapsize::Int                # the largest heap, the device's largest storage binding
    maxheaps::Int                   # the storage bindings a kernel has for heaps
    allocators::Vector{HeapAllocator}
    freed::Vector{Tuple{Int, Int, Int}}  # (heap, offset, bytes) the GC freed, released at the next synchronize
    freedtextures::Vector{Int}      # GPU textures the next batch retires
    freedlock::Threads.SpinLock
    info::Dict{Any, Any}            # adapter info, features, limits
    caps::Mantle.DeviceCaps
    pipelines::Dict{Any, ComputePipeline}
    renderpipelines::Dict{Any, RenderPipeline}
    npipelines::Int
    lock::ReentrantLock
    pool::Mantle.Pool
    accesses::Mantle.AccessCache
    # Arrays outside the pool: `KI.allocate`, broadcasts, GPUArrays' results.
    ledger::Mantle.BufferLedger
    # The highest submission (`submissions` below) a `KI.synchronize` has covered.
    completed::UInt64
    # The open batch: its commands, and their argument blocks at the `argoffset`s
    # the commands name.
    batch::Vector{Dict{String, Any}}
    batchargs::Vector{UInt8}
    # Queue submissions the page made for this device (`Mantle.submissions`), and
    # the timeline: a token is the count of submissions that covers its work.
    submissions::Int
    # The last buffer id handed out in the page (the arguments are 1, the heaps 2 on).
    nbuffers::Int
    # The Electron display a `Device(WebGPUAPI())` opened for itself, closed on
    # retirement; `nothing` for a page the caller owns.
    window::Any
    retired::Bool
    page::PageState
end

limit(d::WebGPUDevice, name) = Int(d.info["limits"][name])

"""
`(heap, offset)` of a range of `n` bytes, from the first heap that has one, else from
a heap grown or added for it ([`makeroom!`](@ref)).
"""
function heaprange!(d::WebGPUDevice, n::Integer)
    limit = Mantle.maxalloc(d)
    heapbytes(n) <= limit || throw(ArgumentError(
        "GPU memory request of $n bytes exceeds the device's single-allocation limit of $limit bytes"))
    lock(d.lock) do
        for (k, h) in enumerate(d.allocators)
            offset = allocate!(h, n)
            offset === nothing || return (k - 1, offset)
        end
        k = makeroom!(d, heapbytes(n))
        return (k - 1, allocate!(d.allocators[k], n)::Int)
    end
end

"""
Grow a heap, or add one, so that it holds a free range of `n` bytes, and return its
index. A heap doubles, or grows to what `n` needs, up to the largest binding; then a
heap is added, of the size of the first or what `n` needs. [`HeapExhausted`](@ref)
when every binding holds a heap of the largest size.
"""
function makeroom!(d::WebGPUDevice, n::Int)
    for (k, h) in enumerate(d.allocators)
        need = tailstart(h) + n
        need <= d.maxheapsize || continue
        growheap!(d, k, min(d.maxheapsize, max(2 * h.size, need)))
        return k
    end
    length(d.heaps) < d.maxheaps || throw(HeapExhausted(n, sum(freebytes, d.allocators),
                                                         sum(h -> length(h.free), d.allocators)))
    addheap!(d, min(d.maxheapsize, max(first(d.allocators).size, n + HEAP_ALIGN)))
    return length(d.heaps)
end

"""Replace heap `k` by a copy of `size` bytes in the page. Offsets stay, so every heap pointer does."""
function growheap!(d::WebGPUDevice, k::Int, size::Int)
    grow!(d.allocators[k], size)
    post(d, "growHeap", d.id, d.heaps[k], k - 1, size)
    return nothing
end

"""Add a heap of `size` bytes and print every pipeline again for the new number of heaps."""
function addheap!(d::WebGPUDevice, size::Int)
    id = d.nbuffers += 1
    push!(d.heaps, id)
    push!(d.allocators, HeapAllocator(size))
    post(d, "addHeap", d.id, id, size)
    reprint!(d)
    return nothing
end

"""
Call `name(args...)` of the page's executor and wait for its result. A call that
fails in the page throws here with the page's message: the promise is settled
either way, since a rejected one would never reach Julia and the wait would only
time out.
"""
function call(session::Bonito.Session, name::String, args...; timeout = 300.0, executor = nothing)
    module_import = executor_import(executor)
    r = Bonito.evaljs_value(session, js"""$(module_import).then(M => M[$(name)](...$(collect(Any, args)))).then(
            value => ({ value }), e => ({ error: String(e && e.message || e) }))""";
            timeout, error_on_closed=false)
    r === nothing && throw(EOFError())
    haskey(r, "error") && error("WebGPU page, $name: $(r["error"])")
    return r["value"]
end
device_executor(d::WebGPUDevice) = get(d.info, :executor_url, nothing)

function record_call!(d::WebGPUDevice, name, args)
    lock(() -> track!(d.page, name, args), d.lock)
    recorder = get(d.info, :record_call, nothing)
    recorder === nothing || recorder(name, args)
    return nothing
end

function call(d::WebGPUDevice, name::String, args...; kw...)
    record_call!(d, name, args)
    return call(d.session, name, args...; executor=device_executor(d), kw...)
end

"""Send `name(args...)` to the executor without waiting; a failure shows at the next [`call`](@ref) that waits."""
function post(session::Bonito.Session, name::String, args...; executor=nothing)
    module_import = executor_import(executor)
    return Bonito.evaljs(session, js"""$(module_import).then(M => M[$(name)](...$(collect(Any, args))))""")
end
function post(d::WebGPUDevice, name::String, args...)
    record_call!(d, name, args)
    return post(d.session, name, args...; executor=device_executor(d))
end

const WANTED_FEATURES = ["subgroups", "shader-f16", "timestamp-query", "chromium-experimental-subgroup-matrix",
                         "float32-filterable", "float32-blendable", "indirect-first-instance"]

"""Subgroup matrix shapes reported by the browser's GPU adapter."""
function reported_matrix_shapes(info)
    types = Dict("f16" => Float16, "f32" => Float32, "i8" => Int8,
                 "u8" => UInt8, "i32" => Int32, "u32" => UInt32)
    shapes = Mantle.MatrixShape[]
    for config in get(info, "subgroupMatrixConfigs", ())
        ab = get(types, config["componentType"], nothing)
        acc = get(types, config["resultComponentType"], nothing)
        (ab === nothing || acc === nothing) && continue
        push!(shapes, Mantle.MatrixShape(ab, acc, Int(config["M"]), Int(config["N"]),
                                       Int(config["K"]), Mantle.SubgroupScope()))
    end
    return unique(shapes)
end

"""
`Mantle.webgpudevice(page)`: a device on the page's GPU. Its memory starts as one heap
of `initial_heap_size` bytes and grows with what it holds: a heap grows up to the
device's storage binding and buffer sizes (or `max_heap_size`), then heaps are added,
up to one fewer than its storage buffers per shader stage (the arguments take one)
and Lava's `WEBGPU_MAX_HEAPS`. Every kernel binds every heap. Set
`portable_compute=true` to use default WebGPU compute limits. For offline export,
`record_call(name, args)` observes executor commands and receives inline shader
sources. Set `max_canvas_scale` to cap render pixels per CSS pixel for interactive
windows.
"""
function Mantle.webgpudevice(session::Bonito.Session; power::String = "high-performance",
                             initial_heap_size::Integer = 64 << 20, max_canvas_scale::Union{Nothing,Real} = nothing,
                             max_heap_size::Integer = typemax(Int), portable_compute::Bool = false,
                             record_call = nothing)
    max_heap_size >= 2 * HEAP_ALIGN || throw(ArgumentError("max_heap_size must be at least $(2 * HEAP_ALIGN) bytes"))
    if max_canvas_scale !== nothing
        isfinite(max_canvas_scale) && max_canvas_scale > 0 ||
            throw(ArgumentError("max_canvas_scale must be finite and positive"))
    end
    executor = Bonito.url(session, webgpu_executor_asset())
    info = call(session, "open", power, WANTED_FEATURES, max_canvas_scale, portable_compute; executor)
    limits = info["limits"]
    perheap = min(Int(limits["maxStorageBufferBindingSize"]), Int(limits["maxBufferSize"]), max_heap_size)
    perheap = fld(perheap, HEAP_ALIGN) * HEAP_ALIGN
    maxheaps = min(Int(limits["maxStorageBuffersPerShaderStage"]) - 1, Lava.WEBGPU_MAX_HEAPS)
    heapsize = clamp(cld(Int(initial_heap_size), HEAP_ALIGN) * HEAP_ALIGN, 2 * HEAP_ALIGN, perheap)
    sub = Int(get(info, "subgroupSize", info["subgroupMaxSize"]))
    # Preserve the adapter's table. The cooperative-matrix gate also requires
    # a WGSL lowering for these operations.
    caps = Mantle.DeviceCaps(false, 0, sub, sub, Int(limits["maxComputeWorkgroupStorageSize"]),
                             Int(limits["maxComputeInvocationsPerWorkgroup"]), 0, 0,
                             NTuple{4,Int}[], reported_matrix_shapes(info), Mantle.Shaders.MatrixShapeRange[],
                             false, false, false, Int32)
    d = WebGPUDevice(session, Int(info["id"]), [2], 1, perheap, maxheaps, [HeapAllocator(heapsize)],
                     Tuple{Int, Int, Int}[], Int[], Threads.SpinLock(), info, caps, Dict(), Dict(), 0, ReentrantLock(),
                     Mantle.Pool(), Mantle.AccessCache(), Mantle.BufferLedger(), UInt64(0),
                     Dict{String, Any}[], UInt8[], 0, 2, nothing, false, PageState())
    d.info[:executor_url] = executor
    record_call === nothing || (d.info[:record_call] = record_call)
    post(d, "createBuffer", d.id, d.args, ARGBUFFER)
    post(d, "createHeaps", d.id, d.heaps, heapsize)
    return d
end

"""
Take the open batch, its commands and their argument blocks, leaving it empty: for
a submission that carries it (`submitbatch!`, a heap read, a run's replay).
"""
function takebatch!(d::WebGPUDevice)
    lock(d.lock) do
        textures = takeretired!(d.freedtextures, d.freedlock)
        for id in textures
            push!(d.batch, Dict{String, Any}("op" => "retireTexture", "id" => id))
        end
        # New vectors: the taken ones become a message.
        taken = (d.batch, d.batchargs)
        d.batch = Dict{String, Any}[]
        d.batchargs = UInt8[]
        return taken
    end
end

"""Count a submission the page makes: the timeline's next token."""
submitted!(d::WebGPUDevice) = (lock(() -> (d.submissions += 1), d.lock); nothing)

"""Submit the open batch as one command buffer, if it holds anything."""
function submitbatch!(d::WebGPUDevice)
    commands, args = takebatch!(d)
    isempty(commands) && return nothing
    if all(c -> c["op"] == "retireTexture", commands)
        post(d, "retireTextures", d.id, [c["id"] for c in commands])
        return nothing
    end
    post(d, "submit", d.id, commands, d.args, args)
    submitted!(d)
    return nothing
end

"""Append a dispatch and its argument block to the open batch, submitting it first if the argument buffer is full."""
function enqueue!(d::WebGPUDevice, cmd::Dict{String, Any}, args::Vector{UInt8})
    lock(d.lock) do
        offset = cld(length(d.batchargs), HEAP_ALIGN) * HEAP_ALIGN
        if offset + ARGS_WINDOW > ARGBUFFER
            submitbatch!(d)
            offset = 0
        end
        resize!(d.batchargs, offset)
        append!(d.batchargs, args)
        cmd["argoffset"] = offset
        push!(d.batch, cmd)
    end
    return nothing
end

"""Append a command that takes no arguments (a copy) to the open batch."""
enqueue!(d::WebGPUDevice, cmd::Dict{String, Any}) = (lock(() -> push!(d.batch, cmd), d.lock); nothing)

Mantle.submissions(d::WebGPUDevice) = d.submissions

"""
Chromium switches for WebGPU in an Electron window: the unsafe-WebGPU flag enables the
`chromium-experimental-*` features (subgroup matrix), Vulkan is off by default on
Linux, and the GPU blocklist would hide some Linux drivers. A named `adapter` is
passed as `--use-webgpu-adapter`.
"""
electron_args(::Nothing) = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--ignore-gpu-blocklist",
                            "--user-data-dir=$(mktempdir())"]
electron_args(adapter::AbstractString) = push!(electron_args(nothing), "--use-webgpu-adapter=$adapter")

"""
`Mantle.webgpudevice(; power, show = true, adapter = nothing)`: a device on an
Electron window of its own, which needs an Electron backend loaded
(`using ElectronCall`) and is closed when the device is retired. `show = false`
keeps the window hidden. `adapter = "swiftshader"` selects Chromium's software
adapter, for machines without a GPU.
"""
function Mantle.webgpudevice(; show::Bool = true, adapter::Union{Nothing, AbstractString} = nothing, kw...)
    page = Ref{Bonito.Session}()
    app = Bonito.App() do session
        page[] = session
        Bonito.DOM.div("Mantle WebGPU device")
    end
    # This display communicates through Bonito's connection to the page.
    # ElectronCall can use its default isolated renderer and preload bridge.
    backend = Bonito.HTTPServer.current_electron()
    electron = backend.Application(; additional_electron_args = electron_args(adapter))
    window = nothing
    try
        window = Bonito.HTTPServer.ElectronDisplay(; app = electron, options = Dict{String, Any}("show" => show))
        display(window, app)
        d = Mantle.webgpudevice(page[]; kw...)
        d.window = window
        return d
    catch
        if window === nothing
            close(electron)
        else
            close_device_display(window)
        end
        rethrow()
    end
end

function close_device_display(window)
    try
        close(window)
    finally
        close(window.window; close_app = true)
    end
    return nothing
end

"""
The adapters an Electron window offers, by the keywords of [`Mantle.webgpudevice`](@ref)
that open them: the browser's choice for each power preference, and Chromium's
software adapter. `kind` is what the choice stands for, as WebGPU reports no device type.
"""
const ADAPTERS = ((kind = :discrete, power = "high-performance", adapter = nothing),
                  (kind = :integrated, power = "low-power", adapter = nothing),
                  (kind = :cpu, power = "high-performance", adapter = "swiftshader"))

"""The name of the device a window opens with these keywords of [`Mantle.webgpudevice`](@ref)."""
function adaptername(; kw...)
    d = Mantle.webgpudevice(; show = false, kw...)
    name = Mantle.devicename(d)
    Mantle.retire!(d)
    return name
end

"""
    devices(WebGPUAPI()) -> Vector{DeviceInfo}

What `Device(WebGPUAPI(); select)` selects from: the adapter of each power
preference (`"high-performance"`, `"low-power"`) and Chromium's software adapter
(`"swiftshader"`), with that word as the driver. WebGPU has no list of adapters, so
each is opened once in a hidden window for its name. On a machine with one GPU both
power preferences name it.
"""
Mantle.devices(::WebGPUAPI) =
    [Mantle.DeviceInfo(i, adaptername(; a.power, a.adapter), a.kind, something(a.adapter, a.power))
     for (i, a) in enumerate(ADAPTERS)]

"""
`Device(WebGPUAPI())`: [`Mantle.webgpudevice`](@ref) on a window of its own, on the
high-performance adapter. `select` picks another of `devices(WebGPUAPI())`, as on
every API: `"low-power"`, `"swiftshader"`, an index or a predicate.
"""
function Mantle.makedevice(::WebGPUAPI, select, debug::Mantle.DebugConfig)
    debug == Mantle.DebugConfig() || throw(ArgumentError(
        "WebGPU: validation is always on in the browser; leave `debug` at its default"))
    select === nothing && return Mantle.webgpudevice()
    a = ADAPTERS[Mantle.selectdevice(select, Mantle.devices(WebGPUAPI()))]
    return Mantle.webgpudevice(; a.power, a.adapter)
end

function Mantle.retire!(d::WebGPUDevice)
    d.retired && return nothing
    d.retired = true
    if d.window !== nothing
        close_device_display(d.window)
        d.window = nothing
    else
        page = Bonito.root_session(d.session)
        isopen(page) && post(page, "close", d.id; executor=device_executor(d))
    end
    return nothing
end
Mantle.retired(d::WebGPUDevice) = d.retired

Mantle.devicename(d::WebGPUDevice) = "WebGPU $(d.info["vendor"]) $(d.info["architecture"])"
Mantle.syncbackend(::WebGPUDevice) = WebGPUAPI()
Mantle.supports_float16(d::WebGPUDevice) = "shader-f16" in d.info["features"]
function Mantle.staged_matrix_gemm_width(d::WebGPUDevice)
    probe = get(d.info, "matrixSubgroup", nothing)
    return probe === nothing ? 0 : Int(probe["width"])
end
function Mantle.staged_matrix_gemm_limit(d::WebGPUDevice)
    probe = get(d.info, "matrixSubgroup", nothing)
    return probe === nothing ? 0 : Int(get(probe, "workgroupLimit", probe["width"]))
end
@inline Mantle.retype_pointer(::Type{T}, p::Lava.HeapPtr) where {T} = Lava.reinterpret_pointer(T, p)
Mantle.waitidle(d::WebGPUDevice) = KI.synchronize(d)
if isdefined(Mantle.Raycore, :refit_by_depth)
    Mantle.Raycore.refit_by_depth(::WebGPUDevice) = true
else
    function Mantle.Raycore.refit_lbvh!(nodes, n::Integer, leaves, ::WebGPUDevice)
        throw(ArgumentError("WebGPU BVH refits require depth-ordered refit support from Raycore. Use Raycore#master."))
    end
end

Mantle.caps(d::WebGPUDevice) = d.caps

"""
Submit the open batch and wait for every submission, then give the heap back what
the GC freed before it. Throws if a kernel threw since the last synchronize:
WebGPU kernels carry on past a throw (Lava's `continuethrows!`) and only raise the
exception word.
"""
function KI.synchronize(d::WebGPUDevice)
    submitbatch!(d)
    freed = takefreed!(d)
    # Read before the wait, so it is credited only with the retirements it covers.
    upto = UInt64(d.submissions)
    # A queue wait can cover a whole sampler, which can run longer than the
    # RPC deadline. The page still reports device loss and Bonito detects closure.
    threw = call(d, "finish", d.id; timeout=Inf)
    completed!(d, upto, freed)
    checkexception(d, threw)
    return nothing
end

takefreed!(d::WebGPUDevice) = takeretired!(d.freed, d.freedlock)

function takeretired!(pending, lk)
    GC.enable_finalizers(false)
    try
        return lock(lk) do
            r = copy(pending)
            empty!(pending)
            r
        end
    finally
        GC.enable_finalizers(true)
    end
end

function completed!(d::WebGPUDevice, upto::UInt64, freed)
    lock(d.lock) do
        d.completed = max(d.completed, upto)
        for (heap, offset, n) in freed
            release!(d.allocators[heap + 1], offset, n)
        end
    end
    return nothing
end

function checkexception(d::WebGPUDevice, threw)
    threw == 0 || error("a kernel on $(Mantle.devicename(d)) threw an exception (an out-of-bounds index, " *
                        "a failed conversion, `error`, ...); WebGPU kernels report that one threw, not which or where")
    return nothing
end

KI.max_work_group_size(d::WebGPUDevice) = limit(d, "maxComputeInvocationsPerWorkgroup")
KI.max_work_group_size(k::KI.Kernel{WebGPUDevice}) = KI.max_work_group_size(k.backend)
KI.max_work_group_dims(d::WebGPUDevice) =
    (limit(d, "maxComputeWorkgroupSizeX"), limit(d, "maxComputeWorkgroupSizeY"), limit(d, "maxComputeWorkgroupSizeZ"))
KI.max_num_groups(d::WebGPUDevice) = ntuple(_ -> limit(d, "maxComputeWorkgroupsPerDimension"), 3)

"""
The dispatch grid of a `@kernel`'s `blocks`, split across the axes past the
device's 65535 workgroups per dimension (core's `pad_to_3d`): Lava's lowering of
KernelAbstractions' indices recovers the block from the dispatched grid.
"""
kagrid(d::WebGPUDevice, blocks::Tuple) = Mantle.pad_to_3d(KI.max_num_groups(d), blocks)

# An exact, statically grouped launch has no tail invocations to guard. Leaving
# KA's per-lane guard in those kernels can put a workgroup barrier under a
# divergent branch after structurization. Dynamic and counted ranges retain it.
function webgpu_ka_context(kernel, nd, iterspace; launch = nothing, subgroups = nothing)
    range = nd === nothing ? KA.static_ndrange(kernel) : nd
    blocks = size(KA.blocks(iterspace))
    exact = KA.workgroupsize(kernel) <: KA.NDIteration.StaticSize &&
            range !== nothing && KA.bounded(range, iterspace) &&
            KA.covers(range, size(KA.workitems(iterspace))) &&
            prod(kagrid(KA.backend(kernel), blocks)) == prod(blocks)
    check = exact ? KA.NoDynamicCheck : KA.DynamicCheck
    return KA.CompilerMetadata{KA.ndrange(kernel),check}(nd, iterspace; launch, subgroups)
end

KA.mkcontext(kernel::KA.Kernel{WebGPUDevice}, nd, iterspace, launch; subgroups = nothing) =
    webgpu_ka_context(kernel, nd, iterspace; launch, subgroups)

"""
A `DynamicSize` kernel launched without a workgroup size gets core's `defaultgroup`, as on
every backend. KernelAbstractions' own tuning clamps the group to the range, and the group
is compiled into the kernel: every short length would compile a kernel of its own.
"""
function KA.launch_config(kernel::KA.Kernel{WebGPUDevice, <:KA.NDIteration.DynamicSize}, ndrange, ::Nothing)
    range = KA.extents(something(ndrange, KA.static_ndrange(kernel)))
    group = Mantle.defaultgroup(range, KI.max_work_group_size(KA.backend(kernel)))
    return invoke(KA.launch_config, Tuple{KA.Kernel, Any, Any}, kernel, ndrange, group)
end

"""
`(grid, linear)`: the dispatch grid of a KernelInterface kernel's `groups`, and
whether it is a 1-D grid split across axes, which the kernel is then printed for
(`Lava.spirv_to_wgsl`'s `linear`): such a kernel reads its ids from the builtins.
"""
function kigrid(d::WebGPUDevice, groups::Dims{3})
    maxgroups = KI.max_num_groups(d)
    (groups[1] > maxgroups[1] && groups[2] == 1 && groups[3] == 1) || return groups, false
    return Mantle.pad_to_3d(maxgroups, (groups[1],)), true
end
KI.sub_group_size(d::WebGPUDevice) = Int(d.info["subgroupMaxSize"])
# Atomics are core WGSL. Sub-groups are the adapter's "subgroups" feature.
KI.supports_atomics(::WebGPUDevice) = true
KI.supports_subgroups(d::WebGPUDevice) = "subgroups" in d.info["features"]
# The types WGSL shuffles natively, plus the 64-bit integers Lava carries as word pairs.
# KI's fallback answers the other types from `UInt32`, and moves them as words.
KI.supports_shuffle(d::WebGPUDevice, ::Type{<:Union{Float32, Int32, UInt32, Int64, UInt64}}) =
    KI.supports_subgroups(d)

# ── arrays ────────────────────────────────────────────────────────────────────

"""A range of one of a device's heaps: what the `DataRef` of a WebGPU array holds."""
struct HeapBlock
    dev::WebGPUDevice
    heap::Int                       # zero-based, as in `Lava.HeapPtr`
    offset::Int
    nbytes::Int
end

"""The page's buffer id of heap `heap`."""
heapbuffer(d::WebGPUDevice, heap::Integer) = d.heaps[heap + 1]

"""
Where `b` starts as a device address: the 64-bit value whose bytes are those of a
`Lava.HeapPtr` to it, heap in the high word. Core's move patches compare and
rewrite these.
"""
address(b::HeapBlock) = UInt64(b.heap) << 32 | UInt64(b.offset)

"""
Give `b` back to the heap at the next `KI.synchronize`, when no submitted kernel can
still be reading it. The `DataRef` calls this when the last array over the block is
freed, possibly from a finalizer.
"""
function free!(b::HeapBlock)
    d = b.dev
    lock(d.freedlock) do
        push!(d.freed, (b.heap, b.offset, b.nbytes))
    end
    Mantle.freed!(d.ledger, b.nbytes)
    return nothing
end

"""
    WebGPUArray{T,N}

An array in a device's heap. Views, reshapes and reinterprets share the block
(`GPUArrays.derive`); `offset` is the bytes from the block's start to the first
element (bytes, as a reinterpret can start inside a wider element).
"""
mutable struct WebGPUArray{T, N} <: GPUArrays.AbstractGPUArray{T, N}
    data::GPUArrays.DataRef{HeapBlock}
    offset::Int
    dims::NTuple{N, Int}

    # `DataRef` releases on `unsafe_free!` only, never through GC: the finalizer is
    # what frees an array nobody references.
    function WebGPUArray{T, N}(data::GPUArrays.DataRef{HeapBlock}, dims::NTuple{N, Int};
                               offset::Integer = 0) where {T, N}
        a = new{T, N}(data, Int(offset), dims)
        finalizer(GPUArrays.unsafe_free!, a)
        return a
    end
end

function WebGPUArray{T}(d::WebGPUDevice, dims::NTuple{N, Int}) where {T, N}
    (isbitstype(T) && !Base.isbitsunion(T)) ||
        throw(ArgumentError("WebGPU arrays hold isbits elements, not $T"))
    n = prod(dims; init = 1) * sizeof(T)
    heap, offset = heaprange!(d, n)
    Mantle.allocated!(d.ledger, heapbytes(n))
    return WebGPUArray{T, N}(GPUArrays.DataRef(free!, HeapBlock(d, heap, offset, heapbytes(n))), dims)
end

"""
A `WebGPUArray` over `dims` elements at byte `offset` of `blk`, a pool block: the
pool owns the bytes, so the array frees nothing. Keep the region alive while using it.
"""
function borrowed(blk::HeapBlock, ::Type{T}, dims::Dims{N}, offset::Int) where {T, N}
    Mantle.checkspan(blk.nbytes, offset, Mantle.checkedbytes(T, dims))
    return WebGPUArray{T, N}(GPUArrays.DataRef(Returns(nothing), blk), dims; offset)
end

device(a::WebGPUArray) = a.data[].dev
"""The heap of `a` (zero-based), and the byte offset of its first element in it."""
heapindex(a::WebGPUArray) = a.data[].heap
heapoffset(a::WebGPUArray) = a.data[].offset + a.offset

Base.size(a::WebGPUArray) = a.dims
Base.sizeof(a::WebGPUArray{T}) where {T} = length(a) * sizeof(T)
KA.get_backend(a::WebGPUArray) = device(a)
Mantle.Device(a::WebGPUArray) = device(a)
Base.similar(a::WebGPUArray, ::Type{T}, dims::Dims{N}) where {T, N} = WebGPUArray{T}(device(a), dims)

GPUArrays.storage(a::WebGPUArray) = a.data
GPUArrays.derive(::Type{T}, a::WebGPUArray, dims::Dims{N}, offset::Int) where {T, N} =
    WebGPUArray{T, N}(copy(a.data), dims; offset = a.offset + offset * sizeof(T))
# The block's address names the allocation, and the offset is into it: addresses
# are one space (heap in the high word), so arrays of different blocks compare by
# range, and arrays of different heaps never overlap.
GPUArrays.memory_location(a::WebGPUArray) = (UInt(address(a.data[])), a.offset)
Mantle.basealignment(a::WebGPUArray) = Mantle.powalign(UInt64(heapoffset(a)))
# What the graph orders accesses by: the block, and the bytes of it an array covers.
Mantle.resource_identity(a::WebGPUArray) = a.data[]
Mantle.bytespan(a::WebGPUArray{T}) where {T} = (a.offset + 1):(a.offset + length(a) * sizeof(T))

KI.allocate(d::WebGPUDevice, ::Type{T}, dims::Tuple; unified::Union{Nothing, Bool} = nothing) where {T} =
    WebGPUArray{T}(d, map(Int, dims))

"""The kernel's view of `a`: its heap, offset and dimensions."""
deviceview(a::WebGPUArray{T, N}) where {T, N} =
    Lava.HeapDeviceArray{T, N}(Lava.HeapPtr{T}(UInt32(heapoffset(a)), UInt32(heapindex(a))), a.dims)

struct WebGPUAdaptor end
Adapt.adapt_storage(::WebGPUAdaptor, a::WebGPUArray) = deviceview(a)
KI.argconvert(::WebGPUDevice, x) = Adapt.adapt(WebGPUAdaptor(), x)
Adapt.adapt_storage(d::WebGPUDevice, x::Array{T, N}) where {T, N} = copyto!(WebGPUArray{T}(d, size(x)), x)

"""The bytes a read of the page returned: a typed array arrives as a MsgPack extension."""
received(x::AbstractVector{UInt8}) = x
received(x) = getfield(x, :data)::Vector{UInt8}

"""
`n` bytes of heap `heap` from byte `byte`. The page reads whole words, so the range
is widened to them and cut back here. Ordered after everything sent before it.
"""
function readheap(d::WebGPUDevice, heap::Int, byte::Int, n::Int; synchronize::Bool = false)
    first = byte & ~3
    last = (byte + n + 3) & ~3
    # The open batch goes with the read, in one submission.
    freed = synchronize ? takefreed!(d) : nothing
    commands, args = takebatch!(d)
    # Credit only submissions counted before the read. Others may be posted
    # while the page waits for the mapping.
    upto = synchronize ? UInt64(d.submissions) : UInt64(0)
    result = call(d, "readBuffer", d.id, heapbuffer(d, heap), first, last - first, commands, d.args, args, synchronize)
    submitted!(d)
    if synchronize
        completed!(d, upto, freed)
        checkexception(d, result["word"])
        result = result["bytes"]
    end
    words = received(result)
    return words[byte - first + 1:byte - first + n]
end

"""
Write `bytes` to heap `heap` at byte `byte`, as a command of the open batch, so it
lands after the launches before it (a `queue.writeBuffer` lands when called). The
page writes whole words, so a range that starts or ends inside a word is widened
to it with the bytes the word holds, read first.
"""
function writeheap!(d::WebGPUDevice, heap::Int, byte::Int, bytes::Vector{UInt8})
    first = byte & ~3
    last = (byte + length(bytes) + 3) & ~3
    if first != byte || last != byte + length(bytes)
        words = Vector{UInt8}(undef, last - first)
        words[1:4] = readheap(d, heap, first, 4)
        last - first > 4 && (words[end - 3:end] = readheap(d, heap, last - 4, 4))
        words[byte - first + 1:byte - first + length(bytes)] = bytes
        bytes = words
    end
    enqueue!(d, Dict{String, Any}("op" => "write", "dst" => heapbuffer(d, heap), "offset" => first, "data" => bytes))
    return nothing
end

# Bytes are copied, not reinterpreted: a struct with padding has no `reinterpret`.
# An upload is a submission of its own, with the launches before it, as on Vulkan:
# left in the open batch, a region freed after it would wait for whatever submits
# next, which an idle application never does. A run's host stores are the
# exception, written into the run's own submission (`WebGPURun`).
# Sent in chunks of at most `UPLOAD_CHUNK` bytes, one submission each: a page message
# holds its whole payload, and a weight tensor can be gigabytes.
function Base.copyto!(dst::WebGPUArray{T}, doffs::Integer, src::Array{T}, soffs::Integer, n::Integer) where {T}
    n == 0 && return dst
    Mantle.copybounds(dst, doffs, src, soffs, n)
    d = device(dst)
    start = heapoffset(dst) + (doffs - 1) * sizeof(T)
    total = n * sizeof(T)
    GC.@preserve src for at in 0:UPLOAD_CHUNK:total - 1
        bytes = Vector{UInt8}(undef, min(UPLOAD_CHUNK, total - at))
        unsafe_copyto!(pointer(bytes), Ptr{UInt8}(pointer(src, soffs)) + at, length(bytes))
        writeheap!(d, heapindex(dst), start + at, bytes)
        # Pieces of 64 KiB and more are remembered, for `export!` to find in its sources.
        length(bytes) >= 64 << 10 && lock(() -> (d.page.uploads[(heapindex(dst), start + at)] = length(bytes)), d.lock)
        submitbatch!(d)
    end
    return dst
end

function Base.copyto!(dst::Array{T}, doffs::Integer, src::WebGPUArray{T}, soffs::Integer, n::Integer) where {T}
    n == 0 && return dst
    Mantle.copybounds(dst, doffs, src, soffs, n)
    bytes = readheap(device(src), heapindex(src), heapoffset(src) + (soffs - 1) * sizeof(T), n * sizeof(T))
    GC.@preserve dst bytes unsafe_copyto!(Ptr{UInt8}(pointer(dst, doffs)), pointer(bytes), length(bytes))
    return dst
end

KA.@kernel function copy_kernel!(dst, doffs, src, soffs)
    i = KA.@index(Global, Linear)
    @inbounds dst[doffs + i] = src[soffs + i]
end

# Within a device: a kernel, as WebGPU copies need two different buffers. Two devices
# share no memory, so between them the elements go through the host.
function Base.copyto!(dst::WebGPUArray{T}, doffs::Integer, src::WebGPUArray{T}, soffs::Integer, n::Integer) where {T}
    n == 0 && return dst
    doffs, soffs, n = Mantle.copybounds(dst, doffs, src, soffs, n)
    if device(dst) !== device(src)
        staging = Vector{T}(undef, n)
        copyto!(staging, 1, src, soffs, n)
        return copyto!(dst, doffs, staging, 1, n)
    end
    copy_kernel!(device(dst))(dst, doffs - 1, src, soffs - 1; ndrange = n)
    return dst
end

Base.copyto!(dst::WebGPUArray{T}, src::Array{T}) where {T} = copyto!(dst, 1, src, 1, length(src))
Base.copyto!(dst::Array{T}, src::WebGPUArray{T}) where {T} = copyto!(dst, 1, src, 1, length(src))
Base.copyto!(dst::WebGPUArray{T}, src::WebGPUArray{T}) where {T} = copyto!(dst, 1, src, 1, length(src))
Base.copy(a::WebGPUArray) = copyto!(similar(a), a)
Base.Array(a::WebGPUArray{T, N}) where {T, N} = copyto!(Array{T, N}(undef, a.dims), a)

function Base.resize!(a::WebGPUArray{T,N}, dims::Dims{N}) where {T,N}
    bytes = Mantle.checkedbytes(T, dims)
    block = a.data[]
    size(a) == dims && return a
    if a.data.rc.count[] == 1 && bytes <= block.nbytes - a.offset
        a.dims = dims
        return a
    end

    fresh = WebGPUArray{T}(block.dev, dims)
    try
        copyto!(fresh, 1, a, 1, min(length(a), length(fresh)))
    catch
        GPUArrays.unsafe_free!(fresh)
        rethrow()
    end
    # Copy arguments hold the previous address. Its range is retired only after
    # synchronization covers the queued copy and any earlier use.
    a.data, fresh.data = fresh.data, a.data
    a.dims = dims
    a.offset = 0
    GPUArrays.unsafe_free!(fresh)
    return a
end

Base.resize!(a::WebGPUArray{T,1}, n::Integer) where {T} = resize!(a, (Int(n),))

function Base.append!(a::WebGPUArray{T,1}, items::AbstractVector) where {T}
    isempty(items) && return a
    values = collect(T, items)
    n = length(a)
    resize!(a, n + length(values))
    copyto!(a, n + 1, values, 1, length(values))
    return a
end

Base.push!(a::WebGPUArray{T,1}, value) where {T} = append!(a, T[value])

# ── GPUArrays ─────────────────────────────────────────────────────────────────
#
# GPUArrays' generic implementations (broadcast, map, mapreduce) launch
# KernelAbstractions kernels on `KA.get_backend`, so the backend only names its
# broadcast style and how a broadcast result is allocated.

struct WebGPUArrayStyle{N} <: GPUArrays.AbstractGPUArrayStyle{N} end
WebGPUArrayStyle{M}(::Val{N}) where {N, M} = WebGPUArrayStyle{N}()
Base.BroadcastStyle(::Type{<:WebGPUArray{T, N}}) where {T, N} = WebGPUArrayStyle{N}()
Base.BroadcastStyle(::Type{<:SubArray{T,N,<:WebGPUArray}}) where {T,N} = WebGPUArrayStyle{N}()
Base.BroadcastStyle(::Type{<:PermutedDimsArray{T,N,<:Any,<:Any,<:WebGPUArray}}) where {T,N} =
    WebGPUArrayStyle{N}()
Base.BroadcastStyle(::Type{<:Base.ReshapedArray{T,N,<:WebGPUArray}}) where {T,N} =
    WebGPUArrayStyle{N}()
Base.BroadcastStyle(::Type{<:LinearAlgebra.Transpose{T,<:WebGPUArray}}) where {T} = WebGPUArrayStyle{2}()
Base.BroadcastStyle(::Type{<:LinearAlgebra.Adjoint{T,<:WebGPUArray}}) where {T} = WebGPUArrayStyle{2}()

"""The device of the first WebGPU array among a broadcast's arguments, at any depth."""
broadcastdevice(a::WebGPUArray) = device(a)
broadcastdevice(a::Union{SubArray,PermutedDimsArray,Base.ReshapedArray,
                         LinearAlgebra.Transpose,LinearAlgebra.Adjoint}) = broadcastdevice(parent(a))
broadcastdevice(bc::Base.Broadcast.Broadcasted) = broadcastdevice(bc.args)
broadcastdevice(x) = nothing
function broadcastdevice(args::Tuple)
    isempty(args) && return nothing
    d = broadcastdevice(first(args))
    return d === nothing ? broadcastdevice(Base.tail(args)) : d
end

function Base.similar(bc::Base.Broadcast.Broadcasted{WebGPUArrayStyle{N}}, ::Type{T}, dims) where {T, N}
    d = broadcastdevice(bc)
    d === nothing && error("a WebGPU broadcast without a WebGPU array among its arguments")
    return WebGPUArray{T}(d, Base.to_shape(dims))
end

"""A `Ref` in a kernel argument: the value, since a `RefValue` is mutable and not isbits."""
struct DeviceRef{T} <: Ref{T}
    x::T
end
Base.getindex(r::DeviceRef) = r.x
Adapt.adapt_structure(to::WebGPUAdaptor, r::Base.RefValue) = DeviceRef(Adapt.adapt(to, r[]))

"""A `Ref` of a type: the type as a parameter, so the kernel argument takes no space."""
struct DeviceRefType{T} <: Ref{DataType} end
Base.getindex(::DeviceRefType{T}) where {T} = T
Adapt.adapt_structure(::WebGPUAdaptor, r::Base.RefValue{<:Union{DataType, Type}}) = DeviceRefType{r[]}()

# Keep the constructor in the closure's type so broadcasts such as Float32.(a)
# can pass their fused expression to a GPU kernel.
Adapt.adapt_structure(to::WebGPUAdaptor,
                      bc::Base.Broadcast.Broadcasted{Style, <:Any, Type{T}}) where {Style, T} =
    Base.Broadcast.Broadcasted{Style}((x...) -> T(x...), Adapt.adapt(to, bc.args), bc.axes)

# Core's, as for a Vulkan array: GPUArrays' generic one flushes its rescaling to zero.
LinearAlgebra.norm(v::WebGPUArray, p::Real = 2) = Mantle.devicenorm(v, p)

# Matrix products through core's strided kernel, as on Vulkan: transposes and views
# need no copy, and a Float16 destination accumulates in Float32 (`Mantle.gemmaccum`).
function LinearAlgebra.mul!(C::WebGPUArray{T, 2}, A::AbstractVecOrMat, B::AbstractVecOrMat,
                            α::Number, β::Number) where {T <: Number}
    size(B, 1) == size(A, 2) && size(C) == (size(A, 1), size(B, 2)) ||
        throw(DimensionMismatch("mul!: $(size(C)) = $(size(A)) * $(size(B))"))
    return Mantle.array_mul!(C, A, B, T(α), T(β))
end
function LinearAlgebra.mul!(C::WebGPUArray{T, 1}, A::AbstractVecOrMat, B::AbstractVector,
                            α::Number, β::Number) where {T <: Number}
    length(B) == size(A, 2) && length(C) == size(A, 1) ||
        throw(DimensionMismatch("mul!: $(size(C)) = $(size(A)) * $(size(B))"))
    return Mantle.array_mul!(C, A, B, T(α), T(β))
end

# Disambiguate against the dense methods above. GPUArrays' own Diagonal methods do the
# work, reached through `invoke`.
const GPUOperand{S} = Union{GPUArrays.AbstractGPUArray, LinearAlgebra.Adjoint{S, <:GPUArrays.AbstractGPUArray{S}},
                            LinearAlgebra.Transpose{S, <:GPUArrays.AbstractGPUArray{S}}}
const GPUDiagonal = LinearAlgebra.Diagonal{<:Any, <:GPUArrays.AbstractGPUArray}
LinearAlgebra.mul!(C::WebGPUArray{T, 2}, D::GPUDiagonal, B::GPUOperand{S}, α::Number, β::Number) where {T <: Number, S} =
    invoke(LinearAlgebra.mul!, Tuple{GPUArrays.AbstractGPUVecOrMat, GPUDiagonal, typeof(B), Number, Number}, C, D, B, α, β)
LinearAlgebra.mul!(C::WebGPUArray{T, 2}, A::GPUOperand{S}, D::GPUDiagonal, α::Number, β::Number) where {T <: Number, S} =
    invoke(LinearAlgebra.mul!, Tuple{GPUArrays.AbstractGPUVecOrMat, typeof(A), GPUDiagonal, Number, Number}, C, A, D, α, β)
LinearAlgebra.mul!(C::WebGPUArray{T, 2}, A::GPUDiagonal, B::GPUDiagonal, α::Number, β::Number) where {T <: Number} =
    invoke(LinearAlgebra.mul!, Tuple{GPUArrays.AbstractGPUArray, GPUDiagonal, GPUDiagonal, Number, Number}, C, A, B, α, β)

KA.@kernel function fill_kernel!(a, x)
    i = KA.@index(Global, Linear)
    @inbounds a[i] = x
end

function Base.fill!(a::WebGPUArray{T}, x) where {T}
    isempty(a) || fill_kernel!(device(a))(a, convert(T, x); ndrange = length(a))
    return a
end

# ── kernels ───────────────────────────────────────────────────────────────────

KI.kernel_function(d::WebGPUDevice, @nospecialize(f), @nospecialize(tt) = Tuple{}; name = nothing, kwargs...) =
    KI.Kernel(d, f)

# Kernels and render stages are compiled by Lava, as on Vulkan.
Mantle.kernelcompiles(::WebGPUDevice) = Lava.compile_stats()
Mantle.resetkernelcompiles!(::WebGPUDevice) = Lava.reset_compile_stats!()

struct ComputeWGSL
    source::String
    digest::String
end

# SPIR-V identity comes from Lava's world-aware cache. A kernel invalidation
# produces new bytes. Include the current world so edits to the WGSL printer
# also take effect when opening another logical device.
const COMPUTE_WGSL = IdDict{Vector{UInt8}, Dict{Tuple{Int,Bool,Int,UInt}, ComputeWGSL}}()
const COMPUTE_WGSL_LOCK = ReentrantLock()
const COMPUTE_WGSL_BYTES = Ref(0)
const COMPUTE_WGSL_LIMIT = 32 << 20

function compute_wgsl(spirv::Vector{UInt8}, heaps::Int, linear::Bool, matrix_subgroup_width::Int)
    variant = (heaps, linear, matrix_subgroup_width, Base.tls_world_age())
    hit = lock(COMPUTE_WGSL_LOCK) do
        shaders = get(COMPUTE_WGSL, spirv, nothing)
        return shaders === nothing ? nothing : get(shaders, variant, nothing)
    end
    hit === nothing || return hit

    source = Lava.spirv_to_wgsl(collect(reinterpret(UInt32, spirv)); heaps, linear, matrix_subgroup_width)
    shader = ComputeWGSL(source, bytes2hex(Bonito.SHA.sha256(Vector{UInt8}(codeunits(source)))))
    bytes = ncodeunits(source) + length(spirv)
    bytes <= COMPUTE_WGSL_LIMIT || return shader
    return lock(COMPUTE_WGSL_LOCK) do
        if COMPUTE_WGSL_BYTES[] + bytes > COMPUTE_WGSL_LIMIT
            empty!(COMPUTE_WGSL)
            COMPUTE_WGSL_BYTES[] = 0
        end
        shaders = get!(Dict{Tuple{Int,Bool,Int,UInt}, ComputeWGSL}, COMPUTE_WGSL, spirv)
        return get!(shaders, variant) do
            COMPUTE_WGSL_BYTES[] += bytes
            shader
        end
    end
end

struct ComputePipelineRequest
    key::Tuple
    id::Int
    code::KernelCode
    world::UInt                  # the world `code` was looked up in
    name::Symbol
    wgsl::String
    digest::String
    generation_ms::Float64
    heaps::Int                   # the heaps `wgsl` binds
end

"""The request again, for the device's heaps if one was added since it was printed."""
function current(d::WebGPUDevice, req::ComputePipelineRequest)
    heaps = length(d.heaps)
    req.heaps == heaps && return req
    s = d.page.shaders[req.id]
    code, shader = generate_shader(s.kernel, s.arguments, s.items, heaps, s.linear, s.width)
    return ComputePipelineRequest(req.key, req.id, code, req.world, req.name, shader.source, shader.digest,
                                  req.generation_ms, heaps)
end

"""
Print every compute and render pipeline of the device again for its number of heaps,
under the same ids, so recordings and cached entries keep working after a heap is added.
That includes the pipelines of code that was redefined since: a plan compiled before
the edit still dispatches them.
"""
function reprint!(d::WebGPUDevice)
    heaps = length(d.heaps)
    ids = sort!(collect(keys(d.page.shaders)))
    requests = map(ids) do id
        s = d.page.shaders[id]
        _, shader = generate_shader(s.kernel, s.arguments, s.items, heaps, s.linear, s.width)
        Any[id, shader.digest, shader.source]
    end
    if !isempty(requests)
        for (req, reply) in zip(requests, call(d, "createComputePipelines", d.id, requests))
            check_compute_pipeline(reply, nameof(typeof(d.page.shaders[req[1]].kernel)), req[3])
        end
    end
    for (pid, spec) in d.page.renders
        createrender!(d, pid, spec)
    end
    return nothing
end

mutable struct ComputePipelineBatch
    device::WebGPUDevice
    cached::Set{String}
    requests::Vector{ComputePipelineRequest}
    bytes::Int
end

function check_compute_pipeline(r, name, wgsl)
    r["ok"] && return nothing
    @debug "Rejected WGSL source" kernel=name wgsl
    msgs = join(("line $(m["line"]):$(m["column"]) $(m["type"]): $(first(m["message"], 500))"
                 for m in Iterators.take(r["messages"], 5)), "\n")
    error("the page rejected the WGSL of $name:\n$msgs")
end

const ComputePipelineTiming = @NamedTuple{at_ns::UInt64, pipeline::Int, kernel::Symbol, bytes::Int,
                                          cached::Bool, generation_ms::Float64, fetch_ms::Float64,
                                          module_ms::Float64, pipeline_ms::Float64}

"""Collect timings for subsequent compute pipeline creation on this device."""
function record_pipeline_timings!(d::WebGPUDevice)
    return lock(d.lock) do
        d.info[:pipeline_timings] = ComputePipelineTiming[]
    end
end

pipeline_cache_hit(r) = get(r, "cached", false)

function log_compute_pipeline(d, r, id, name, bytes, generation_ms)
    cached = pipeline_cache_hit(r)
    fetch_ms = get(r, "fetchMs", 0.0)
    module_ms = get(r, "moduleMs", 0.0)
    pipeline_ms = get(r, "pipelineMs", 0.0)
    @debug "WebGPU compute pipeline timing" pipeline=id kernel=name bytes cached generation_ms fetch_ms module_ms pipeline_ms
    lock(d.lock) do
        samples = get(d.info, :pipeline_timings, nothing)
        samples === nothing || push!(samples, ComputePipelineTiming(
            (time_ns(), id, name, bytes, cached, generation_ms, fetch_ms, module_ms, pipeline_ms)))
    end
    return nothing
end

function flush_compute_pipelines!(batch::ComputePipelineBatch)
    requests = batch.requests
    isempty(requests) && return nothing
    d = batch.device
    started = time_ns()
    map!(req -> current(d, req), requests, requests)
    payload = map(requests) do req
        key = "$(length(d.heaps)):main:$(req.digest)"
        Any[req.id, req.digest, key in batch.cached ? nothing : req.wgsl]
    end
    replies = call(d, "createComputePipelines", d.id, payload)
    misses = findall(r -> get(r, "missing", false), replies)
    if !isempty(misses)
        # Compiling an earlier batch can evict one of the keys reported at open.
        retry = [Any[requests[i].id, requests[i].digest, requests[i].wgsl] for i in misses]
        replies[misses] = call(d, "createComputePipelines", d.id, retry)
    end
    for (req, reply) in zip(requests, replies)
        check_compute_pipeline(reply, req.name, req.wgsl)
        log_compute_pipeline(d, reply, req.id, req.name, ncodeunits(req.wgsl), req.generation_ms)
    end
    lock(d.lock) do
        for req in requests
            d.pipelines[req.key] = ComputePipeline(req.id, req.code, req.world)
        end
    end
    @debug "Compiled WGSL pipeline batch" count=length(requests) hits=count(pipeline_cache_hit, replies) bytes=batch.bytes seconds=(time_ns() - started) / 1e9
    empty!(requests)
    batch.bytes = 0
    return nothing
end

function Mantle.buildpasspipelines!(d::WebGPUDevice, c::Mantle.Compile)
    keys = get(d.info, "pipelineKeys", nothing)
    # A Bonito page can still be running an older executor module.
    keys === nothing && return Mantle.buildpasspipelines!(c)
    cached = haskey(d.info, :record_call) ? Set{String}() : Set{String}(keys)
    batch = ComputePipelineBatch(d, cached, ComputePipelineRequest[], 0)
    return task_local_storage(Mantle.buildpasspipelines!, batch) do
        result = Mantle.buildpasspipelines!(c)
        flush_compute_pipelines!(batch)
        return result
    end
end

"""
    pipeline!(d, f, all_args, items; linear = false) -> (pipeline id, argument layout)

The page's pipeline for `f` at the argument types of `all_args` (the function
slot first) and work-group size `items`: compiled by Lava for WebGPU, printed as
WGSL (for a split 1-D grid with `linear`, see [`kigrid`](@ref)), compiled by the
page. A shader the page rejects is an error showing its compiler diagnostics.

A pipeline is kept for the code it was built from. After a method definition the
kernel is looked up again: the same code keeps its pipeline, an edited kernel or
callee gets a new one.
"""
@noinline Base.@nospecializeinfer function pipeline!(d::WebGPUDevice, @nospecialize(f),
                   @nospecialize(all_args::Tuple), items::Dims{3}; linear::Bool = false, batch = nothing,
                   background::Bool = false)
    tt = Tuple{map(Core.Typeof, Base.tail(all_args))...}
    key = (typeof(f), tt, items, linear)
    world = Base.get_world_counter()
    hit = lock(() -> get(d.pipelines, key, nothing), d.lock)
    hit !== nothing && hit.world == world && return (hit.id, arglayout(hit.code))
    if batch !== nothing
        for req in batch.requests
            req.key == key && req.world == world && return (req.id, arglayout(req.code))
        end
    end
    started = time_ns()
    heaps = length(d.heaps)
    matrix_subgroups = Mantle.staged_matrix_subgroups(f)
    width = matrix_subgroups > 1 ? Mantle.staged_matrix_gemm_width(d) : 0
    if matrix_subgroups > 1
        width > 0 && items == (width * matrix_subgroups, 1, 1) &&
            items[1] <= Mantle.staged_matrix_gemm_limit(d) ||
            throw(ArgumentError("staged matrix workgroup $items was not verified on this adapter"))
    end
    built = hit === nothing ? nothing : hit.code
    code, shader = if background && Threads.nthreads(:default) > 1
        # The host compiler can occupy the render thread even when calling it
        # from a cooperative task. Only pure shader generation runs here.
        fetch(Threads.@spawn generate_shader($f, $tt, $items, $heaps, $linear, $width, $built))
    else
        generate_shader(f, tt, items, heaps, linear, width, built)
    end
    if shader === nothing
        # The world moved and the kernel's code did not.
        lock(() -> (d.pipelines[key] = ComputePipeline(hit.id, code, world)), d.lock)
        return (hit.id, arglayout(code))
    end
    # Before the page sees the shader: its refusal names neither the kernel nor the budget.
    code.override === nothing &&
        Mantle.checkworkgroupmemory(d, f, Mantle.spirv_workgroup_bytes(code.compiled.spirv_bytes))
    layout = arglayout(code)
    wgsl = shader.source
    id = lock(d.lock) do
        id = d.npipelines += 1
        d.page.shaders[id] = ShaderSpec(f, tt, items, linear, width)
        id
    end
    browser_started = time_ns()
    generation_ms = (browser_started - started) / 1e6
    @debug "Submitting WGSL compute pipeline" pipeline=id kernel=nameof(typeof(f)) workgroup=items bytes=ncodeunits(wgsl) generation_seconds=generation_ms / 1e3
    if batch !== nothing
        # Bound both the transfer and how much generated source a plan retains.
        batch.bytes + ncodeunits(wgsl) > 2^20 && flush_compute_pipelines!(batch)
        req = ComputePipelineRequest(key, id, code, world, nameof(typeof(f)), wgsl, shader.digest, generation_ms, heaps)
        push!(batch.requests, req)
        batch.bytes += ncodeunits(wgsl)
        length(batch.requests) >= 12 && flush_compute_pipelines!(batch)
        return (id, layout)
    end
    # Large assets served through Bonito's proxy can arrive as a different
    # response body. Use the same connection as the dispatches for proxied
    # sessions. The executor still keys its pipeline cache by shader content.
    local_assets = !haskey(d.info, :record_call) &&
                   d.session.asset_server isa Union{Bonito.HTTPAssetServer,Bonito.ChildAssetServer}
    r = if local_assets && haskey(d.info, "pipelineKeys") && ncodeunits(wgsl) >= 128*1024
        bytes = Vector{UInt8}(codeunits(wgsl))
        asset = Bonito.BinaryAsset(bytes, "text/plain")
        url = Bonito.url(d.session, asset)
        reply = call(d, "createPipeline", d.id, id, url, "main", shader.digest)
        if haskey(reply, "sourceError")
            @debug "Retrying WGSL over the Bonito connection" kernel=nameof(typeof(f)) reason=reply["sourceError"]
            reply = call(d, "createPipeline", d.id, id, wgsl, "main")
        end
        reply
    else
        call(d, "createPipeline", d.id, id, wgsl, "main")
    end
    check_compute_pipeline(r, nameof(typeof(f)), wgsl)
    log_compute_pipeline(d, r, id, nameof(typeof(f)), ncodeunits(wgsl), generation_ms)
    @debug "Compiled WGSL compute pipeline" pipeline=id cached=pipeline_cache_hit(r) seconds=(time_ns() - browser_started) / 1e9
    lock(() -> (d.pipelines[key] = ComputePipeline(id, code, world)), d.lock)
    return (id, layout)
end

struct WebGPUShaderWorkload
    kernel::DataType
    arguments::Type
    group::Dims{3}
    heaps::Int
    linear::Bool
    width::Int
end

const WEBGPU_WORKLOAD = ScopedValue{Union{Nothing,Vector{WebGPUShaderWorkload}}}(nothing)

function Mantle.capture_webgpu_workload(f)
    shaders = WebGPUShaderWorkload[]
    with(WEBGPU_WORKLOAD => shaders) do
        f()
    end
    return unique(shaders)
end

function Base.precompile(workload::WebGPUShaderWorkload)
    ccall(:jl_generating_output, Cint, ()) != 0 || return false
    (; kernel, arguments, group, heaps, linear, width) = workload
    compiled = Base.invokelatest(compilewebgpu, kernel.instance, arguments, group)
    compiled.precompiled_wgsl[(heaps, linear, width)] = compute_wgsl(compiled.spirv_bytes, heaps, linear, width).source
    return true
end

"""
    generate_shader(f, tt, items, heaps, linear, width, built = nothing) -> (code, shader)

The code of kernel `f` in the newest world and the WGSL printed from it. The shader
is `nothing` when the code is `built`, the code a pipeline was already built from.
"""
@noinline Base.@nospecializeinfer function generate_shader(@nospecialize(f), @nospecialize(tt), items, heaps, linear, width,
                                                           built::Union{Nothing, KernelCode} = nothing)
    workload = WEBGPU_WORKLOAD[]
    if workload !== nothing && Base.issingletontype(typeof(f))
        lock(COMPUTE_WGSL_LOCK) do
            push!(workload, WebGPUShaderWorkload(typeof(f), tt, items, heaps, linear, width))
        end
    end
    # A recorded plan can launch a kernel defined after its caller's world.
    compiled = Base.invokelatest(compilewebgpu, f, tt, items)::Lava.LavaGPUKernel
    override = Base.invokelatest(Mantle.webgpu_shader_source, f, tt, compiled.push_info, items, heaps, linear)
    code = KernelCode(compiled, override)
    code === built && return code, nothing
    if override !== nothing
        return code, ComputeWGSL(override, bytes2hex(Bonito.SHA.sha256(codeunits(override))))
    end
    warmed = get(compiled.precompiled_wgsl, (heaps, linear, width), nothing)
    if warmed !== nothing
        @debug "Reused precompiled WGSL" kernel=nameof(typeof(f)) workgroup=items
        return code, ComputeWGSL(warmed, bytes2hex(Bonito.SHA.sha256(codeunits(warmed))))
    end
    return code, compute_wgsl(compiled.spirv_bytes, heaps, linear, width)
end

compilewebgpu(@nospecialize(f), @nospecialize(tt), items::Dims{3}) =
    Lava.compile_or_lookup(Lava.lava_kernel_job(f, tt; workgroup_size = items,
                                                features = Lava.TargetFeatures(webgpu = true)))

"""The bytes of a dispatch's argument block: what `layout` (Lava's) says it holds."""
argblockbytes(layout::Lava.PushConstantInfo) = cld(layout.arg_buffer_size, 4) * 4

"""
    packargs!(p, site, layout, all_args)

Write the argument block of a dispatch at `p`: each passed argument's bytes at its
slot, field by field (a struct with padding has no `reinterpret` to bytes). With a
`Mantle.PatchSite` every heap pointer packed is noted for core's move patches; an
eager launch passes `nothing`.
"""
function packargs!(p::Ptr{UInt8}, site, layout::Lava.PushConstantInfo, all_args::Tuple)
    argblockbytes(layout) <= ARGS_WINDOW ||
        error("$(argblockbytes(layout)) bytes of arguments; the binding holds $ARGS_WINDOW")
    slots = Mantle.passedslots([Core.Typeof(a) for a in all_args])
    length(slots) == length(layout.arg_layout) ||
        error("$(length(slots)) passed arguments for $(length(layout.arg_layout)) kernel parameters")
    for (k, i) in enumerate(slots)
        offset, size = layout.arg_layout[k]
        x = all_args[i]
        isbits(x) || error("argument $i, a $(typeof(x)), is not isbits: WebGPU kernels take values and heap pointers")
        # Of the type: `sizeof` of an array value is its elements' bytes.
        sizeof(typeof(x)) == size || error("argument $i: $(sizeof(typeof(x))) bytes for a $size-byte parameter")
        Mantle.storebits!(p + offset, x)
        Mantle.notepacked!(site, typeof(x), p + offset)
    end
    return nothing
end

function packargs(layout::Lava.PushConstantInfo, all_args::Tuple)
    bytes = zeros(UInt8, argblockbytes(layout))
    GC.@preserve bytes packargs!(pointer(bytes), nothing, layout, all_args)
    return bytes
end

"""Capture the compute pipeline builds for `f`'s launches without recording or running work."""
function capture_compute_pipelines(f, d::WebGPUDevice)
    builds = Function[]
    task_local_storage(f, capture_compute_pipelines, (d, builds))
    return builds
end

function KI.launch(k::KI.Kernel{WebGPUDevice}, groups::Dims{3}, items::Dims{3}, args::Tuple; kwargs...)
    isempty(kwargs) || throw(ArgumentError("WebGPU kernels take no launch keywords, got $(keys(kwargs))"))
    d = k.backend
    # A `Buffer` or `GPURef` is the array over its region, as in `dispatch!`.
    args = Mantle.argmap(Mantle.storage, args)
    all_args = (k.kern, map(a -> KI.argconvert(d, a), args)...)
    # Lava lowers KernelAbstractions' indices from a one-dimensional workgroup: the
    # local index is the x id, and the workgroup's shape is KA's iteration space,
    # in the context argument. Plain KernelInterface kernels read all three ids.
    linear = false
    if first(args) isa KA.CompilerMetadata
        items = (prod(items), 1, 1)
        groups = kagrid(d, (prod(groups),))
    else
        groups, linear = kigrid(d, groups)
    end
    capture = get(task_local_storage(), capture_compute_pipelines, nothing)
    if capture !== nothing && capture[1] === d
        # Adapted arguments are values. Pipeline compilation uses their types,
        # so the builds can run later without touching the original buffers.
        let f = k.kern, dispatch_items = items, dispatch_linear = linear
            push!(capture[2], () -> pipeline!(d, f, all_args, dispatch_items; linear=dispatch_linear, background=true))
        end
        return nothing
    end
    pipeline, layout = pipeline!(d, k.kern, all_args, items; linear)
    cmd = Dict{String, Any}("op" => "dispatch", "pipeline" => pipeline, "groups" => collect(groups),
                            "args" => d.args)
    enqueue!(d, cmd, packargs(layout, all_args))
    return nothing
end

# ── Mantle's pool and graph ──────────────────────────────────────────────────
#
# Verbs only, as on ROCm: core decides the schedule, liveness, placement and the
# pool. A plan is walked every run (`recordsplans` is false): each dispatch is
# core's `Launch`, the same `KI.launch` an eager call makes. WebGPU orders the
# dispatches that share a writable buffer itself, so there are no barriers to
# emit (`needs_transition(::WebGPUAPI, …)` is false).

Mantle.pool(d::WebGPUDevice) = d.pool
Mantle.accesscache(d::WebGPUDevice) = d.accesses
Mantle.ledger(d::WebGPUDevice) = d.ledger
Mantle.devicebuffertype(::WebGPUDevice, ::Type{T}, N::Int) where {T} = Lava.HeapDeviceArray{T, N}
Mantle.argtype(d::WebGPUDevice, @nospecialize(y)) = Core.Typeof(KI.argconvert(d, y))
Mantle.isdevicearray(::Lava.HeapDeviceArray) = true
Mantle.isdevicearray(::WebGPUArray) = true
# A heap offset is an address: integers computed from it reach the heap intrinsics.
Mantle.devicepointer(::Type{<:Lava.HeapPtr}) = true

# The typed heap load takes an address split across two integer arguments.
# The access walk must retain the read when a large generated load is invoked
# as its own function with no pointer-typed parameter.
Mantle.argument_usage(::Type{typeof(Lava.heapread)}, ::Type{<:Tuple{Type,UInt32,UInt32}}) =
    (Mantle.NOTOUCH, Mantle.READ, Mantle.READ)

# Lava's interpreter, as on Vulkan: the WebGPU target changes the code Lava emits,
# not the method table a kernel is inferred through.
Mantle.kernelinterpreter(::WebGPUDevice, kernel, tt) = Lava.kernelinterpreter(kernel, tt)
Mantle.kernelinterpreter(::WebGPUDevice, kernel, tt, threads::Integer) =
    Lava.kernelinterpreter(kernel, tt; workgroup_size = (Int(threads), 1, 1))
Mantle.inferring(f, ::WebGPUDevice) = @lock Lava.INFERENCE_LOCK f()

"""
What Lava's heap intrinsics do to the heap word they are handed (`Lava.heapload`
and its kin, `device/heap.jl` in Lava). The word is computed from a `HeapPtr`, so
it leads back to the argument the pointer came from.
"""
function Mantle.intrinsic_usage(::WebGPUAPI, name::Symbol)
    s = String(name)
    (s == "_lava_wgpu_heapload" || s == "_lava_wgpu_atomic_load") && return Mantle.READ
    # A packed store preserves neighbouring bytes with atomics but does not
    # read the destination element or carry its old value across iterations.
    s in ("_lava_wgpu_heapstore", "_lava_wgpu_atomic_store", "_lava_wgpu_atomic_storepart") &&
        return Mantle.WRITE
    startswith(s, "_lava_wgpu_atomic_") && return Mantle.ATOMIC
    return nothing
end

# Every heap store takes the heap and the word, then what it stores.
Mantle.intrinsic_address(::WebGPUAPI, name::Symbol) =
    name in (:_lava_wgpu_heapstore, :_lava_wgpu_atomic_store, :_lava_wgpu_atomic_storepart) ? 2 : 0

# ── allocation ──
#
# A pool block is a range of the heap. No usage flags or memory types: every block
# hosts every request.

const HeapKinds = Union{Mantle.Buffers, Mantle.Images, Mantle.Persistent}

Mantle.constraintof(::WebGPUDevice, ::Union{HeapKinds, Mantle.Readback}, ts) = nothing
Mantle.compatible(::WebGPUDevice, blk, req) = true
Mantle.mergeconstraints(::WebGPUDevice, kind, a, b) = nothing

Mantle.rawalloc(d::WebGPUDevice, ::HeapKinds, bytes::Int, constraint) =
    HeapBlock(d, heaprange!(d, bytes)..., heapbytes(bytes))

"""
A readback block: its range of the heap, where core's copy kernel stages each
readback, and a buffer of the page the host can map (`MAP_READ`), which a run
copies the stagings into ([`mirrorcopies`](@ref)). A buffer copy moves whole words
from a word; the kernel takes a source at any alignment.
"""
struct ReadbackBlock
    block::HeapBlock
    mirror::Int
end

"""The heap range of a pool block."""
heapblock(b::HeapBlock) = b
heapblock(b::ReadbackBlock) = b.block

function Mantle.rawalloc(d::WebGPUDevice, ::Mantle.Readback, bytes::Int, constraint)
    blk = HeapBlock(d, heaprange!(d, bytes)..., heapbytes(bytes))
    id = lock(() -> (d.nbuffers += 1), d.lock)
    post(d, "createReadback", d.id, id, blk.nbytes)
    return ReadbackBlock(blk, id)
end
function Mantle.rawfree(d::WebGPUDevice, rb::ReadbackBlock)
    Mantle.rawfree(d, rb.block)
    post(d, "destroyBuffer", d.id, rb.mirror)
    return nothing
end

# A heap offset is what a kernel holds as a pointer (`Lava.HeapPtr`).
Mantle.deviceaddress(::WebGPUDevice, blk::Union{HeapBlock, ReadbackBlock}) = address(heapblock(blk))

"""A `KI.allocate`d array, or `nothing` when no free range of a heap holds it."""
function Mantle.tryallocate(d::WebGPUDevice, ::Type{T}, dims::Dims) where {T}
    n = Mantle.checkedbytes(T, dims)
    heapbytes(n) <= heaproom(d) || return nothing
    return WebGPUArray{T}(d, dims)
end

# Core frees a block only when no region in it is live and the device is done
# with them, so the range goes back to the heap at once.
Mantle.rawfree(d::WebGPUDevice, blk::HeapBlock) =
    lock(() -> release!(d.allocators[blk.heap + 1], blk.offset, blk.nbytes), d.lock)

"""
The budget the pool's blocks share (core subtracts what they reserve): the heaps the
device can grow to, less what arrays outside the pool (`KI.allocate`) hold. WebGPU
does not tell the GPU's memory; a heap the GPU has no room for fails in the page.
"""
Mantle.capacity(d::WebGPUDevice) = d.maxheaps * d.maxheapsize - d.ledger.bytes[]

"""Bytes no range of any heap is given to."""
heapfree(d::WebGPUDevice) = lock(() -> sum(freebytes, d.allocators), d.lock)

"""The longest range a heap holds, or can hold once grown or added."""
function heaproom(d::WebGPUDevice)
    lock(d.lock) do
        length(d.heaps) < d.maxheaps && return d.maxheapsize - HEAP_ALIGN
        return maximum(h -> max(maximum(length, h.free; init = 0), d.maxheapsize - tailstart(h)), d.allocators)
    end
end

Mantle.maxalloc(d::WebGPUDevice) = d.maxheapsize - HEAP_ALIGN
# A block is only a heap range and the heaps grow on demand, so small blocks cost
# nothing and keep the heaps (and an export's) close to the bytes in use.
Mantle.blocksize(d::WebGPUDevice) = min(d.maxheapsize ÷ 8, 1 << 20)

# A pool block occupies one contiguous range of one WebGPU heap. Report that
# limit to placement so it can split an arena across several blocks.
function Mantle.arenaroom(p::Mantle.Pool, d::WebGPUDevice, kind)
    lock(p.lock) do
        span = heaproom(d)
        grow = span >= Mantle.blocksize(d) ? span : 0
        return max(Mantle.arenaof(p, kind).bytes, Mantle.largestfree(p, kind), grow)
    end
end

# Every heap is one of the GPU's buffers; together they are what the device uses.
function Mantle.probe_device_memory_budget(d::WebGPUDevice)
    total = lock(() -> sum(h -> h.size, d.allocators), d.lock)
    budget = d.maxheaps * d.maxheapsize
    return [(heap = 0, device_local = true, size = budget, budget, usage = total - heapfree(d))]
end

# The browser keeps its own shader cache.
Mantle.save_pipeline_cache!(::WebGPUDevice) = nothing

# ── the timeline ──

"""
The token covering everything sent so far: the last submission, or the open batch's
when it holds work, which is one past every submission made (`issued`) until the
batch is submitted.
"""
Mantle.fence(d::WebGPUDevice) = lock(() -> UInt64(d.submissions + !isempty(d.batch)), d.lock)
Mantle.passed(d::WebGPUDevice, f) = UInt64(f) <= d.completed
# The open batch's token counts as issued: the wait for it submits the batch.
Mantle.issued(d::WebGPUDevice) = Mantle.fence(d)
# The page reports only that all submitted work is done.
Mantle.awaittoken!(d::WebGPUDevice, ::UInt64) = KI.synchronize(d)
# Core's `flush!` waits. Waiting without submitting the open batch would return
# before its work ran.
Mantle.flush!(d::WebGPUDevice) = KI.synchronize(d)
Mantle.awaitwrites(d::WebGPUDevice) = KI.synchronize(d)

# ── regions as arrays ──

"""A borrowed `WebGPUArray` over `a`'s region: what a launch, a broadcast or a copy uses."""
Mantle.deviceview(::WebGPUDevice, a::Mantle.DeviceArray{T, N}) where {T, N} =
    borrowed(heapblock(Mantle.memoryof(a)), T, size(a), Mantle.offset(a))

"""A placed transient's slice of its arena. Built once; core's `storage(::TransientBuffer)` returns it."""
Mantle.deviceslice(::WebGPUDevice, ::Type{T}, dims::Dims, blk::HeapBlock, offset::Int) where {T} =
    borrowed(blk, T, dims, offset)

# Heap ranges start at `HEAP_ALIGN`, so a transient does too.
Mantle.alignment(::WebGPUDevice, ::Mantle.TransientBuffer) = HEAP_ALIGN

# ── moving bytes ──

function Mantle.upload!(d::WebGPUDevice, a::Mantle.DeviceArray{T}, first::Integer, data::Vector{T}) where {T}
    copyto!(Mantle.deviceview(d, a), Int(first), data, 1, length(data))
    return a
end
# `Vector{T}`, not `collect`: of a static vector that is a sized wrapper, which is no `Array`.
Mantle.upload!(d::WebGPUDevice, a::Mantle.DeviceArray{T}, first::Integer, data::AbstractVector) where {T} =
    Mantle.upload!(d, a, first, Vector{T}(data))

# A read of the heap is ordered after every submission before it.
Mantle.download(d::WebGPUDevice, a::Mantle.DeviceArray) = Array(Mantle.deviceview(d, a))

function Mantle.readscalar(d::WebGPUDevice, a::Mantle.DeviceArray{Int32})
    v = Mantle.deviceview(d, a)
    bytes = readheap(d, heapindex(v), heapoffset(v), sizeof(Int32); synchronize = true)
    return only(reinterpret(Int32, bytes))
end

# ── readbacks ──
#
# Core's copy kernel moves a readback's source into its staging, a heap range of a
# `ReadbackBlock`, at any alignment. The run then copies the staging into the
# block's mirror, which the host maps, in the same submission
# (`mirrorreadbacks!`); a fetch only maps it.

"""The copies of a plan's readback stagings into their mirrors, as batch or recording commands."""
function mirrorcopies(d::WebGPUDevice, pl::Mantle.Plan)
    cmds = Dict{String, Any}[]
    for r in pl.graph.readbacks
        store = r.buffer.store
        nbytes = sizeof(store)
        nbytes == 0 && continue
        rb = Mantle.memoryof(store)::ReadbackBlock
        push!(cmds, Dict{String, Any}("op" => "copy", "src" => heapbuffer(d, rb.block.heap),
                                      "srcoffset" => rb.block.offset + Mantle.offset(store),
                                      "dst" => rb.mirror, "dstoffset" => Mantle.offset(store),
                                      "size" => cld(nbytes, 4) * 4))
    end
    return cmds
end

"""A finished readback, mapped from its block's mirror: no submission."""
function Mantle.readbackdata(d::WebGPUDevice, store::Mantle.DeviceArray{T}) where {T}
    out = Array{T}(undef, size(store))
    nbytes = sizeof(store)
    nbytes == 0 && return out
    rb = Mantle.memoryof(store)::ReadbackBlock
    bytes = received(call(d, "readMapped", d.id, rb.mirror, Mantle.offset(store), cld(nbytes, 4) * 4))
    GC.@preserve out bytes unsafe_copyto!(Ptr{UInt8}(pointer(out)), pointer(bytes), nbytes)
    return out
end

function Mantle.devicecopy!(d::WebGPUDevice, dst::Mantle.DeviceArray{T}, src::Mantle.DeviceArray{T},
                            n::Integer) where {T}
    copyto!(Mantle.deviceview(d, dst), 1, Mantle.deviceview(d, src), 1, Int(n))
    return dst
end

# ── what a dispatch compiles to ──

"""
One compiled dispatch: the page's pipeline, its argument layout, and the launch
geometry, worked out once at `Pipelines` time. Its arguments are packed when it is
recorded, into the plan's argument memory at `argoff`, or when a walked plan calls
it. `args` stays the graph's arguments, resolved at each pack, so a pack after a
move sees the new storage. Untyped fields, as Vulkan's `LavaDispatch`: typed on the
arguments, everything that handles one compiled again for every kernel.
"""
struct WebGPUDispatch
    dev::WebGPUDevice
    pipeline::Int
    layout::Lava.PushConstantInfo
    kernel::Any
    # A `@kernel`'s iteration context, the first argument after the function;
    # `nothing` for a plain KernelInterface kernel, which has none.
    ctx::Any
    args::Tuple
    groups::Dims{3}
    items::Dims{3}
    argoff::Int
    count::Union{Nothing,Mantle.DeviceRange}
end

Mantle.argsize(d::WebGPUDispatch) = argblockbytes(d.layout) + (d.count === nothing ? 0 : 8)
Mantle.indirectindex(::WebGPUDispatch) = 0
Mantle.workgroupsize(d::WebGPUDispatch) = UInt32(prod(d.items))

"""The dispatch's arguments as the kernel takes them, the graph's resolved now."""
function launchargs(cd::WebGPUDispatch)
    d = cd.dev
    adapted = Mantle.argwise(a -> KI.argconvert(d, Mantle.resolve(d, a)), cd.args)
    return cd.ctx === nothing ? (cd.kernel, adapted...) : (cd.kernel, cd.ctx, adapted...)
end

dispatchcommand(cd::WebGPUDispatch, args::Int) =
    Dict{String, Any}("op" => "dispatch", "pipeline" => cd.pipeline, "groups" => collect(cd.groups),
                      "args" => args)

# Walked: packed now, into the open batch.
function (cd::WebGPUDispatch)()
    prod(cd.groups) == 0 && return nothing
    enqueue!(cd.dev, dispatchcommand(cd, cd.dev.args), packargs(cd.layout, launchargs(cd)))
    return nothing
end

"""
    compile_dispatch(compile, dispatch, argoff, indirect) -> WebGPUDispatch

The pipeline and launch geometry of `dispatch`, as an eager launch would work them
out: a `@kernel` through its launch shape (one-dimensional workgroups, as
`KI.launch` gives Lava's KernelAbstractions lowering), a plain kernel through
KernelInterface's extents. A call goes to core's `bake`, and so does a
`DeviceRange` without a ceiling, whose count is read on the host while walking
the plan. A recorded, gated 1-D range can resolve its count on the device.
"""
function Mantle.compile_dispatch(c::Mantle.Compile{WebGPUDevice}, d::Mantle.Dispatch,
                                 argoff::Int, indirect::Int)
    dev = c.graph.dev
    Mantle.iscall(d) && return Mantle.bake(c, d)
    d.ndrange isa Mantle.DeviceRange && d.ndrange.max === nothing && return Mantle.bake(c, d)
    raw = Mantle.argwise(a -> Mantle.resolve(dev, a), d.args)
    adapted = Mantle.argwise(a -> KI.argconvert(dev, a), raw)
    nd = Mantle.dispatchrange(d.ndrange)
    if Mantle.buildskernel(d.kernel, dev)
        obj = Mantle.kernelfor(d, dev)
        group = Mantle.callgroup(obj, d.group)
        shape = Mantle.launchshape(obj, nd, group)
        f = obj.f
        ctx = d.ndrange isa Mantle.DeviceRange ? shape.ctx : webgpu_ka_context(obj, shape.ndrange, shape.iterspace)
        items = (Mantle.groupthreads(shape), 1, 1)
        groups = kagrid(dev, size(KA.blocks(shape.iterspace)))
        linear = false
        all_args = (f, ctx, adapted...)
    else
        kern = Mantle.kikernel(d.kernel, dev, raw)
        items, groups = Mantle.ki_launch_extents(kern, nd, d.group)
        groups, linear = kigrid(dev, groups)
        f, ctx = d.kernel, nothing
        all_args = (f, adapted...)
    end
    maxgroups = limit(dev, "maxComputeWorkgroupsPerDimension")
    all(<=(maxgroups), groups) || throw(ArgumentError(
        "dispatch!: $(groups) workgroups of $(items) invocations; a WebGPU dispatch has at most " *
        "$maxgroups workgroups per dimension"))
    batch = get(task_local_storage(), Mantle.buildpasspipelines!, nothing)
    batch !== nothing && batch.device !== dev && (batch = nothing)
    pipeline, layout = pipeline!(dev, f, all_args, items; linear, batch)
    count = d.ndrange isa Mantle.DeviceRange && get(dev.info, "countedGates", false) &&
            groups[2] == groups[3] == 1 && eltype(d.ndrange.count) in (Int32, UInt32) &&
            length(dev.heaps) + 2 <= limit(dev, "maxStorageBuffersPerShaderStage") ? d.ndrange : nothing
    return WebGPUDispatch(dev, pipeline, layout, f, ctx, d.args, groups, items, argoff, count)
end

# ── recordings ──
#
# A plan's recording is a list of commands the page keeps (`record`) and encodes
# into one command buffer per run (`replay`); a WebGPU command buffer is used once.
# The commands bind the plan's argument memory, a buffer of the page that holds
# every dispatch's argument block, packed once when recording. A `resize!` that
# moves a buffer patches the pointers packed to it (core's `notify_move!`), in the
# host copy and in the page's buffer, in front of the next replay.

"""
    WebGPUArgs

A plan's argument memory: a buffer of the page bound as every recorded dispatch's
arguments (binding 1, at the dispatch's offset), and its host copy, which core packs
and patches through `ArgMemory.ptr`.
"""
struct WebGPUArgs
    dev::WebGPUDevice
    id::Int
    host::Vector{UInt8}
end

"""
`(store, address, ptr)` for a plan's `nbytes` of argument blocks. The page's buffer
has a binding window more, as binding 1 covers `ARGS_WINDOW` bytes from the last
block's offset. Kernels reach it by binding, not address: the address is 0.
"""
function Mantle.argbytes(d::WebGPUDevice, nbytes::Int)
    id = lock(() -> (d.nbuffers += 1), d.lock)
    post(d, "createBuffer", d.id, id, nbytes + ARGS_WINDOW)
    a = WebGPUArgs(d, id, zeros(UInt8, nbytes))
    return a, UInt64(0), pointer(a.host)
end

# The page frees a destroyed buffer once the submissions using it are done.
Mantle.retire!(::Mantle.Pool, d::WebGPUDevice, a::WebGPUArgs) = (post(d, "destroyBuffer", d.id, a.id); nothing)

"""
The emitter of a run: of its front (host stores and patches) in front of a
recording, or of the whole walk of an unrecorded plan. Host stores are writes in
the open batch, which the run's submission carries, so a run is one submission.
"""
struct WebGPURun
    dev::WebGPUDevice
end

Mantle.openrun(d::WebGPUDevice, ::Mantle.Plan) = WebGPURun(d)
Mantle.abandonrun!(::WebGPUDevice, ::WebGPURun) = nothing
Mantle.emitupdate!(e::WebGPURun, pl::Mantle.Plan, ::Mantle.PassPlan) =
    (Mantle.landstores!(Mantle.StoreEmitter(e), pl.hostwritten); nothing)
Mantle.emitdispatch!(::WebGPURun, d, ::AbstractString) = (d(); nothing)
Mantle.emitloophead!(::WebGPURun, ::Mantle.Plan, ::AbstractUnitRange) = nothing

# Walked passes read their gate in queue order. Recorded passes encode an
# indirect dispatch and resolve the flag at replay.
function Mantle.withpredicate(f, e::WebGPURun, (pred, i)::Tuple{Any, Int})
    gate = Mantle.storage(pred)
    bytes = readheap(e.dev, heapindex(gate), heapoffset(gate) + i * sizeof(Mantle.Predicate),
                     sizeof(Mantle.Predicate); synchronize = true)
    iszero(only(reinterpret(Mantle.Predicate, bytes)).go) && return nothing
    return f()
end

"""`n` host bytes at `p` to byte `offset` of array `a`, as a write of the run's batch."""
function storeheap!(e::WebGPURun, a::WebGPUArray, offset::Int, p::Ptr{Cvoid}, n::Int)
    bytes = Vector{UInt8}(undef, n)
    GC.@preserve bytes unsafe_copyto!(pointer(bytes), convert(Ptr{UInt8}, p), n)
    writeheap!(e.dev, heapindex(a), heapoffset(a) + offset, bytes)
    return nothing
end
Mantle.storebytes!(e::WebGPURun, store::Mantle.DeviceArray, offset::Int, p::Ptr{Cvoid}, n::Int) =
    storeheap!(e, Mantle.deviceview(e.dev, store), offset, p, n)
Mantle.storebytes!(e::WebGPURun, t::Mantle.TransientBuffer, offset::Int, p::Ptr{Cvoid}, n::Int) =
    storeheap!(e, Mantle.storage(t), offset, p, n)

"""A patch of a plan's argument memory: into the host copy and the page's buffer, in front of the replay."""
function Mantle.emitinline!(::WebGPURun, am::Mantle.ArgMemory{WebGPUArgs}, off::Int,
                            p::Ptr{Cvoid}, n::Int)
    unsafe_copyto!(am.ptr + off, convert(Ptr{UInt8}, p), n)
    a = am.store
    post(a.dev, "writeBuffer", a.dev.id, a.id, off, a.host[off + 1:off + n])
    return nothing
end

"""The commands of one recorded piece, collected by the plan's walk."""
mutable struct WebGPURecorder
    plan::Mantle.Plan
    passes::UnitRange{Int}
    commands::Vector{Dict{String, Any}}
    gate::Union{Nothing,NTuple{2,Int}}
end

"""A recorded piece, kept by the page under `id`."""
struct WebGPURecording
    dev::WebGPUDevice
    id::Int
end

Mantle.recordsplans(::WebGPUDevice) = true
# A profiled plan is walked: a replay has no pass walk to time.
Mantle.recordsprofiled(::WebGPUDevice) = false

"""Whether a declared dispatch has a fixed launch ceiling for replay."""
recordabledispatch(d::Mantle.Dispatch) = !(d.ndrange isa Mantle.DeviceRange && d.ndrange.max === nothing)
recordabledispatch(d) = true
Mantle.recordspass(::WebGPUDevice, p::Mantle.Pass) =
    (p.kind === :compute || (p.kind === :update && p.predicate === nothing)) &&
    all(recordabledispatch, p.dispatches) &&
    (p.predicate === nothing || all(d -> d isa Mantle.Dispatch && !Mantle.iscall(d), p.dispatches))

function Mantle.openrecording(d::WebGPUDevice, pl::Mantle.Plan, passes::AbstractUnitRange)
    Mantle.recordable(d, pl) || return nothing
    return WebGPURecorder(pl, first(passes):last(passes), Dict{String, Any}[], nothing)
end

function Mantle.withpredicate(f, e::WebGPURecorder, (pred, i)::Tuple{Any,Int})
    gate = Mantle.storage(pred)
    previous = e.gate
    e.gate = (heapindex(gate), heapoffset(gate) + i * sizeof(Mantle.Predicate))
    try
        return f()
    finally
        e.gate = previous
    end
end

"""Pack `cd`'s arguments into the plan's argument memory, noting its heap pointers for move patches."""
function Mantle.emitdispatch!(e::WebGPURecorder, cd::WebGPUDispatch, name::AbstractString)
    prod(cd.groups) == 0 && return nothing
    am = e.plan.args::Mantle.ArgMemory{WebGPUArgs}
    block = am.ptr + cd.argoff
    ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), block, 0, Mantle.argsize(cd))
    GC.@preserve am packargs!(block, Mantle.PatchSite(e.plan, am, am.ptr), cd.layout, launchargs(cd))
    cmd = dispatchcommand(cd, am.store.id)
    cmd["argoffset"] = cd.argoff
    cmd["name"] = String(name)
    e.gate === nothing || (cmd["gate"] = collect(e.gate))
    if e.gate !== nothing && cd.count !== nothing
        range = cd.count
        count = Mantle.resolve(cd.dev, range.count)
        checkbounds(count, range.at)
        offset = heapoffset(count) + (range.at - 1) * sizeof(eltype(count))
        ptr = Lava.HeapPtr{eltype(count)}(UInt32(offset), UInt32(heapindex(count)))
        # Store the counter address with the other recorded pointers, so a
        # move of its buffer updates the gate along with the dispatch.
        word = argblockbytes(cd.layout)
        GC.@preserve am begin
            slot = block + word
            Mantle.storebits!(slot, ptr)
            Mantle.notepacked!(Mantle.PatchSite(e.plan, am, am.ptr), typeof(ptr), slot)
        end
        cmd["counter"] = [cd.argoff + word, prod(cd.items), range.max, Int(eltype(count) === Int32)]
    end
    push!(e.commands, cmd)
    return nothing
end

# WebGPU orders the dispatches of a submission that share a writable buffer.
Mantle.emitloophead!(::WebGPURecorder, ::Mantle.Plan, ::AbstractUnitRange) = nothing

"""
Hand the piece to the page. The last piece ends with the readbacks' mirror copies.
The packed arguments go first, ahead of the first replay; a re-recording's are
written behind the replays already submitted, which WebGPU completes first.
"""
function Mantle.closerecording!(e::WebGPURecorder, pl::Mantle.Plan)
    d = pl.graph.dev
    last(e.passes) == length(pl.passes) && append!(e.commands, mirrorcopies(d, pl))
    am = pl.args
    if am !== nothing
        a = am.store::WebGPUArgs
        post(d, "writeBuffer", d.id, a.id, 0, a.host)
    end
    id = lock(() -> (d.nbuffers += 1), d.lock)
    post(d, "record", d.id, id, e.commands)
    return WebGPURecording(d, id)
end

Mantle.release!(r::WebGPURecording) = (post(r.dev, "forget", r.dev.id, r.id); nothing)

const DispatchSample = @NamedTuple{name::String, pipeline::Int, ns::Union{Nothing,Float64}}

"""Run `f` and return its result and GPU timestamps for recorded dispatches it submits on `d`.

Each measured dispatch runs in its own compute pass. The replay waits for query
readback, so use ordinary replays to measure end-to-end throughput.
"""
function profiledispatches(f, d::WebGPUDevice)
    "timestamp-query" in d.info["features"] || throw(ArgumentError("WebGPU timestamp queries are unavailable"))
    samples = DispatchSample[]
    result = task_local_storage(f, profiledispatches, (d, samples))
    return (; result, samples)
end

"""
Replay recorded pieces in order, after the open batch of pending launches and
host stores. A loop body's pieces appear once per iteration (core's
`submissionbatches`). The browser splits long replays across command buffers.
"""
function Mantle.submitrecording!(d::WebGPUDevice, pieces::Union{Tuple{WebGPURecording}, Vector{WebGPURecording}}, _)
    commands, args = takebatch!(d)
    recids = [r.id for r in pieces]
    capture = get(task_local_storage(), profiledispatches, nothing)
    if capture !== nothing && capture[1] === d
        rows = call(d, "profileReplay", d.id, recids, commands, d.args, args)
        for row in rows
            push!(capture[2], (name = row["name"], pipeline = row["pipeline"], ns = row["ns"]))
        end
    else
        post(d, "replay", d.id, recids, commands, d.args, args)
    end
    submitted!(d)
    return nothing
end

"""
A run's end, one submission: the open batch (launches made before the run, then
the run's host stores), then the recording, or for a walked plan the batch the
walk filled and the readbacks' mirror copies.
"""
function submitrun!(d::WebGPUDevice, pl::Mantle.Plan)
    if pl.recording === nothing
        foreach(cmd -> enqueue!(d, cmd), mirrorcopies(d, pl))
        foreach(s -> queue_canvas_present!(d, s.win), pl.graph.surfaces)
        submitbatch!(d)
    else
        Mantle.submitplan!(d, pl, nothing, WebGPURecording)
    end
    return Mantle.fence(d)
end
Mantle.closerun!(d::WebGPUDevice, pl::Mantle.Plan, ::Union{WebGPURun, Nothing}) = submitrun!(d, pl)

include("graphics.jl")
include("export.jl")

function __init__()
    # A browser device needs an explicit session or Electron window. Listing
    # available backends only reports a default that the caller already made.
    Mantle.register_backend!(; name = :webgpu, priority = 20) do
        d = Mantle.existingdefault(WebGPUAPI())
        d !== nothing && !Mantle.retired(d) && isopen(d.session) ? d : nothing
    end
end

end
