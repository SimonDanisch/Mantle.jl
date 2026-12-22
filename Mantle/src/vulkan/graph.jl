# Graph, plan and pass machinery for the Vulkan backend. From Lava it uses only
# the compiler: `lava_compile_gpu_from_job`, `LavaGPUKernel`, the SPIR-V module.

# Transients never outlive a plan; the barrier at the head of every recording
# ([`headbarrier!`](@ref)) orders one plan's reads before the next plan's writes.
pool(d::LavaDevice) = d.pool

# `invokelatest` so inference records no backedge from `Device(VulkanAPI())`, which
# every Lava operation reaches, to the constructor: invalidating the constructor
# (loading GLMakie does) would re-infer the whole package on the next GPU call (~41 s).
function makedevice(::VulkanAPI, select, debug::DebugConfig)
    dev = Base.invokelatest(LavaDevice; select, debug)::LavaDevice
    # What attached, not what was asked: a run without GPU-AV reads like a clean run.
    debug.gpu_av && !dev.gpu_assisted && @warn "GPU-AV was requested but did NOT attach " *
        "(gpu_assisted=false): a clean run now means the instrument was off, not that there " *
        "is no fault. Check VK_EXT_validation_features + VK_LAYER_KHRONOS_validation on this " *
        "loader/driver."
    return dev
end

precompile_constructor_signatures(::Type{LavaDevice}) =
    (Tuple{typeof(Core.kwcall), NamedTuple{(:select, :debug), Tuple{Nothing, DebugConfig}}, Type{LavaDevice}},)

build_accel!(f, d::LavaDevice) = build_accel!(f, d.default_bq)


"""
    capacity(device) -> Int

Bytes a placement may use: the `VK_EXT_memory_budget` budget summed over
device-local heaps, which excludes what other processes hold. Without the
extension it is the heap size, an upper bound.
"""
function capacity(dev::LavaDevice)
    heaps = probe_device_memory_budget(dev)
    total = 0
    for h in heaps
        h.device_local || continue
        total += h.budget > 0 ? h.budget : h.size
    end
    total
end

# A device is its own KernelAbstractions backend and launches on its default
# channel; a channel from `allocate_batch_queue!` is one too. Core's `crosswaits!`
# orders buffers shared between channels with timeline-semaphore waits.

h264decoder(dev::LavaDevice, paramnals::AbstractVector{UInt8}; kw...) =
    VideoDecode.H264Decoder(dev, paramnals; kw...)
supports_float64(::LavaDevice) = true
supports_hwtlas(dev::LavaDevice) = dev.ray_query_available

# Lifecycle verbs (`runtime/lifecycle.jl`) over the device's validation ring,
# submission counter and lost flag.

validating(dev::LavaDevice) = dev.validating

validationmessages!(dev::LavaDevice) =
    (msgs = get_validation_messages(dev); empty!(dev.validation.messages); msgs)

# Counts every `vkQueueSubmit2` on any of the device's queues.
submissions(dev::LavaDevice) = dev.diag.flush_counter[]

# Retirement is the lost flag, which `vk_free!` and the other finalizers check
# (see `mark_device_lost!`).
retire!(dev::LavaDevice) = mark_device_lost!(dev)
retired(dev::LavaDevice) = device_lost(dev)

# The same physical device, by its enumeration index, which a new instance keeps; the
# pipeline cache is saved and the pool released while `dev` still owns them.
function remakedevice(dev::LavaDevice, debug::DebugConfig)
    select = findfirst(pd -> pd.vks == dev.physical_device.vks,
                       unwrap(VK.enumerate_physical_devices(dev.instance)))
    save_pipeline_cache!(dev)
    destroy_pool!(dev)
    return makedevice(VulkanAPI(), select, debug)
end

# Bypasses the pool and returns `nothing` on refusal; `try_vk_alloc` discards the
# refused `vkCreateBuffer`'s validation messages.
function tryallocate(dev::LavaDevice, ::Type{T}, dims::Dims{N}) where {T,N}
    buf = try_vk_alloc(dev.default_bq, max(checkedbytes(T,dims),16))
    buf isa AllocFailure && return nothing
    return LavaArray{T,N}(GPUArrays.DataRef(vk_free!, buf), dims)
end

# Persistent `Buffer` and `GPURef` are core types over regions of the same pool
# as transients; this file supplies the Vulkan primitives.

extrausage(::Type{DrawIndirectCommand}) = UInt32(VK.BUFFER_USAGE_INDIRECT_BUFFER_BIT)
# `repeat!`'s per-iteration flags, read by `vkCmdBeginConditionalRenderingEXT`.
extrausage(::Type{Predicate}) = UInt32(VK.BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT)
# Boxes a kernel writes and an acceleration-structure build reads: see
# `build_blas_aabb(ctx, ::LavaArray{AABB,1})`.
extrausage(::Type{AABB}) = AS_INPUT_USAGE

# Conditional rendering is optional; without it `repeat!` must refuse the graph
# rather than run every iteration.
supportspredicate(d::LavaDevice) = d.conditional_rendering_available

# The kernel cache is Lava's; forwarded so callers need not name Lava.
kernelcompiles(::LavaDevice) = compile_stats()
resetkernelcompiles!(::LavaDevice) = reset_compile_stats!()
kerneloverlays(::LavaDevice) = Lava.lava_method_table
bufferusage(::LavaDevice, ::Type{T}) where {T} = extrausage(T)

# Vulkan index buffers need `INDEX_BUFFER_BIT` at allocation; core's default, a
# plain `Buffer`, suffices for Metal.
Mantle.indexbuffer(dev::LavaDevice, indices::AbstractVector{UInt32}) =
    alloc_index_buffer(dev.default_bq, indices)

rawalloc(dev::LavaDevice, ::Persistent, bytes::Int, usage) =
    rawalloc(dev, Buffers(), bytes, usage)
constraintof(::LavaDevice, ::Persistent, ts) = UInt32(0)

devicename(d::LavaDevice) = d.device_name

# The timeline value after which a region retired now is free: the newest
# submission, since nothing is recorded and left unsubmitted.
fence(d::LavaDevice) = driver(d.default_bq).next_timeline

# The one completion predicate: `Pool` and plan argument memory ask the device
# rather than compare raw counters.
passed(bq::SubmitChannel{<:VulkanQueue}, v) = query_timeline(bq) >= v

passed(d::LavaDevice, f) = passed(d.default_bq, f)

# The device's timeline is its primary channel's; a kernel that threw is
# reported after the wait (`checkexceptions!`).
issued(d::LavaDevice) = issued(d.default_bq)
awaittoken!(d::LavaDevice, f::UInt64) = (awaittoken!(d.default_bq, f); checkexceptions!(d))

"""
    deviceview(dev, a::DeviceArray) -> LavaArray

A borrowed `LavaArray` over `a`'s region. Its `DataRef` releaser is a no-op, so
Mantle stays the owner.
"""
deviceview(::LavaDevice, a::DeviceArray{T,N}) where {T,N} =
    LavaArray{T,N}(copy(memoryof(a).ref), size(a); offset = offset(a))

# All a move asks of the backend; core's `notify_move!` does the rest. Typed on
# the block: a method generic in the memory would be ambiguous with core's
# region-address derivation. Image arenas have no addresses and never reach here.
deviceaddress(::LavaDevice, mem::BufferBlock) = UInt64(mem.address)

# A `Vector{T}` goes as it is; materialize packed and custom vectors as dense
# storage so they reach the transfer overload as well.
upload!(d::LavaDevice, a::DeviceArray{T}, first::Integer, data::Vector{T}) where {T} =
    (copyto!(deviceview(d, a), Int(first), data, 1, length(data)); a)
upload!(d::LavaDevice, a::DeviceArray{T}, first::Integer, data::AbstractVector) where {T} =
    upload!(d, a, first, Vector{T}(data))
download(d::LavaDevice, a::DeviceArray) = Array(deviceview(d, a))
devicecopy!(d::LavaDevice, dst::DeviceArray, src::DeviceArray,
                   n::Integer) =
    (copyto!(deviceview(d, dst), 1, deviceview(d, src), 1, Int(n)); dst)

# Render target accessors for an offscreen framebuffer; the window has its own.

target_view(fb::VulkanFramebuffer) = fb.color_view
target_image(fb::VulkanFramebuffer) = fb.color_image
target_extent(fb::VulkanFramebuffer) = (Int(fb.width), Int(fb.height))
target_format(fb::VulkanFramebuffer) = fb.color_format

loadop(::KeepOp) = VK.ATTACHMENT_LOAD_OP_LOAD
loadop(::DiscardOp) = VK.ATTACHMENT_LOAD_OP_DONT_CARE
loadop(::Clear) = VK.ATTACHMENT_LOAD_OP_CLEAR


# Core's `TransientImage` with this backend's types for its five backend-object
# parameters.
const VulkanTransientImage{T} = TransientImage{T,VK.Format,VK.ImageUsageFlag,VK.Image,
                                               NamedTuple{(:size, :alignment, :type_bits),
                                                          Tuple{Int,Int,UInt32}}}

# What Vulkan needs a storage-buffer binding aligned to, worst case.
alignment(::LavaDevice, ::TransientBuffer) = 256



imageusage(::LavaDevice, ::Type) = COLOR_USAGE
# Depth targets: the depth attachment bit, plus transfer-source and sampled so
# depth can be read back and sampled.
imageusage(::LavaDevice, ::Type{Float32}) = VK.IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                            VK.IMAGE_USAGE_TRANSFER_SRC_BIT |
                                            VK.IMAGE_USAGE_SAMPLED_BIT

# Derived from the portable `isdepth`, not the reverse.
aspect(x) = isdepth(x) ? VK.IMAGE_ASPECT_DEPTH_BIT : VK.IMAGE_ASPECT_COLOR_BIT

"""
    checkusage(ctx, fmt, usage) -> usage

Throw, naming the format and bit, when `fmt` lacks the feature for a requested
usage bit; `vkCreateImage` reports only `ERROR_FORMAT_NOT_SUPPORTED`. Depth
format support differs between drivers.
"""
function checkusage(ctx, fmt::VK.Format, usage::VK.ImageUsageFlag)
    props = VK.get_physical_device_format_properties(ctx.physical_device, fmt)
    have = props.optimal_tiling_features
    for (bit, feature, name) in
            ((VK.IMAGE_USAGE_COLOR_ATTACHMENT_BIT, VK.FORMAT_FEATURE_COLOR_ATTACHMENT_BIT, "COLOR_ATTACHMENT"),
             (VK.IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, VK.FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT, "DEPTH_STENCIL_ATTACHMENT"),
             (VK.IMAGE_USAGE_SAMPLED_BIT, VK.FORMAT_FEATURE_SAMPLED_IMAGE_BIT, "SAMPLED"),
             (VK.IMAGE_USAGE_STORAGE_BIT, VK.FORMAT_FEATURE_STORAGE_IMAGE_BIT, "STORAGE"),
             (VK.IMAGE_USAGE_TRANSFER_SRC_BIT, VK.FORMAT_FEATURE_TRANSFER_SRC_BIT, "TRANSFER_SRC"),
             (VK.IMAGE_USAGE_TRANSFER_DST_BIT, VK.FORMAT_FEATURE_TRANSFER_DST_BIT, "TRANSFER_DST"))
        (usage & bit) == bit && (have & feature) != feature &&
            error("$fmt cannot be used as $name on this device")
    end
    usage
end

# The driver half of `Transient.Image`: create the `VkImage` and query its
# memory requirements.

function makeimage(dev::LavaDevice, ::Type{T}, width::Int, height::Int,
                   srgb::Bool, usage::VK.ImageUsageFlag, source) where {T}
    ctx = dev
    fmt = pixelformat(VulkanAPI(), T; srgb)
    checkusage(ctx, fmt, usage)
    img = image_2d(ctx, width, height, fmt, usage)
    return VulkanTransientImage{T}(width, height, fmt, usage, img,
                                   image_requirements(ctx, img),
                                   typemax(Int), 0, nothing, nothing, source)
end

function remakeimage!(dev::LavaDevice, t::VulkanTransientImage)
    ctx = dev
    t.image = image_2d(ctx, t.width, t.height, t.format, t.usage)
    t.req = image_requirements(ctx, t.image)
    return t
end
resourcekind(::VulkanFramebuffer) = ImageKind()


Base.length(a::Attr) = length(a.resource)


"""
    storebytes!(e, target, off, p, n)

Record a store of `n` host bytes from `p` into `target` at `off`: inline with
`vkCmdUpdateBuffer` when allowed (at most 64 KiB, 4-byte aligned), otherwise
through submission-owned host-visible scratch. The destination is held until
completion; nothing is submitted early.
"""
function storebytes!(e::Emitter, target::Union{TransientBuffer,DeviceArray},
                     off::Int, p::Ptr{Cvoid}, n::Int)
    n == 0 && return nothing
    block = (target isa DeviceArray ? memoryof(target) : target.block)::BufferBlock
    dst = block.ref[]::VkManagedBuffer
    base = target isa DeviceArray ? offset(target) : target.offset
    dst_off = pool_offset(dst) + base + off
    if n <= 65536 && n % 4 == 0 && dst_off % 4 == 0
        VK.cmd_update_buffer(e.cmd, dst.buffer, UInt64(dst_off), UInt64(n), p)
        hold!(e, dst)
    else
        r = scratch!(e.owner, n, Readback())
        src = (memoryof(r)::BufferBlock).ref[]::VkManagedBuffer
        unsafe_copyto!(src.mapped_ptr + offset(r), Ptr{UInt8}(p), n)
        cmd_copy_buffer!(e, src, dst, n;
                         src_off = pool_offset(src) + offset(r), dst_off = dst_off)
    end
    return nothing
end


"""
    argbytes(dev, nbytes) -> (region, address, ptr)

A plan's argument bytes: a `Unified` (device-local, host-visible) region the
plan retires, with its device address and mapped host pointer.
"""
argbytes(dev::LavaDevice, nbytes::Int) = pooledargbytes(dev, nbytes)

"""The indirect command `off` bytes into a plan's argument region, as the
`LavaArray` a prepare kernel writes and `emit_dispatch!` reads."""
indirectslot(::LavaDevice, region::Region, off::Int) =
    LavaArray{UInt32,1}(copy((memoryof(region)::BufferBlock).ref), (3,);
                        offset = offset(region) + off)


"""
An image barrier with masks and layouts fixed at compile. The image is looked up
at record time, since a window's target is a different swapchain image each frame.
"""
struct ImageBarrier
    resource::Any
    old::VK.ImageLayout
    new::VK.ImageLayout
    src_stage::VK.PipelineStageFlag2
    src_access::VK.AccessFlag2
    dst_stage::VK.PipelineStageFlag2
    dst_access::VK.AccessFlag2
end

"""
    ImageBarrier(resource, t::Transition)

Stages and access ORed over everything `t` waits on, layouts from the states it
leaves and enters.
"""
function ImageBarrier(resource, t::Transition)
    be = VulkanAPI()
    ImageBarrier(resource,
        # A discarding destination starts from UNDEFINED; contents are dropped.
        discards(t.to) ? VK.IMAGE_LAYOUT_UNDEFINED :
                                layout(be, t.from, Src()),
        layout(be, t.to, Dst()),
        reduce(|, (stages(be, u, Src()) for u in t.waits)),
        reduce(|, (access(be, u, Src()) for u in t.waits)),
        stages(be, t.to, Dst()),
        access(be, t.to, Dst()))
end

"""
    emit_barrier!(emitter, what) -> Bool

Write one barrier into the emitter's command buffer and return whether one was
written. An `ImageBarrier` looks up its image now, a `_DependencyInfo` was built
at compile, and `nothing` writes none, which lets the GPU overlap the passes.
"""
emit_barrier!(::Emitter, ::Nothing) = false

function emit_barrier!(e::Emitter, dep::VK._DependencyInfo)
    VK._cmd_pipeline_barrier_2(e.cmd, dep)
    return true
end

function emit_barrier!(e::Emitter, b::ImageBarrier)
    barrier = VK._ImageMemoryBarrier2(
        b.old, b.new,
        VK.QUEUE_FAMILY_IGNORED, VK.QUEUE_FAMILY_IGNORED,
        target_image(b.resource),
        VK._ImageSubresourceRange(aspect(b.resource),
                                           UInt32(0), UInt32(1), UInt32(0), UInt32(1));
        src_stage_mask = b.src_stage, src_access_mask = b.src_access,
        dst_stage_mask = b.dst_stage, dst_access_mask = b.dst_access)
    VK._cmd_pipeline_barrier_2(e.cmd, VK._DependencyInfo([], [], [barrier]))
    return true
end

function Profiler(ctx, passes)
    n = length(passes)
    nslots = 2n
    info = VK.QueryPoolCreateInfo(VK.QUERY_TYPE_TIMESTAMP, UInt32(nslots))
    pool = VK.unwrap(VK.create_query_pool(ctx.device, info))
    period = Float64(VK.get_physical_device_properties(ctx.physical_device).limits.timestamp_period)
    period > 0 || error("this device reports timestampPeriod = 0, so it cannot time passes")
    Profiler(pool, period, nslots, [pp.pass.name for pp in passes],
             [Float64[] for _ in 1:n], [Float64[] for _ in 1:n], zeros(UInt64, n), false)
end


"""
    storage(t::TransientBuffer, block::BufferBlock) -> LavaArray

A borrowed `LavaArray` over `t`'s bytes in `block`. Its `DataRef` releaser is a
no-op, so Mantle stays the owner. Typed on the block: a
`storage(t::TransientBuffer{T})` method would overwrite core's, for Metal too.
"""
storage(t::TransientBuffer{T,N}, block::BufferBlock) where {T,N} =
    LavaArray{T,N}(copy(block.ref), size(t); offset = t.offset)

# Draw and dispatch arguments reach the shader through the `Adapt` rules, since
# they can be nested structs of arrays (work queues, BVHs). The conversion holds
# nothing; the plan holds every argument it names for its lifetime.


"""
    build_pass_barrier(g, ts) -> Union{Nothing,VK._DependencyInfo}

One global `VkMemoryBarrier2` per distinct hazard from core's
[`barrierhazards`](@ref), naming no buffer handle, since a recording cannot bake
a handle for anything that can move. Built once at compile with VK.jl's
non-allocating `_` structs. `nothing` when the pass waits for nothing, so
independent passes can overlap.
"""
function build_pass_barrier(g, ts::Vector{Transition})
    isempty(ts) && return nothing
    be = VulkanAPI()
    mem = VK._MemoryBarrier2[]
    for (waits, to) in barrierhazards(ts)
        push!(mem, VK._MemoryBarrier2(;
            src_stage_mask  = reduce(|, (stages(be, u, Src()) for u in waits)),
            src_access_mask = reduce(|, (access(be, u, Src()) for u in waits)),
            dst_stage_mask  = stages(be, to, Dst()),
            dst_access_mask = access(be, to, Dst())))
    end
    VK._DependencyInfo(mem, VK._BufferMemoryBarrier2[], [])
end


# Per arena kind: buffer usage, host mapping, device addresses.
arenabufferconfig(::Buffers) = (
    usage=VK.BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK.BUFFER_USAGE_STORAGE_BUFFER_BIT,
    mapped=false, addressable=true)
arenabufferconfig(::Unified) = (
    usage=arenabufferconfig(Buffers()).usage | VK.BUFFER_USAGE_INDIRECT_BUFFER_BIT,
    mapped=true, addressable=true)
arenabufferconfig(::Readback) = (usage=VK.BufferUsageFlag(0), mapped=true, addressable=false)

arenamemory(ctx, ::Buffers, req) = device_memory(ctx, req.size, req.type_bits)

function arenamemory(ctx, kind::Union{Unified,Readback}, req)
    # Host-visible and coherent are required; the residency preference is not.
    required = VK.MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK.MEMORY_PROPERTY_HOST_COHERENT_BIT
    preferred = kind isa Unified ? VK.MEMORY_PROPERTY_DEVICE_LOCAL_BIT : VK.MEMORY_PROPERTY_HOST_CACHED_BIT
    idx = find_memory_type(ctx, req.type_bits, required; preferred_flags=preferred)
    flags = arenabufferconfig(kind).addressable ? VK.MemoryAllocateFlagsInfo(UInt32(0);
        flags=VK.MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT) : C_NULL
    return VK.DeviceMemory(ctx.device, UInt64(req.size), idx; next=flags)
end

"""
    rawalloc(dev, kind, bytes, usage) -> BufferBlock

One arena buffer with its own memory, mapped once if host-visible and with a
device address if kernels need one. The core block owns reclamation.
"""
function rawalloc(dev::LavaDevice, kind::Union{Buffers,Unified,Readback}, bytes::Int, usage)
    ctx = dev
    cfg = arenabufferconfig(kind)
    u = VK.BufferUsageFlag(usage) | cfg.usage |
        VK.BUFFER_USAGE_TRANSFER_SRC_BIT | VK.BUFFER_USAGE_TRANSFER_DST_BIT
    buf = unbound_buffer(ctx, max(bytes,1), u)
    req = buffer_requirements(ctx, buf)
    mem = arenamemory(ctx, kind, req)
    bind_buffer!(ctx, buf, mem, 0)
    ptr = cfg.mapped ? Ptr{UInt8}(unwrap(VK.map_memory(ctx.device, mem, 0, UInt64(req.size)))) : Ptr{UInt8}(C_NULL)
    addr = cfg.addressable ? UInt64(VK.get_buffer_device_address(ctx.device, VK.BufferDeviceAddressInfo(buf))) : UInt64(0)
    managed = VkManagedBuffer(buf, mem, addr, ptr, Int(req.size), nothing,
                              Stamp{UInt64}(), BUF_STATE_ALIVE, ctx)
    ref = GPUArrays.DataRef(_ -> nothing, managed)
    return BufferBlock(buf, mem, addr, Int(req.size), ref)
end

rawalloc(dev::LavaDevice, ::Images, bytes::Int, bits) =
    device_memory(dev, max(bytes,1), bits)

constraintof(::LavaDevice, ::Unified, ts) = UInt32(0)
mergeconstraints(::LavaDevice, ::Unified, a::Integer, b::Integer) = a | b

constraintof(::LavaDevice, ::Readback, ts) = UInt32(0)
mergeconstraints(::LavaDevice, ::Readback, a::Integer, b::Integer) = a | b

"""Destroy the block's buffer and memory now. Destructor failures, expected during
a device reset, are logged rather than thrown."""
function rawfree(::LavaDevice, blk::BufferBlock)
    try
        blk.buffer.destructor()
        blk.memory.destructor()
    catch ex
        safe_fin_log("Mantle rawfree: Vulkan destructor failed " *
                     "(expected while a device is being reset): " *
                     sprint(showerror, ex) * "\n")
    end
    return nothing
end

# Whatever a recording's commands name went through `hold!`, which lists its buffer
# in `sync`. A pooled array and a view of a region both carry their block's `VkBuffer`.
# A move patches the recording's addresses, not `sync`, so a block it left stays named:
# an indirect or index buffer is bound by handle.
namesblock(::LavaDevice, pl::Plan, blk::BufferBlock) = namesbuffer(pl.recording, blk.buffer)
namesbuffer(rec::Recording, buf) = any(mb -> mb.buffer === buf, rec.sync)
namesbuffer(rec::RecordingParts, buf) = any(part -> namesbuffer(part, buf), rec.parts)

# Image arenas hand back raw `VkDeviceMemory` from `rawalloc(dev, Images(), …)`.
rawfree(::LavaDevice, mem::VK.DeviceMemory) = (mem.destructor(); nothing)

# Called by core (`retire!`/`reclaim!`) once the last submission naming a
# `vk_free!`d buffer has passed.
rawfree(::LavaDevice, buf::VkManagedBuffer) = destroy_buffer!(buf)

# The same for an acceleration structure; here because `LavaDevice` is defined
# after `raytracing/acceleration.jl` is included.
rawfree(::LavaDevice, as::Union{LavaBLAS, LavaTLAS}) = destroy_now!(as)

# The constraint a set of transients shares: the intersection of image memory
# type bits, the union of buffer usage bits.
constraintof(::LavaDevice, ::Images, ts) = reduce(&, (t.req.type_bits for t in ts))
constraintof(::LavaDevice, ::Buffers, ts) =
    reduce(|, (extrausage(eltype(t)) for t in ts))

# A block can host a request whose bits are a subset of its own.
compatible(::LavaDevice, blk::Integer, req::Integer) = (blk & req) == req

# Buffer arenas union usage bits so every tenant's use is permitted; image arenas
# intersect memory type bits, and an empty intersection throws.
mergeconstraints(::LavaDevice, ::Buffers, a::Integer, b::Integer) = a | b
function mergeconstraints(::LavaDevice, ::Images, a::Integer, b::Integer)
    m = a & b
    m == 0 && throw(ArgumentError(
        "arena Images() has no memory type every image in it can bind to: this " *
        "plan's images and an earlier plan's on this device intersect to nothing, " *
        "so one allocation cannot serve both."))
    return m
end
compatible(::LavaDevice, blk, req) = blk == req


function materialize!(dev::LavaDevice, t::VulkanTransientImage{T}, slab, offset) where {T}
    # A `VkImage` binds memory once, so after an arena move this makes a new
    # image; the old one's finalizer destroys it.
    t.memory === nothing || remakeimage!(dev, t)
    t.memory = slab                       # the image outlives the call; the slab must too
    # The graph's device, never the process default.
    bind_image!(dev, t.image, slab, offset)
    t.view = image_view(dev, t.image, t.format, aspect(T))
end

"""
    maxalloc(dev) -> Int

`maxMemoryAllocationSize` (`VK_KHR_maintenance3`), capped at the largest
device-local heap because NVIDIA reports no limit.
"""
function maxalloc(dev::LavaDevice)
    props = VK.get_physical_device_properties_2(
        dev.physical_device, VK.PhysicalDeviceMaintenance3Properties)
    m3 = props.next::VK.PhysicalDeviceMaintenance3Properties
    heap = maximum(h -> h.device_local ? h.size : 0, probe_device_memory_budget(dev))
    return Int(min(m3.max_memory_allocation_size, UInt64(heap)))
end

syncbackend(::LavaDevice) = VulkanAPI()

# One image barrier per image transition, everything else in the pass's memory
# barrier (core's `passbarriers`).
imagebarriers(::LavaDevice, g, ts::Vector{Transition}) =
    [ImageBarrier(g.ids.by_id[t.resource], t) for t in ts]
passbarrier(::LavaDevice, g, ts::Vector{Transition}) = build_pass_barrier(g, ts)

"""
One dispatch compiled for this backend, so a frame only packs arguments and
records: the launch plan (pipeline and argument layout), the iteration plan, the
kernel function after `Adapt` and the declared arguments. `argoff` and `indirect`
are where core placed its arguments and its indirect command, fixed at compile.
Not parametric: a recording packs each dispatch once, one argument at a time
(`packdispatch!`), so nothing here may be compiled for a kernel's whole argument
tuple. With the tuple as a type parameter, every accessor and the packing compiled
again for every kernel, about a quarter of a second each.
"""
struct LavaDispatch
    launch::LaunchPlan
    iter::IterPlan
    kernel::Any
    args::Tuple
    ndrange::Any
    tlas::Bool                          # whether the pipeline was built for ray query
    argoff::Int
    argsize::Int
    indirect::Int
end

argsize(d::LavaDispatch) = d.argsize
indirectindex(d::LavaDispatch) = d.indirect

"""
    compile_dispatch(c, d::Dispatch, argoff, indirect) -> LavaDispatch

Resolve once what KA works out per launch: the iteration plan for the ndrange
and the launch plan, which compiles the kernel, for the argument types. Recording
then only packs and emits; this is the only place a Mantle frame compiles a kernel.
An ndrange given as a resource is its `count` now, as a draw's is.
"""
function compile_dispatch(c::Compile{LavaDevice}, d::Dispatch, argoff::Int, indirect::Int)
    # A call (no ndrange) compiles nothing; core's `bake` makes it a `Call`.
    iscall(d) && return bake(c, d)
    dev = c.graph.dev
    f, all_args, iter, tlas, readonly = dispatchkernel(c, dev, d)
    launch = launch_plan(dev.default_bq, f, all_args, iter.ws_3d, tlas, readonly)
    LavaDispatch(launch, iter, f, d.args, d.ndrange, tlas, argoff, launch.total_size, indirect)
end

"""
    dispatchkernel(c, dev, d::Dispatch) -> (f, all_args, iter, tlas, readonly)

What `d` launches: the kernel function, the arguments it is compiled for and launched
with (`all_args`, whose first slot is the one GPUCompiler prepends), the iteration
plan, whether it binds a TLAS, and a bit for each argument of the kernel's signature
that is read-only (`readonlymask`). A `@kernel` constructor goes through KA's
iteration context. A plain `KernelInterface` function (core's `buildskernel` is
false) has none: `all_args[1]` is a zero-sized `nothing` that `ka_launch!` drops, and
the extents come from [`ki_launch_extents`](@ref), as for the immediate launch.
"""
function dispatchkernel(c::Compile{LavaDevice}, dev::LavaDevice, d::Dispatch)
    raw, args, readonly = compiledargs(c, dev, d)
    tlas = argstlas(raw) !== nothing
    if buildskernel(d.kernel, dev)
        obj = kernelfor(d, dev)
        iter = get_or_build_iter_plan(obj, dispatchrange(d.ndrange), callgroup(obj, d.group), dev)
        # The iteration context leads the signature.
        return obj.f, (obj.f, iter.ka_ctx, args...), iter, tlas, readonly << 1
    end
    kern = kikernel(d.kernel, dev, args)
    wg, blocks = ki_launch_extents(kern, dispatchrange(d.ndrange), d.group)
    return d.kernel, (nothing, args...), IterPlan(nothing, pad_to_3d(KI.max_num_groups(dev), blocks), wg, prod(blocks)), tlas,
           readonly
end

"""
    compilekernels!(c::Compile{LavaDevice})

Every dispatch's kernel, compiled and linked at once on Julia's threads before
`compile_dispatch` lays the plan out and finds each in the caches: Lava's SPIR-V and
the driver's pipeline, whose compile is as long again on some drivers. A kernel two
dispatches share is compiled once. On a validating device the pipelines are created
by `compile_dispatch`, one at a time, so each validation error is reported for the
pipeline that caused it.
"""
function compilekernels!(c::Compile{LavaDevice})
    dev = c.graph.dev
    jobs = Dict{Any,Tuple{LavaCompilerJob,Any}}()
    for p in ordered(c), d in p.dispatches
        d isa Dispatch && !iscall(d) || continue
        f, all_args, iter, tlas, readonly = dispatchkernel(c, dev, d)
        job = lava_kernel_job(f, launchtypes(all_args); workgroup_size = iter.ws_3d,
                              enable_ray_query = tlas, features = dev.features, readonly)
        jobs[(job.source, job.config)] = (job, f)
    end
    length(jobs) > 1 || return nothing
    link = !validating(dev)
    # `invokelatest`, as `get_compiled_kernel_and_pipeline`: a kernel can be newer than
    # the caller's world.
    tasks = map(collect(values(jobs))) do (job, f)
        Threads.@spawn begin
            compiled = Base.invokelatest(compile_or_lookup, job)::LavaGPUKernel
            link && linkedkernel(dev, compiled, f)
        end
    end
    foreach(wait, tasks)
    return nothing
end

"""
    compiledargs(c, dev, d::Dispatch) -> (raw, args, readonly)

A dispatch's arguments resolved to storage (`raw`), adapted to the device values its
kernel is compiled for (`args`), and a bit for each that is read-only (`readonlymask`).
Element by element ([`argwise`](@ref)): called on the whole tuple, `resolve` and
`devargs` compiled once per kernel.
"""
function compiledargs(c::Compile{LavaDevice}, dev::LavaDevice, d::Dispatch)
    raw = argwise(a -> resolve(dev, a), d.args)
    ad = adaptor(dev.default_bq)
    readonly = readonlymask(c.graph, argument_usage(dev, d.kernel, d.args, d.ndrange, d.group), raw)
    return raw, argwise(a -> Adapt.adapt(ad, a), raw), readonly
end

"""
The TLAS that `raw`, a dispatch's resolved arguments, names (`find_tlas_in_args`, the
last one wins), looked for one argument at a time.
"""
function argstlas(@nospecialize(raw::Tuple))
    tlas = nothing
    for i in 1:nfields(raw)
        h = find_tlas_in_args((getfield(raw, i),))
        h === nothing || (tlas = h)
    end
    return tlas
end

"""
    packdraw!(e, d::CompiledDraw)

Pack a draw's arguments into its slot of the emitter's argument memory: the plan's,
once at `record!`, for a recorded plan; the run's own ([`runargs`](@ref)), every run,
for an unrecorded one. `drawargs` reads a cell's current contents, so a `rebind!`
reaches the next run. A plan holding a cell is not `recordable`, so `record!` refuses
it before this point.
"""
function packdraw!(e::Emitter, d::CompiledDraw)
    am = e.args
    off = d.argoff
    return pack_gfx_args!(e.owner, resolve(e.ctx, drawargs(d.args)), d.compiled.shader.push_info,
                          argsite(e), am.ptr + off, am.address + off)
end

"""
    readstamps(dev, prof) -> Vector

Each pass's timestamp pair from the query pool, without waiting
(`WITH_AVAILABILITY_BIT`; `WAIT_BIT` would stall every frame): `nothing` where
either query is not available yet.
"""
function readstamps(dev::LavaDevice, prof::Profiler)
    # Two words per slot: the value and whether it is there yet.
    raw = Vector{UInt64}(undef, 2 * prof.nslots)
    GC.@preserve raw begin
        VK.get_query_pool_results(
            dev.device, prof.pool, UInt32(0), UInt32(prof.nslots),
            sizeof(raw), Ptr{Nothing}(pointer(raw)), UInt64(2 * sizeof(UInt64));
            flags = VK.QUERY_RESULT_64_BIT |
                    VK.QUERY_RESULT_WITH_AVAILABILITY_BIT)
    end
    return map(1:length(prof.gpu_ns)) do i
        lo, hi = 2 * (2i - 2) + 1, 2 * (2i - 1) + 1     # value words of the pair
        # Not yet available. RADV reports a reset, unwritten query as available
        # with value 0, where Vulkan says unavailable; a GPU timestamp is never 0.
        raw[lo + 1] == 0 || raw[hi + 1] == 0 || raw[lo] == 0 || raw[hi] == 0 ?
            nothing : (raw[lo], raw[hi])
    end
end


# Both timestamps are `BOTTOM_OF_PIPE`, so the interval is the pass's own barrier
# and work; a `TOP_OF_PIPE` start would bill each pass its predecessor's time. The
# query pool is reset at the head of the recording (`emithead!`) and read after
# the run (`collect!`).
passbegin!(pl::Plan, e::Emitter, i::Integer) =
    VK.cmd_write_timestamp(e.cmd, VK.PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pl.profiler.pool, UInt32(2i - 2))
function passend!(pl::Plan, e::Emitter, i::Integer, _)
    VK.cmd_write_timestamp(e.cmd, VK.PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pl.profiler.pool, UInt32(2i - 1))
    return NaN
end

"""
    emithead!(e::Emitter, plan)

The start of a plan's commands: one global barrier, since earlier work on the
queue may still read pool memory this plan writes and cross-plan hazards are not
derived, then the profiler's query pool reset.
"""
function emithead!(e::Emitter, pl::Plan)
    headbarrier!(e.cmd, e.ctx)
    if pl.profiler !== nothing
        VK.cmd_reset_query_pool(e.cmd, pl.profiler.pool, UInt32(0),
                                UInt32(pl.profiler.nslots))
    end
    return nothing
end

buffer_head_ordered(::LavaDevice)=true

"""
    emitloophead!(e::Emitter, plan, body)

The head of one loop iteration: the plan-head global barrier and, when the
recording writes timestamps, a reset of the body's query slots, which are
written every iteration. `timings` reports a body pass's last iteration.
"""
function emitloophead!(e::Emitter, pl::Plan, body::AbstractUnitRange)
    headbarrier!(e.cmd, e.ctx)
    if pl.stamped
        VK.cmd_reset_query_pool(e.cmd, pl.profiler.pool, UInt32(2 * (first(body) - 1)),
                                UInt32(2 * length(body)))
    end
    return nothing
end


"""Mantle's own barriers, derived from the declared usage sequence. Layout
changes first: a pass may both need an image transitioned and wait on a
buffer, and the two are separate Vulkan barriers."""
function emitbarriers!(e::Emitter, pp::PassPlan)
    for b in pp.images
        emit_barrier!(e, b)
    end
    emit_barrier!(e, pp.barrier)
    return nothing
end

"""
    withpredicate(f, e, (pred, i))

Run `f` in a conditional-rendering scope, so the pass's work is discarded unless
predicate `i` is nonzero. Begin and end must be in one command buffer, which an
emitter guarantees; a scope split across submissions hangs the GPU.
"""
# A conditional-rendering scope costs NVIDIA about 4.5 us: with one per pass, 7 ms of an
# 85 ms sample in Hikari's bounce loop (24 iterations of 68 such passes). So core leaves
# it out where it can and shares it between passes. Barriers are not conditional.
scopesprepared(::Emitter) = false

function withpredicate(f, e::Emitter, (pred, i)::Tuple{Any,Int})
    # Without the extension the prepare writes zero groups instead, and
    # `repeat!` refuses gated fixed-size work at build.
    e.ctx.conditional_rendering_available || return f()
    arr = storage(pred)
    mb = arr.buf[]::VkManagedBuffer
    VK.cmd_begin_conditional_rendering_ext(e.cmd,
        VK.ConditionalRenderingBeginInfoEXT(mb.buffer,
            UInt64(arr.offset + i * sizeof(Predicate))))
    try
        f()
    finally
        # An open scope would make every later command conditional on this flag.
        VK.cmd_end_conditional_rendering_ext(e.cmd)
    end
end

# A one-shot writes the stores where the pass is, in the stream; a recording
# never gets here (`emitplan!`).
function emitupdate!(e::Emitter{<:OneShot}, pl::Plan, pp::PassPlan)
    anydirty(pl.hostwritten) || return nothing
    emitbarriers!(e, pp)
    landstores!(StoreEmitter(e), pl.hostwritten)
    return nothing
end

function orderstore!(s::StoreEmitter{<:Emitter}, b, i)
    overlappingstore(b,i) || return nothing
    # Overlapping transfer writes need a barrier; command order does not order them.
    memorybarrier!(s.e.cmd,s.e.ctx,VK_PIPELINE_STAGE_TRANSFER_BIT,VK_PIPELINE_STAGE_TRANSFER_BIT,
                   VK_ACCESS_TRANSFER_WRITE_BIT,VK_ACCESS_TRANSFER_WRITE_BIT)
    return nothing
end

function emitcopy!(e::Emitter, ::Plan, pp::PassPlan)
    p = pp.pass
    src, dst = first_target(p), p.dst
    copy_image_to_buffer!(e, storage(dst), target_image(src),
                          size(src)..., target_format(src);
                          aspect = aspect(src), region = p.viewport)
    return nothing
end

"""
    readback_target(dev, t, rest) -> Matrix

Copy a placed render target to the host after a run, in one submission on the
plan's queue: from `rest` (the usage the plan left it in) to `TRANSFER_SRC`, the
copy into a `Readback` region, and back to `rest` for the next run's barriers.
"""
function readback_target(dev::LavaDevice, t::VulkanTransientImage{T}, rest::Type) where {T}
    w, h = size(t)
    bq = batchqueue(dev)
    return readbackimage(dev, bq, T, w, h) do mb, off
        oneshot!(bq; tag = :readback) do e
            emit_barrier!(e, ImageBarrier(t, Transition(0, rest, Type[rest], CopySrc)))
            copyimage!(e.cmd, mb.buffer, off, target_image(t), (0, 0, w, h); aspect = aspect(t))
            emit_barrier!(e, ImageBarrier(t, Transition(0, CopySrc, Type[CopySrc], rest)))
            hold!(e, mb)
        end
    end
end

# One begin/end per pass, with the clear as pass configuration; the emitter is the
# pass's handle. `transition = false`: `emitbarriers!` already set the layouts.
function beginrender!(e::Emitter, ::Plan, pp::PassPlan)
    beginattachments!(e, pp.pass.targets, pp.pass.loads, pp.pass.depth, pp.pass.depth_load;
                      transition = false)
    return e
end
endrender!(e::Emitter, ::Emitter) = (end_pass!(e); nothing)


emitpreparebarrier!(e::Emitter) = (emit_barrier!(e, preparebarrier()); nothing)

"""Invocations per workgroup of the compiled iteration plan, by which core's
prepare divides a device-written count."""
workgroupsize(d::LavaDispatch) = UInt32(prod(d.iter.ws_3d))

"""
    preparebarrier()

The barrier after a fused prepare: its shader writes made visible to the
indirect read of the workgroup counts and to the following dispatches. A
function, not a `const`: building it calls Vulkan.jl, and the module precompiles
without a driver.
"""
function preparebarrier()
    return VK._DependencyInfo(
        [VK._MemoryBarrier2(;
            src_stage_mask = VK.PipelineStageFlag2(VK.PIPELINE_STAGE_2_COMPUTE_SHADER_BIT),
            src_access_mask = VK.AccessFlag2(VK.ACCESS_2_SHADER_WRITE_BIT),
            dst_stage_mask = VK.PipelineStageFlag2(VK.PIPELINE_STAGE_2_COMPUTE_SHADER_BIT) |
                             VK.PipelineStageFlag2(VK.PIPELINE_STAGE_2_DRAW_INDIRECT_BIT),
            dst_access_mask = VK.AccessFlag2(VK.ACCESS_2_SHADER_READ_BIT) |
                              VK.AccessFlag2(VK.ACCESS_2_SHADER_WRITE_BIT) |
                              VK.AccessFlag2(VK.ACCESS_2_INDIRECT_COMMAND_READ_BIT))],
        VK._BufferMemoryBarrier2[], VK._ImageMemoryBarrier2[])
end

# Not cached in a global: a backend reads no process-global state, and building
# it costs three small allocations per device-sized dispatch per recording.

"""
    emitdispatch!(e, d::LavaDispatch, name)

Pack one dispatch's arguments into the plan's memory and emit it over its
compiled iteration plan. Nothing here compiles or allocates.
"""
function emitdispatch!(e::Emitter, d::LavaDispatch, name::AbstractString)
    it = d.iter
    it.nblocks == 0 && return nothing
    am = e.args
    tlas = packdispatch!(e, d, it)
    emitlaunch!(e, d.ndrange, d.launch, am.address + d.argoff, it, tlas,
                indirectof(am, d.indirect), name)
    nothing
end



# No `kernelfor` method here: core's `kernelfor(k, ::Nothing, backend)` keeps the
# backend's pinned channel, and a more specific one would build a default backend.
adaptor(e::Emitter) = LavaAdaptor(e.owner)
# At compile there is no owner; the conversion holds nothing.
adaptor(::SubmitChannel{<:VulkanQueue}) = LavaAdaptor(nothing)


# A `LavaArray`, which is capacity-aware on `resize!`, unlike the generic
# fallback in `memory/array.jl`.
devicearray(d::LavaDevice, data::AbstractArray) = LavaArray(data; bq = d.default_bq)


# The plan's timestamp profiler; core's `Plan` also accepts `nothing`.
# No passes, nothing to time: a query pool of no queries is invalid, and RADV answered
# it with an out-of-memory error.
makeprofiler(dev::LavaDevice, passes, profile::Bool) =
    profile && !isempty(passes) ? Profiler(dev, passes) : nothing
# Asked once per plan: with `timestampPeriod = 0` there are no usable
# timestamps and building a profiler would throw.
timestamps(dev::LavaDevice) =
    VK.get_physical_device_properties(dev.physical_device).limits.timestamp_period > 0

# `shaderBufferFloat32AtomicAdd` is a bit of its own inside
# `VK_EXT_shader_atomic_float`, and a device may list the extension with the add
# off: the Ryzen 7900X's integrated Radeon does, and RADV segfaulted in
# `vkCreateComputePipelines` on a kernel that used `OpAtomicFAddEXT` there.
# Device creation enables the bit wherever it is reported, so reported is enabled.
atomicfloatadd(dev::LavaDevice) = dev.features.buffer_float32_atomic_add

# RADV splits a submission's command buffers into chunks of 192, its own preamble
# buffers included. The Radeon 8060S hung on every replay of a 411-buffer submission
# with under 2 ms of measured work and no validation error; 128 leaves the margin.
function submitlimit(dev::LavaDevice)
    d = VK.get_physical_device_properties_2(dev.physical_device, VK.PhysicalDeviceDriverProperties).next
    return d.driver_id == VK.DRIVER_ID_MESA_RADV ? 128 : typemax(Int)
end

batchqueue(d::LavaDevice) = d.default_bq


"""
    openrecording(dev::LavaDevice, plan, range) -> Emitter

A command buffer of the plan's own for the recording walk, packing into the
plan's argument memory. `range` is ignored: a Vulkan command buffer grows.
"""
openrecording(dev::LavaDevice, pl::Plan, ::AbstractUnitRange) =
    Emitter(recording!(dev.default_bq, pl), pl.args)

# `runscalls` stays `false` (core's default): a host call would run once at
# record time instead of on every replay, and in an unrecorded walk it would
# submit before the walk's commands, unordered by the derived barriers. Core
# refuses calls at compile.

"""
    closerecording!(e::Emitter, plan) -> Recording

Seal the command buffer. Every pack registered its device addresses in the plan's
patch table as it wrote them (`patchsite`), so a resource that later moves
(`resize!`, arena growth) is patched at submission instead of re-recorded. `seal!`
gives the recording the channel's holds until `release!`, since it is resubmitted
every run.
"""
closerecording!(e::Emitter{<:Recording}, ::Plan) = seal!(e.owner)


recordsplans(::LavaDevice) = true

"""
    openrun(dev, plan) -> Emitter

A run's one-shot command buffer, opened by core when the run has work in front
of its recording or the plan is windowed (walked per frame). The plan's one
surface must already hold this frame's image, acquired by `beforeframe!`;
nothing here may rebuild the swapchain.
"""
function openrun(dev::LavaDevice, pl::Plan)
    surfaces = pl.graph.surfaces
    if !isempty(surfaces)
        length(surfaces) == 1 || throw(ArgumentError(
            "run!: a plan draws to at most one surface; this one has $(length(surfaces))"))
        only(surfaces).win.surface.acquired || throw(ArgumentError(
            "run!: the frame's image was not acquired; `beforeframe!` acquires it before " *
            "the plan is refit, and `execute!` records against that image"))
    end
    owner = openoneshot(dev.default_bq)
    args = try
        runargs(owner, pl.args, pl.recording)
    catch
        abandonrun!(dev, Emitter(owner, nothing))
        rethrow()
    end
    return Emitter(owner, args)
end

"""
    runargs(oneshot, argmemory, recording) -> ArgMemory

Where a run's commands find their arguments. In front of a recording, the plan's
memory: that run only stores, and the recording's arguments were packed at `record!`.

A walked run packs every argument again, and frames in flight are reading. So it packs
into memory of its own, returned with the one-shot once its commands have run. Packing
into the plan's memory showed those frames whatever a pack passes through, and
`pack_arg!` zeroes an inlined struct first: a shader read a device array with a null
pointer, as a read at null plus an index, and the device was lost.
"""
runargs(::OneShot, am::ArgMemory, recording) = am
function runargs(owner::OneShot, am::ArgMemory, ::Nothing)
    a = get_arg_buffer(owner, am.packedbytes)
    return ArgMemory(a.region, a.address, a.mapped_ptr, am.token, am.indirect, am.packedbytes)
end

"""
Submit the run in one submission: the front one-shot, if any, then the recording;
a windowed frame's one-shot with the swapchain semaphores and frame fence, then
the present.
"""
function closerun!(dev::LavaDevice, pl::Plan, e::Union{Nothing,Emitter})
    bq = dev.default_bq
    surfaces = pl.graph.surfaces
    if !isempty(surfaces)
        win = only(surfaces).win.surface
        presentready!(e, win)
        seal!(e.owner)
        return submit_and_present!(bq, win, e.owner)
    end
    # A headless plan that cannot be recorded (`recordable`) has no recording
    # and was walked into `e`.
    return submitplan!(bq, pl, e, Recording)
end

# No recording: a headless plan holding a rebindable cell (see `recordable`)
# submits only the one-shot the walk filled.
submitrecording!(bq, ::Nothing, e::Emitter) = submitrecording!(bq, (), e)

"""
Submit the run's front one-shot, if any, then the recording pieces as core groups
them (`submissionbatches`). With a front the submission holds the pieces; without
one the plan owns them. `recs` is kept from `record!`, so a run allocates nothing.
"""
function submitrecording!(bq, recs::Union{Tuple{},Tuple{Recording},Vector{Recording}}, e)
    front = e === nothing ? nothing : e.owner::OneShot
    if front !== nothing
        for r in recs
            hold!(bq, r)
        end
    end
    tok = submitlist!(bq, front, recs)
    handover!(bq, tok, front; tag = :run)
    return tok
end

"""Release a recording whose walk threw, possibly unsealed: its command buffer,
regions, holds and descriptor sets go back to the channel."""
abandonrecording!(::LavaDevice, e::Emitter) = (release!(e.owner::Recording); nothing)

"""Seal a failed run's one-shot so it can be reused and release it with its holds."""
function abandonrun!(dev::LavaDevice, e::Emitter)
    o = e.owner::OneShot
    seal!(o)
    release!(queueof(o), o)
    return nothing
end

"""
    present_frame!(dev::LavaDevice, win::VulkanSwapchain) -> token

Present the acquired image of a frame nothing drew into, transitioning it from
`UNDEFINED` (`presentuntouched!`). A drawn frame is in
`COLOR_ATTACHMENT_OPTIMAL` and is presented by `closerun!`; Vulkan cannot query
an image's layout, so the two cases need separate paths.
"""
function present_frame!(dev::LavaDevice, win::VulkanSwapchain)
    o = oneshot(dev.default_bq) do e
        presentuntouched!(e, win)
    end
    return submit_and_present!(dev.default_bq, win, o)
end

"""Present the acquired image of a failed frame untouched, through the same
submit-and-present as a drawn frame so the slot's semaphores stay paired and its
token is set. A no-op if nothing is acquired or the device is lost."""
function abandonframe!(dev::LavaDevice, pl::Plan)
    for s in pl.graph.surfaces
        win = s.win.surface
        (win.acquired && !device_lost(dev)) || continue
        o = oneshot(dev.default_bq) do e
            presentuntouched!(e, win)
        end
        submit_and_present!(dev.default_bq, win, o)
    end
    return nothing
end

"""Write `n` bytes from `p` into `r` at `off` inside the command buffer
(`vkCmdUpdateBuffer`), for pointer patches and small stores."""
function emitinline!(e::Emitter, r::Union{Region,DeviceArray}, off::Int, p::Ptr{Cvoid}, n::Int)
    blk = memoryof(r)::BufferBlock
    VK.cmd_update_buffer(e.cmd, blk.buffer, UInt64(offset(r)) + UInt64(off), UInt64(n), p)
    return nothing
end


"""
    drawcompiled!(e, e, d::CompiledDraw)

Pack one draw's arguments into the plan's slot and emit it. A separate function
so the loop over differently parameterised draws dispatches once per draw. It
allocates and holds nothing: the plan owns the memory, the recording the resources.
"""
function drawcompiled!(e::Emitter, ::Emitter, d::CompiledDraw)
    packdraw!(e, d)
    emit_draw!(e, d.compiled.pipeline, boundcount(d.args, d.count), e.args.address + d.argoff,
               boundindices(d.args, d.indices), boundinstances(d.args, d.instances))
end

# `emit_draw!` dispatches on the count and index buffer types, fixed when the
# plan is recorded; an indirect count needs no readback. Whether a draw is a
# mesh draw comes from the pipeline, not the count type: `n` is then its
# workgroup count, and a mesh stage has neither instances nor an index buffer.
function emit_draw!(e, pipe, n::Integer, addr::UInt64, ::Nothing, inst::Int)
    ismeshpipeline(pipe) || return draw_in_pass!(e, pipe, n; push_bda = addr, instances = inst)
    inst == 1 || throw(ArgumentError(
        "a mesh draw dispatches workgroups directly; there is no instance count to multiply them by, got $inst"))
    draw_mesh_in_pass!(e, pipe, n; push_bda = addr)
end

emit_draw!(e, pipe, x, addr::UInt64, ::Nothing, inst::Int) =
    emit_draw!(e, pipe, count(x), addr, nothing, inst)

emit_draw!(e, pipe, c::Commands, addr::UInt64, ::Nothing, ::Int) =
    draw_indirect_in_pass!(e, pipe, storage(c.resource);
                           push_bda = addr)

# Held once at record, since the recording names the index buffer for its
# lifetime. The view offset matters: an index buffer may be a pool slice.
# `drawcount` (core) converts the count like a vertex count.
function emit_draw!(e, pipe, n, addr::UInt64, indices, inst::Int)
    ismeshpipeline(pipe) && throw(ArgumentError(
        "a mesh pipeline takes no index buffer: the mesh stage writes its own primitive indices"))
    hold!(e, indices)
    mb = indices.buf[]::VkManagedBuffer
    draw_indexed_in_pass!(e, pipe, drawcount(n); push_bda = addr, instances = inst,
                          indices_buffer = mb.buffer,
                          indices_offset = UInt64(pool_offset(mb) + indices.offset))
end

"""The plan's argument memory as a pack's destination ([`patchsite`](@ref))."""
argsite(e::Emitter) = patchsite(e.owner, e.args.store, e.args.ptr)

"""
    packdispatch!(e, d::LavaDispatch, it) -> tlas

Write one dispatch's arguments into the emitter's argument memory and return the
TLAS they name, if any. Done once at `record!`: the command buffer holds the
address of these bytes, so their values are fixed for the plan's life; a value
that changes is a [`GPURef`](@ref), packed as its address. A walked run does this
every time, in memory of its own ([`runargs`](@ref)).
"""
function packdispatch!(e::Emitter, d::LavaDispatch, it::IterPlan)
    lp = d.launch
    # The slots of `(kernel, iteration context, args...)`, as `pack_args_direct!` lays
    # them out, one argument at a time: each `packslot!` specialises on that
    # argument's type, which other kernels share, never on the whole tuple.
    p = ArgPack(e.owner, argsite(e), e.args.ptr + d.argoff, e.args.address + d.argoff,
                lp.offsets, lp.byval_sizes, 0, lp.arg_buffer_size)
    # Adapt holds nothing, so hold the original leaves here; this also registers
    # their buffers for submission ordering, so a replay cannot race a host write.
    holdleaves!(e.owner, d.kernel)
    p = packslot!(p, d.kernel)
    p = packslot!(p, it.ka_ctx)
    ad = adaptor(e)
    tlas = nothing
    for i in 1:nfields(d.args)
        raw = resolve(e.ctx, getfield(d.args, i))
        holdleaves!(e.owner, raw)
        if d.tlas
            h = find_tlas_in_args((raw,))
            h === nothing || (tlas = h)
        end
        p = packslot!(p, Adapt.adapt(ad, raw))
    end
    return tlas
end

"""
Where `packdispatch!` writes a dispatch's next argument: its slice of the plan's
argument memory, the launch plan's layout, the layout slots filled so far and the
inline byte offset reached.
"""
struct ArgPack{O<:Closed,S}
    owner::O
    site::S
    ptr::Ptr{UInt8}
    address::UInt64
    offsets::Vector{Int}
    byval_sizes::Vector{Int}
    slot::Int
    inline::Int
end

function packslot!(p::ArgPack, x)
    notpassed(typeof(x)) && return p
    slot = p.slot + 1
    inline = pack_arg!(x, p.ptr, p.address, p.offsets[slot], p.byval_sizes[slot], p.inline,
                       p.owner, p.site)
    return ArgPack(p.owner, p.site, p.ptr, p.address, p.offsets, p.byval_sizes, slot, inline)
end

"""
    emitlaunch!(e, ndrange, lp, argaddr, it, tlas, indirect, name)

Emit the launch: directly for a host-side ndrange, indirectly for a
[`DeviceRange`](@ref) from the workgroup counts the pass's fused prepare
(`emitprepares!`) wrote. The graph orders the count's writer before this
prepare through its shader-storage count read. The prepare's output has its
own compute-to-indirect dependency (`emitpreparebarrier!`).
"""
emitlaunch!(e::Emitter, ::Any, lp, argaddr, it, tlas, ::Nothing, name) =
    emit_dispatch!(e, lp.pipeline, argaddr, it.block_dims, tlas, name)
emitlaunch!(e::Emitter, ::DeviceRange, lp, argaddr, it, tlas, indirect, name) =
    emit_dispatch!(e, lp.pipeline, argaddr, indirect, tlas, name)

# Graph-declared readback: the transfer and host visibility barrier live in the
# same recording/submission as the producing passes. Fetch only waits and copies.
nativebuffercopy(::LavaDevice) = true

readbackbinding(::LavaDevice, src) = (a = storage(src); (a.buf[], a.offset))
samereadback(a::LavaArray, b::LavaArray) =
    a.buf[] === b.buf[] && a.offset == b.offset && size(a) == size(b)

function emitreadback!(e::Emitter, pl::Plan, pp::PassPlan)
    src = storage(first_target(pp.pass))
    r = pp.pass.dst
    dst = r.buffer.store
    r.recordedsource = readbackbinding(pl.graph.dev, r.source)
    srcbuf = src.buf[]::VkManagedBuffer
    dstbuf = (memoryof(dst)::BufferBlock).ref[]::VkManagedBuffer
    cmd_copy_buffer!(e, srcbuf, dstbuf, sizeof(eltype(r)) * length(r);
                     src_off=pool_offset(srcbuf) + src.offset,
                     dst_off=pool_offset(dstbuf) + offset(dst))
    readbackbarrier!(e)
    return nothing
end

function hostspan(::LavaDevice, block::BufferBlock)
    p = (block.ref[]::VkManagedBuffer).mapped_ptr
    p == C_NULL && throw(ArgumentError("hostspan: buffer is not host mapped"))
    return (p, block.bytes)
end
