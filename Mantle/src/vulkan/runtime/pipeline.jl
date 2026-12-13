"""Create a native shader module from aligned SPIR-V bytes."""
function create_shader_module(dev::VK.Device, bytes::Vector{UInt8})
    @assert length(bytes) % 4 == 0 "SPIR-V must be 4-byte aligned"
    return VK.ShaderModule(dev, length(bytes), reinterpret(UInt32, bytes))
end

# Compute pipeline creation and the per-device pipeline cache. On Windows,
# vkCreateComputePipelines runs on a thread with a 256 MB stack: AMD's
# proprietary driver overflows its compiler stack on some SPIR-V.

const LARGE_STACK_PIPELINE = Sys.iswindows()
const LARGE_STACK_SIZE = 256 * 1024 * 1024  # 256 MB

if LARGE_STACK_PIPELINE

struct _VkCreatePipelineArgs
    device::Ptr{Cvoid}
    PIPELINE_CACHE::Ptr{Cvoid}
    create_info_count::UInt32
    _pad::UInt32
    p_create_infos::Ptr{Cvoid}
    p_allocator::Ptr{Cvoid}
    p_pipelines::Ptr{Cvoid}
    result::Int32
    _pad2::Int32
end

# Runs on a thread Julia did not create; entering adopts it into the runtime,
# which allocates and can start a GC (hence the GC-safe wait in
# `create_compute_pipeline_large_stack`). The driver call is GC-safe so a long
# compile does not block collections on other threads.
function vk_pipeline_thread_callback(args_ptr::Ptr{Cvoid})::UInt32
    args = unsafe_load(Ptr{_VkCreatePipelineArgs}(args_ptr))
    result = @ccall gc_safe = true "vulkan-1".vkCreateComputePipelines(
        args.device::Ptr{Cvoid}, args.PIPELINE_CACHE::Ptr{Cvoid}, args.create_info_count::UInt32,
        args.p_create_infos::Ptr{Cvoid}, args.p_allocator::Ptr{Cvoid}, args.p_pipelines::Ptr{Cvoid})::Int32
    unsafe_store!(Ptr{Int32}(args_ptr + 48), result)
    return UInt32(0)
end

end # if LARGE_STACK_PIPELINE

const PIPELINE_THREAD_CFUNC = Ref{Ptr{Nothing}}(C_NULL)

if LARGE_STACK_PIPELINE
function init_pipeline_thread!()
    PIPELINE_THREAD_CFUNC[] = @cfunction(vk_pipeline_thread_callback, UInt32, (Ptr{Cvoid},))
end
else
init_pipeline_thread!() = nothing
end

function create_compute_pipeline_large_stack(ctx::LavaDevice, device::Ptr{Cvoid},
                                               pipeline_cache::Ptr{Cvoid},
                                               create_info_ptr::Ptr{Cvoid},
                                               p_pipelines::Ptr{Cvoid})
    args = Ref(_VkCreatePipelineArgs(
        device, pipeline_cache, UInt32(1), UInt32(0),
        create_info_ptr, C_NULL, p_pipelines,
        Int32(0), Int32(0),
    ))
    GC.@preserve args begin
        args_ptr = Ptr{Cvoid}(pointer_from_objref(args))
        thread_id = Ref(UInt32(0))
        handle = ccall((:CreateThread, "kernel32"), Ptr{Cvoid},
            (Ptr{Cvoid}, Csize_t, Ptr{Cvoid}, Ptr{Cvoid}, UInt32, Ptr{UInt32}),
            C_NULL, LARGE_STACK_SIZE, PIPELINE_THREAD_CFUNC[], args_ptr,
            UInt32(0), thread_id)
        handle == C_NULL && error("CreateThread failed for vkCreateComputePipelines")
        # GC-safe wait: the adopted thread can start a collection, which waits
        # for every thread to reach a safepoint, and a plain `ccall` never does,
        # so the two deadlock until the timeout. 600 s bounds a driver that
        # really hangs; the thread is then terminated, not abandoned, because
        # it would later write into `args`, freed on return.
        wait_result = @ccall gc_safe = true "kernel32".WaitForSingleObject(
            handle::Ptr{Cvoid}, UInt32(600_000)::UInt32)::UInt32
        if wait_result == 0x00000102  # WAIT_TIMEOUT
            ccall((:TerminateThread, "kernel32"), Cint,
                (Ptr{Cvoid}, UInt32), handle, UInt32(1))
            ccall((:CloseHandle, "kernel32"), Cint, (Ptr{Cvoid},), handle)
            # Best effort: the driver is in an unknown state.
            mark_device_lost!(ctx)
            error("vkCreateComputePipelines timed out after 600s — AMD Windows " *
                  "driver shader compiler hung. Device marked DEVICE_LOST; " *
                  "call reset_device!(device) to recover.")
        end
        ccall((:CloseHandle, "kernel32"), Cint, (Ptr{Cvoid},), handle)
        wait_result != 0 && error("WaitForSingleObject failed: $wait_result")
        return args[].result
    end
end

# Success-class (positive) VkResult, so `result != 0` alone would report it as
# a generic failure.
const VK_PIPELINE_COMPILE_REQUIRED = 1000297000

# Forbid the driver to compile; EARLY_RETURN_ON_FAILURE alongside, as the spec pairs them.
const NO_COMPILE_FLAGS = VK.PipelineCreateFlag(VK.PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT) |
                         VK.PipelineCreateFlag(VK.PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT)

"""
    createpipeline(create, ctx, flags, name, spirv) -> pipeline

`create(flags)` returns `(pipeline, VkResult)`. Inside
[`no_pipeline_compilation`](@ref) the driver is first forbidden to compile; a
refusal is counted in `ctx.diag`, `name` and the SPIR-V's hash are recorded, and
the pipeline is created with `flags`, so the workload finishes and reports
every miss.
"""
function createpipeline(create, ctx::LavaDevice, flags::VK.PipelineCreateFlag, name, spirv::Vector{UInt8})
    d = ctx.diag
    if d.no_pipeline_compile
        pipeline, code = create(flags | NO_COMPILE_FLAGS)
        code == VK.PIPELINE_COMPILE_REQUIRED || return pipeline
        # Locked: `compilekernels!` creates pipelines on several threads.
        @lock ctx.caches.lock begin
            d.pipeline_compiles_refused += 1
            # `spirv_content_hash`, not `Base.hash`, which samples large vectors.
            push!(d.pipeline_compile_misses, string(name, " spirv=", string(spirv_content_hash(spirv), base=16),
                                                    " (", length(spirv), " bytes)"))
        end
    end
    return first(create(flags))
end

"""
    no_pipeline_compilation(f; ctx = Device(VulkanAPI())) -> f()

Run `f` with `ctx`'s driver forbidden to compile pipelines, which proves the
`VkPipelineCache` seeded from disk serves them (a fast run alone could be the
in-memory caches). Clears `ctx`'s kernel caches and its refusal counters first.
A refusal does not throw: [`createpipeline`](@ref) records it and compiles.

    no_pipeline_compilation() do
        run_the_workload()
    end
    Device(VulkanAPI()).diag.pipeline_compiles_refused == 0    # nothing needed the driver's compiler
"""
function no_pipeline_compilation(f; ctx::LavaDevice = Device(VulkanAPI()))
    d = ctx.diag
    old = d.no_pipeline_compile
    clear_kernel_cache!(ctx)
    d.pipeline_compiles_refused = 0
    empty!(d.pipeline_compile_misses)
    d.no_pipeline_compile = true
    try
        return f()
    finally
        d.no_pipeline_compile = old
    end
end

const MAX_PIPELINE_CACHE_SIZE = Ref(1024)

# The device's default subgroup width, not the min/max it can be pinned to.
# Cached per device: it differs between GPUs (64 on RDNA 3.5), and another
# device's value silently mistiles every kernel sized by it.
function device_subgroup_size(ctx::LavaDevice)
    # 0 means not yet queried.
    ctx.caches.subgroup_size != 0 && return ctx.caches.subgroup_size
    props = VK.get_physical_device_properties_2(ctx.physical_device,
                                                    VK.PhysicalDeviceSubgroupProperties)
    ctx.caches.subgroup_size = Int(props.next.subgroup_size)
end

"""
    max_workgroup_dims(ctx) -> NTuple{3,Int}

The device's `maxComputeWorkGroupSize`: workitems per workgroup along each axis,
queried once. `workgroup_limit(ctx)` bounds their product.
"""
function max_workgroup_dims(ctx::LavaDevice)
    d = ctx.caches.wg_size_dims
    d[1] != 0 && return d
    s = VK.get_physical_device_properties(ctx.physical_device).limits.max_compute_work_group_size
    ctx.caches.wg_size_dims = (Int(s[1]), Int(s[2]), Int(s[3]))
end

"""
    subgroup_size_control(ctx) -> SubgroupSizeControl

The device's `VkPhysicalDeviceSubgroupSizeControlProperties`, queried once.
`compute` says whether a compute pipeline may pin its own subgroup size.
"""
function subgroup_size_control(ctx::LavaDevice)
    c = ctx.caches.subgroup_control
    c === nothing || return c
    p = VK.get_physical_device_properties_2(
            ctx.physical_device, VK.PhysicalDeviceSubgroupSizeControlProperties).next
    ctx.caches.subgroup_control = SubgroupSizeControl(
        Int(p.min_subgroup_size), Int(p.max_subgroup_size),
        (UInt32(p.required_subgroup_size_stages) &
         UInt32(VK.SHADER_STAGE_COMPUTE_BIT)) != 0)
end

"""Whether a compute pipeline on this device can be pinned to `n` lanes per subgroup."""
function can_require_subgroup_size(ctx::LavaDevice, n::Integer)
    c = subgroup_size_control(ctx)
    c.compute && c.min <= n <= c.max
end

"""
    spirvinstructions(spirv) -> iterator of (opcode, words)

The instructions of a SPIR-V module after its 5-word header, each as its opcode
and its words, the first included (`(WordCount << 16) | Opcode`; SPIR-V spec
§2.3). Empty for bytes that are not a module in this byte order; stops at a zero
word count rather than loop forever.
"""
struct SPIRVInstructions{W<:AbstractVector{UInt32}}
    words::W
end
function spirvinstructions(spirv::AbstractVector{UInt8})
    ismodule = length(spirv) >= 20 && length(spirv) % 4 == 0 &&
               reinterpret(UInt32, spirv)[1] == 0x07230203
    return SPIRVInstructions(reinterpret(UInt32, ismodule ? spirv : UInt8[]))
end
function Base.iterate(s::SPIRVInstructions, i = 6)
    i <= length(s.words) || return nothing
    n = Int(s.words[i] >> 16)
    n == 0 && return nothing
    return (UInt16(s.words[i] & 0xffff), view(s.words, i:min(i + n - 1, length(s.words)))), i + n
end
Base.IteratorSize(::Type{<:SPIRVInstructions}) = Base.SizeUnknown()

# Whether the module declares `cap` via OpCapability. Capabilities precede
# OpMemoryModel in a valid module, so the scan stops there.
function spirv_declares_capability(spirv::Vector{UInt8}, cap::UInt32)
    for (op, w) in spirvinstructions(spirv)
        op == Op.OpMemoryModel && break
        op == Op.OpCapability && length(w) >= 2 && w[2] == cap && return true
    end
    return false
end

"""
    spirv_local_size(spirv) -> Int

Threads per workgroup from the module's `OpExecutionMode LocalSize`, or `0`
when not stated literally (e.g. `OpExecutionModeId` with specialisation
constants). Callers must treat `0` as unknown, not small.
"""
function spirv_local_size(spirv::Vector{UInt8})
    for (op, w) in spirvinstructions(spirv)
        # Past the debug/annotation sections there are no more execution modes.
        op == Op.OpTypeVoid && break
        # OpExecutionMode <entry> LocalSize x y z: mode 17, 6 words.
        op == Op.OpExecutionMode && length(w) >= 6 && w[3] == UInt32(17) &&
            return Int(w[4]) * Int(w[5]) * Int(w[6])
    end
    return 0
end

"""The types, array lengths and layout decorations of a module, as far as its
`Workgroup` variables need them."""
struct SPIRVLayouts
    types::Dict{UInt32,Vector{UInt32}}           # result id => the type's words
    constants::Dict{UInt32,UInt64}               # OpConstant result id => value
    strides::Dict{UInt32,Int}                    # ArrayStride
    offsets::Dict{Tuple{UInt32,UInt32},Int}      # (struct, member) => Offset
    matrixstrides::Dict{Tuple{UInt32,UInt32},Int}
    blocks::Set{UInt32}
end
SPIRVLayouts() = SPIRVLayouts(Dict{UInt32,Vector{UInt32}}(), Dict{UInt32,UInt64}(),
                              Dict{UInt32,Int}(), Dict{Tuple{UInt32,UInt32},Int}(),
                              Dict{Tuple{UInt32,UInt32},Int}(), Set{UInt32}())

const SPIRV_TYPE_OPS = (Op.OpTypeBool, Op.OpTypeInt, Op.OpTypeFloat, Op.OpTypeVector,
                        Op.OpTypeMatrix, Op.OpTypeArray, Op.OpTypeStruct, Op.OpTypePointer)

function spirv_workgroup_layout(spirv::AbstractVector{UInt8})
    l = SPIRVLayouts()
    pointees = Dict{UInt32,UInt32}()   # Workgroup pointer type => pointee
    variables = UInt32[]               # the pointee type of each Workgroup variable
    for (op, w) in spirvinstructions(spirv)
        # Types, constants and global variables all precede the first function.
        op == Op.OpFunction && break
        if op == Op.OpDecorate && length(w) >= 3
            w[3] == Dec.Block && push!(l.blocks, w[2])
            w[3] == Dec.ArrayStride && length(w) >= 4 && (l.strides[w[2]] = Int(w[4]))
        elseif op == Op.OpMemberDecorate && length(w) >= 5
            w[4] == Dec.Offset && (l.offsets[(w[2], w[3])] = Int(w[5]))
            w[4] == Dec.MatrixStride && (l.matrixstrides[(w[2], w[3])] = Int(w[5]))
        elseif op in SPIRV_TYPE_OPS && length(w) >= 2
            l.types[w[2]] = collect(w)
            op == Op.OpTypePointer && length(w) >= 4 && w[3] == SC.Workgroup &&
                (pointees[w[2]] = w[4])
        elseif op == Op.OpConstant && length(w) >= 4
            l.constants[w[3]] = length(w) >= 5 ? UInt64(w[4]) | (UInt64(w[5]) << 32) : UInt64(w[4])
        elseif op == Op.OpVariable && length(w) >= 4 && w[4] == SC.Workgroup
            push!(variables, pointees[w[2]])
        end
    end
    return l, variables
end

"""
    spirv_workgroup_bytes(spirv) -> Int

Bytes of workgroup memory the module's `Workgroup` variables take, by the Vulkan
spec's rule for `maxComputeSharedMemorySize`: explicitly laid-out (`Block`)
variables alias each other and take the size of the largest, without padding at
its end; plain variables are placed one after another at the smallest offset the
std430 rules allow, a `Bool` counting as 32 bits. Lava emits one `Block` struct
with a member per `@localmem`.
"""
spirv_workgroup_bytes(spirv::AbstractVector{UInt8}) =
    spirv_workgroup_bytes(spirv_workgroup_layout(spirv)...)

function spirv_workgroup_bytes(l::SPIRVLayouts, types::Vector{UInt32})
    block = 0
    plain = 0
    for T in types
        if T in l.blocks
            block = max(block, explicitsize(l, T, nothing))
        else
            size, align = std430(l, T)
            plain = cld(plain, align) * align + size
        end
    end
    # A module mixing both is invalid SPIR-V; counting both keeps it an upper bound.
    return block + plain
end

function reserve_workgroup_memory(spirv, l::SPIRVLayouts, types::Vector{UInt32},
                                  bytes::Int, minimum::Int)
    all(in(l.blocks), types) ||
        throw(ArgumentError("the Raphael workgroup memory workaround requires explicit layout"))
    alignment = maximum(last(std430(l, T)) for T in types)
    padding = UInt32(cld(minimum - bytes, alignment) * alignment)
    padded = copy(spirv)
    # Shift the entire block. The prefix counts towards the LDS reservation,
    # and member alignment and aliasing are preserved.
    for (op, w) in spirvinstructions(padded)
        op == Op.OpTypeVoid && break
        if op == Op.OpMemberDecorate && length(w) >= 5 && w[4] == Dec.Offset && w[2] in types
            w[5] += padding
        end
    end
    return padded
end

function spirvtype(l::SPIRVLayouts, id::UInt32)
    w = get(l.types, id, nothing)
    w === nothing && throw(ArgumentError(
        "spirv_workgroup_bytes: a Workgroup variable's type %$id is not a type it can size"))
    return w
end

function spirvlength(l::SPIRVLayouts, id::UInt32)
    n = get(l.constants, id, nothing)
    n === nothing && throw(ArgumentError(
        "spirv_workgroup_bytes: array length %$id is not an OpConstant"))
    return Int(n)
end

"""
Size of type `id` in an explicitly laid-out block, Offset and ArrayStride decorations
as written, not counting padding at the end. `member` is the `(struct, index)` the
type is a member of, where a matrix finds its MatrixStride.
"""
function explicitsize(l::SPIRVLayouts, id::UInt32, member)
    w = spirvtype(l, id)
    op = UInt16(w[1] & 0xffff)
    if op == Op.OpTypeInt || op == Op.OpTypeFloat
        return Int(w[3]) ÷ 8
    elseif op == Op.OpTypeVector
        return Int(w[4]) * explicitsize(l, w[3], nothing)
    elseif op == Op.OpTypePointer
        return 8
    elseif op == Op.OpTypeMatrix
        stride = member === nothing ? nothing : get(l.matrixstrides, member, nothing)
        stride === nothing && throw(ArgumentError(
            "spirv_workgroup_bytes: block matrix %$id has no MatrixStride"))
        return stride * (Int(w[4]) - 1) + explicitsize(l, w[3], nothing)
    elseif op == Op.OpTypeArray
        n = spirvlength(l, w[4])
        n == 0 && return 0
        stride = get(l.strides, id, nothing)
        stride === nothing && throw(ArgumentError(
            "spirv_workgroup_bytes: block array %$id has no ArrayStride"))
        return stride * (n - 1) + explicitsize(l, w[3], member)
    elseif op == Op.OpTypeStruct
        size = 0
        for i in 3:length(w)
            m = (id, UInt32(i - 3))
            offset = get(l.offsets, m, nothing)
            offset === nothing && throw(ArgumentError(
                "spirv_workgroup_bytes: block member $(i - 3) of %$id has no Offset"))
            size = max(size, offset + explicitsize(l, w[i], m))
        end
        return size
    end
    throw(ArgumentError("spirv_workgroup_bytes: cannot size opcode $op in a block"))
end

"""`(size, alignment)` of type `id` under the std430 rules, a `Bool` as 32 bits."""
function std430(l::SPIRVLayouts, id::UInt32)
    w = spirvtype(l, id)
    op = UInt16(w[1] & 0xffff)
    if op == Op.OpTypeBool
        return 4, 4
    elseif op == Op.OpTypeInt || op == Op.OpTypeFloat
        n = Int(w[3]) ÷ 8
        return n, n
    elseif op == Op.OpTypePointer
        return 8, 8
    elseif op == Op.OpTypeVector
        c, _ = std430(l, w[3])
        n = Int(w[4])
        return n * c, (n == 2 ? 2 : 4) * c
    elseif op == Op.OpTypeMatrix || op == Op.OpTypeArray
        # A matrix is an array of its column vectors.
        elem, n = op == Op.OpTypeMatrix ? (w[3], Int(w[4])) : (w[3], spirvlength(l, w[4]))
        s, a = std430(l, elem)
        return n * (cld(s, a) * a), a
    elseif op == Op.OpTypeStruct
        size, align = 0, 1
        for i in 3:length(w)
            s, a = std430(l, w[i])
            size = cld(size, a) * a + s
            align = max(align, a)
        end
        return cld(size, align) * align, align
    end
    throw(ArgumentError("spirv_workgroup_bytes: cannot size opcode $op in workgroup memory"))
end

"""
    get_compute_pipeline(ctx, spirv_bytes::Vector{UInt8}, entry_name::String;
                         push_constant_size::Integer=8,
                         needs_tlas_descriptor::Bool=false,
                         name = entry_name) -> LavaComputePipeline

Get or create `ctx`'s compute pipeline for the SPIR-V, cached by content and
layout. A cooperative-matrix module is pinned to `COOPMAT_SUBGROUP` lanes where
the device's default differs and it allows pinning. Throws
[`WorkgroupMemoryExceeded`](@ref), naming the kernel `name`, for a module whose
workgroup memory is more than the device has.
"""
function get_compute_pipeline(ctx::LavaDevice, spirv_bytes::Vector{UInt8}, entry_name::String;
                               push_constant_size::Integer=8,
                               needs_tlas_descriptor::Bool=false,
                               name = entry_name)
    cache_key = hash((spirv_content_hash(spirv_bytes), length(spirv_bytes),
                      entry_name, push_constant_size, needs_tlas_descriptor))
    cached = @lock ctx.caches.lock get(ctx.caches.pipelines, cache_key, nothing)
    if cached !== nothing
        return cached
    end

    # Before any driver object: drivers do not refuse such a pipeline. NVIDIA ran
    # the kernel on garbage and RADV crashed. Locked: `caps` fills its field on
    # first use.
    layout, types = spirv_workgroup_layout(spirv_bytes)
    bytes = spirv_workgroup_bytes(layout, types)
    @lock ctx.caches.lock checkworkgroupmemory(ctx, name, bytes)
    if 0 < bytes < ctx.workgroup_memory_floor
        spirv_bytes = reserve_workgroup_memory(spirv_bytes, layout, types, bytes,
                                               ctx.workgroup_memory_floor)
    end

    dev = ctx.device

    # Unlocked from here to the insert: the driver compiles in `createpipeline`, and
    # `compilekernels!` runs it for a plan's kernels at once. The validation queue has
    # one reader, so draining it takes the lock.
    shader_mod = create_shader_module(dev, spirv_bytes)
    @lock ctx.caches.lock check_validation_errors!("vkCreateShaderModule (compute)", ctx)

    push_ranges = if push_constant_size > 0
        [VK.PushConstantRange(
            VK.SHADER_STAGE_COMPUTE_BIT,
            UInt32(0),
            UInt32(push_constant_size)
        )]
    else
        VK.PushConstantRange[]
    end

    # Descriptor set layout: binding 0 = HWTLAS (only when needs_tlas_descriptor)
    ds_layout = nothing
    ds_layouts = VK.DescriptorSetLayout[]
    if needs_tlas_descriptor
        ds_layout = VK.DescriptorSetLayout(
            dev,
            [VK.DescriptorSetLayoutBinding(
                UInt32(0),
                VK.DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                VK.SHADER_STAGE_COMPUTE_BIT;
                descriptor_count = UInt32(1)
            )]
        )
        push!(ds_layouts, ds_layout)
    end

    layout = VK.PipelineLayout(dev, ds_layouts, push_ranges)

    # Cooperative-matrix kernels index subgroups as `tid ÷ COOPMAT_SUBGROUP`, so
    # on a device with another default width the pipeline is pinned to
    # COOPMAT_SUBGROUP. That is a function of (SPIR-V, device), so `cache_key`
    # need not name it. A device already that wide gets an untouched create-info.
    stage_next = C_NULL
    # Locked: the subgroup queries fill their fields on first use, once per device.
    @lock ctx.caches.lock if spirv_declares_capability(spirv_bytes, Cap.CooperativeMatrixKHR) &&
       device_subgroup_size(ctx) != COOPMAT_SUBGROUP
        if can_require_subgroup_size(ctx, COOPMAT_SUBGROUP)
            stage_next = VK.PipelineShaderStageRequiredSubgroupSizeCreateInfo(
                UInt32(COOPMAT_SUBGROUP))
        else
            # Cannot pin. Only a workgroup of more than one subgroup reads wrong
            # fragments (with one, `tid ÷ 32` is 0 for every lane), so warn
            # rather than refuse: lavapipe has coopmat, 8-lane subgroups and no
            # pinning, and runs valid single-subgroup kernels. Routing gates such
            # as `coopmat_gemm_available` check `can_require_subgroup_size`
            # themselves. A workgroup size of 0 (not literal) counts as unsafe.
            wg = spirv_local_size(spirv_bytes)
            sg = device_subgroup_size(ctx)
            if !(0 < wg <= sg) && !ctx.caches.coopmat_warned
                ctx.caches.coopmat_warned = true
                @warn """
                    $(ctx.device_name) runs $sg-lane subgroups and cannot pin them to \
                    $COOPMAT_SUBGROUP, and this module's workgroup is \
                    $(wg == 0 ? "not a literal" : string(wg)) — more than one subgroup. A \
                    kernel that indexes `tid ÷ $COOPMAT_SUBGROUP` will read another \
                    subgroup's fragment here and return wrong results silently. Kernels \
                    that derive their subgroup from `device_subgroup_size` are fine."""
            end
        end
    end

    stage = VK.PipelineShaderStageCreateInfo(
        VK.SHADER_STAGE_COMPUTE_BIT,
        shader_mod,
        entry_name;
        next = stage_next
    )
    # The capture bits give `pipeline_exec_stats` / `pipeline_exec_ir` data to read.
    flags = VK.PipelineCreateFlag(VK.PIPELINE_CREATE_DISPATCH_BASE_BIT)
    if ctx.pipeline_exec_props_available
        flags |= VK.PipelineCreateFlag(VK.PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR) |
                 VK.PipelineCreateFlag(VK.PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR)
    end
    pipeline = createpipeline(ctx, flags, entry_name, spirv_bytes) do flags
        create_compute_pipeline(ctx, VK.ComputePipelineCreateInfo(stage, layout, -1; flags))
    end

    result = LavaComputePipeline(shader_mod, layout, pipeline, UInt32(push_constant_size),
                                  needs_tlas_descriptor, ds_layout)
    return @lock ctx.caches.lock begin
        # Another thread may have made the same pipeline meanwhile (two kernels with
        # one SPIR-V); its is the one the cache keeps, and ours is collected unused.
        existing = get(ctx.caches.pipelines, cache_key, nothing)
        existing === nothing || return existing
        ctx.caches.pipelines[cache_key] = result
        push!(ctx.caches.pipeline_order, cache_key)
        while length(ctx.caches.pipeline_order) > MAX_PIPELINE_CACHE_SIZE[]
            old_key = popfirst!(ctx.caches.pipeline_order)
            delete!(ctx.caches.pipelines, old_key)
            # Safe to evict: every dispatch `hold!`s its pipeline, so submissions
            # using it keep it alive until they complete.
        end
        result
    end
end

"""Allocate a compute binding for tlas.accel. The caller must hold the pool through
submission completion (or reusable-recording release); this path does not cache it."""
alloc_compute_tlas_descriptor_set(ctx::LavaDevice, pipeline::LavaComputePipeline, tlas) =
    alloc_tlas_descriptor_set(ctx, pipeline.descriptor_set_layout::VK.DescriptorSetLayout, tlas.accel)

"""Allocate and write a binding-0 acceleration-structure descriptor; caller owns pool/set lifetime."""
function alloc_tlas_descriptor_set(ctx::LavaDevice, ds_layout::VK.DescriptorSetLayout, accel)
    dev = ctx.device
    desc_pool = VK.DescriptorPool(dev, UInt32(1), [
        VK.DescriptorPoolSize(
            VK.DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, UInt32(1)),
    ])
    desc_sets = @vk_checked ctx "vkAllocateDescriptorSets (TLAS)" VK.allocate_descriptor_sets(dev,
        VK.DescriptorSetAllocateInfo(desc_pool, [ds_layout]))
    desc_set = desc_sets[1]

    as_write = VK.WriteDescriptorSetAccelerationStructureKHR([accel])
    write_ds = VK.WriteDescriptorSet(
        desc_set, UInt32(0), UInt32(0),
        VK.DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
        VK.DescriptorImageInfo[],
        VK.DescriptorBufferInfo[],
        VK.BufferView[];
        descriptor_count=UInt32(1),
        next=as_write,
    )
    VK.update_descriptor_sets(dev, [write_ds], [])

    return desc_pool, desc_set
end

"""
    create_compute_pipeline(ctx, ci) -> (pipeline, VkResult)

One compute pipeline through `ctx`'s pipeline cache. The result is
`PIPELINE_COMPILE_REQUIRED`, with no usable pipeline, when `ci` forbids
compilation and the cache misses.
"""
function create_compute_pipeline(ctx::LavaDevice, ci::VK.ComputePipelineCreateInfo)
    dev = ctx.device
    if LARGE_STACK_PIPELINE
        # `.vks` holds the non-dispatchable handle's UInt64, passed as a pointer.
        raw = ctx.pipeline_cache.vks
        cache_handle = raw isa Ptr ? raw : Ptr{Cvoid}(UInt(raw))
        ci_low = convert(VK._ComputePipelineCreateInfo, ci)
        vk_ci_ref = Ref(ci_low.vks)
        pipeline_out = Ref(Ptr{Cvoid}(C_NULL))
        vk_result = GC.@preserve ci_low vk_ci_ref pipeline_out create_compute_pipeline_large_stack(
            ctx, dev.vks, cache_handle,
            Ptr{Cvoid}(pointer_from_objref(vk_ci_ref)),
            Ptr{Cvoid}(pointer_from_objref(pipeline_out)))
        vk_result == VK_PIPELINE_COMPILE_REQUIRED && return nothing, VK.PIPELINE_COMPILE_REQUIRED
        vk_result != 0 && error("vkCreateComputePipelines failed with VkResult $vk_result")
        parent = VK.handle(dev)
        return VK.Pipeline(pipeline_out[], x -> VK._destroy_pipeline(parent, x), dev), VK.SUCCESS
    end
    pipelines, code = @vk_checked ctx "vkCreateComputePipelines" VK.create_compute_pipelines(
        dev, [ci]; pipeline_cache = ctx.pipeline_cache)
    return pipelines[1], code
end
