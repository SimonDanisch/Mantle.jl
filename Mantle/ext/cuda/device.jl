"""
A CUDA context and one ordered stream for native KI array kernels.

Public array operations derive this device from `CUDABackend`, which carries no
array context. The caller must make the arrays' context current before entering
those operations. Explicit argument conversion rejects arrays from another
context; automatic device selection from array ownership is not implemented.
"""
mutable struct CUDADevice <: Mantle.Device
    dev::CUDA.CuDevice
    context::CUDA.CuContext
    stream::CUDA.CuStream
    backend::CUDA.CUDABackend
    caps::Union{Nothing,DeviceCaps}
    debug::Mantle.DebugConfig
    retired::Bool
end

function CUDADevice(dev::CUDA.CuDevice=CUDA.device(); context=CUDA.context(dev), backend=CUDA.CUDABackend())
    CUDA.context!(context)
    d = CUDADevice(dev, context, CUDA.CuStream(), backend, nothing, Mantle.DebugConfig(), false)
    Mantle.adopt!(d)
    return d
end

@inline function Mantle.adopt!(d::CUDADevice)
    Mantle.refuseretired(d)
    CUDA.context() == d.context || CUDA.context!(d.context)
    CUDA.stream() == d.stream || CUDA.stream!(d.stream)
    return d
end

function Mantle.makedevice(::CUDAAPI, select, debug::Mantle.DebugConfig)
    debug == Mantle.DebugConfig() || throw(ArgumentError(
        "CUDA does not implement Mantle's validation options; use the default DebugConfig"))
    select === nothing && return CUDADevice(CUDA.device(); context=CUDA.context())
    dev = collect(CUDA.devices())[Mantle.selectdevice(select, Mantle.devices(CUDAAPI()))]
    return CUDADevice(dev)
end

Mantle.devices(::CUDAAPI) = [DeviceInfo(i, CUDA.name(dev),
    CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_INTEGRATED) == 1 ? :integrated : :discrete,
    "CUDA $(CUDA.driver_version())") for (i, dev) in enumerate(CUDA.devices())]

# Native backends are device-independent values. Keep a stable Mantle device for
# each current CUDA device/backend configuration in core's existing registry.
function Mantle.Device(backend::CUDA.CUDABackend)
    dev = CUDA.device()
    ctx = CUDA.context()
    slot = Mantle.deviceslot(CUDAAPI())
    @lock slot.lock begin
        for ref in slot.live
            d = ref.value
            d isa CUDADevice && !d.retired && d.context == ctx && d.backend == backend && return d
        end
        d = CUDADevice(dev; context=ctx, backend)
        push!(slot.live, WeakRef(d))
        slot.default === nothing && (slot.default = d)
        return d
    end
end

Mantle.devicename(d::CUDADevice) = CUDA.name(d.dev)
Mantle.syncbackend(::CUDADevice) = CUDAAPI()
Mantle.retired(d::CUDADevice) = d.retired
function Mantle.retire!(d::CUDADevice)
    d.retired && return nothing
    Mantle.waitidle(d)
    d.retired = true
    return nothing
end
function Mantle.remakedevice(d::CUDADevice, debug::Mantle.DebugConfig)
    debug == Mantle.DebugConfig() || throw(ArgumentError(
        "CUDA does not implement Mantle's validation options; use the default DebugConfig"))
    return CUDADevice(d.dev; context=d.context, backend=d.backend)
end
Mantle.waitidle(d::CUDADevice) = (Mantle.adopt!(d); CUDA.synchronize(d.stream); nothing)
Mantle.awaitwrites(d::CUDADevice) = Mantle.waitidle(d)
function Mantle.basealignment(a::CUDA.CuArray)
    # Querying pointer(a) marks CUDA managed memory as escaped and can wait for
    # another stream. The location query reads its address without claiming it.
    base, offset = Mantle.GPUArrays.memory_location(a)
    return Mantle.powalign(base + UInt(offset))
end
Mantle.isdevicearray(::CUDA.CuDeviceArray) = true
Mantle.devicebuffertype(::CUDADevice, ::Type{T}, n::Int) where {T} =
    CUDA.CuDeviceArray{T,n,CUDA.AS.Global}
Mantle.argtype(d::CUDADevice, x) = Core.Typeof(KI.argconvert(d, x))

# The current KI local-memory contract uses static shared allocations. The opt-in
# dynamic shared-memory limit is intentionally not exposed as available storage.
function cuda_caps(capability::VersionNumber, shared::Int, threads::Int,
                   cores::Int, resident_threads::Int)
    # This lowering uses m16n8k16 register MMA, introduced with SM80. Older
    # devices retain scalar kernels until their distinct matrix atom is supplied.
    matrix = capability >= v"8.0"
    shapes = matrix ? [MatrixShape(Float16, Float32, 16, 16, 16, SubgroupScope())] : MatrixShape[]
    # The mapped loads and stores (`cuda/mapped_matrix.jl`) know the m16n8k16 register
    # layout of the one shape the table lists. No scheduling barrier: NVVM has none
    # `compiler_phase_boundary` could lower to. Bounded accesses select.
    DeviceCaps(matrix, matrix ? 16 : 0, 32, 32, shared, threads,
               cores, resident_threads ÷ 32, NTuple{4,Int}[], shapes,
               Shaders.MatrixShapeRange[], matrix, false, false, Int64)
end

function Mantle.caps(d::CUDADevice)
    d.caps === nothing || return d.caps
    attr(name) = Int(CUDA.attribute(d.dev, name))
    d.caps = cuda_caps(CUDA.capability(d.dev),
        attr(CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK),
        attr(CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
        attr(CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
        attr(CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR))
end

"""Free device memory now (`cuMemGetInfo` in the device's context), the bound the placer
checks an arena against."""
Mantle.capacity(d::CUDADevice) = CUDA.context!(CUDA.free_memory, d.context)
Mantle.maxalloc(d::CUDADevice) = Int(CUDA.totalmem(d.dev))

KI.allocate(d::CUDADevice, ::Type{T}, dims::Tuple) where {T} =
    (Mantle.adopt!(d); KI.allocate(d.backend, T, dims))
KI.synchronize(d::CUDADevice) = Mantle.waitidle(d)
KI.copyto!(d::CUDADevice, dst, src) = (Mantle.adopt!(d); KI.copyto!(d.backend, dst, src))
KI.argconvert(d::CUDADevice, x) = KI.argconvert(d.backend, x)
function KI.argconvert(d::CUDADevice, x::CUDA.CuArray)
    CUDA.context(x) == d.context || throw(ArgumentError("CUDA array belongs to another context"))
    return KI.argconvert(d.backend, x)
end
KI.supports_shuffle(d::CUDADevice, ::Type{T}) where {T} = KI.supports_shuffle(d.backend, T)
for name in (:functional, :supports_float64, :supports_atomics, :supports_unified,
             :supports_subgroups, :supports_linear_subgroups,
             :supports_independent_subgroups, :supports_partitionable_subgroups)
    @eval KI.$name(d::CUDADevice) = KI.$name(d.backend)
end
for name in (:max_work_group_size, :max_work_group_dims, :max_num_groups,
             :sub_group_size, :multiprocessor_count)
    @eval KI.$name(d::CUDADevice) = (Mantle.adopt!(d); KI.$name(d.backend))
end
KI.record_event(d::CUDADevice) = (Mantle.adopt!(d); KI.record_event(d.backend))
KI.wait_event(d::CUDADevice, event::CUDA.CuEvent) =
    (Mantle.adopt!(d); KI.wait_event(d.backend, event))
Adapt.adapt_storage(d::CUDADevice, x) = (Mantle.adopt!(d); Adapt.adapt_storage(d.backend, x))

function KI.kernel_function(d::CUDADevice, f::F, tt::TT=Tuple{}; kwargs...) where {F,TT}
    Mantle.adopt!(d)
    native = KI.kernel_function(d.backend, f, tt; kwargs...)
    return KI.Kernel(d, native)
end

# Keep the Mantle device in the callable kernel: a launch from another task must
# adopt the owning context and stream even when the kernel is already compiled.
function KI.launch(k::KI.Kernel{CUDADevice}, groups::Dims{3}, items::Dims{3}, args::Tuple; kwargs...)
    d = k.backend
    Mantle.adopt!(d)
    haskey(kwargs, :stream) && kwargs[:stream] != d.stream &&
        throw(ArgumentError("Mantle CUDA kernels launch on their device's stream"))
    # CUDACore's KI launch constructs a KernelCall from these ORIGINAL arrays.
    # Its managed-memory handoff orders this stream after prior array uses;
    # forwarding only device pointers would discard those dependencies.
    KI.launch(k.kern, groups, items, args; kwargs...)
end
KI.max_work_group_size(k::KI.Kernel{CUDADevice}) =
    (Mantle.adopt!(k.backend); KI.max_work_group_size(k.kern))
KI.launch_configuration(k::KI.Kernel{CUDADevice}; kwargs...) =
    (Mantle.adopt!(k.backend); KI.launch_configuration(k.kern; kwargs...))
