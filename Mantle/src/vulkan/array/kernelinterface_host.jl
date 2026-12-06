# Host side of `KernelInterface` (KI) for `LavaDevice`: the methods that need a
# device. Device-side intrinsics are in Lava's
# `device/kernelinterface.jl`. `caps(::LavaDevice)` is `Shaders.caps` (imported in
# `Mantle.jl`); KI derives `matrix_shapes`, `supports`, `bestshape` and
# `wggranularity` from it.

import KernelInterface as KI

# `synchronize`, `allocate`, `get_backend` and `supports_unified` are shared
# with KernelAbstractions 0.10 and implemented in `ka_backend.jl`.
KI.supports_atomics(::LavaDevice) = true
# KI's fallback is `false`; every Lava device enables `shaderFloat64`.
KI.supports_float64(::LavaDevice) = true

# Element types for `shfl` and `shfl_down`, read from `KI_SHFL_TYPES`, the list
# the device-side methods are generated from.
KI.supports_subgroups(::LavaDevice) = true
KI.supports_shuffle(::LavaDevice, ::Type{T}) where {T} = T in KI_SHFL_TYPES

# `VK_NV_cooperative_matrix2` features as reported at device creation.
Shaders.supports_tensor_addressing(b::LavaDevice) = b.coopmat2.tensor_addressing
Shaders.supports_coopmat_perelement(b::LavaDevice) = b.coopmat2.per_element_operations
Shaders.supports_coopmat_reduce(b::LavaDevice) = b.coopmat2.reductions
Shaders.supports_flexible_coopmat_shapes(b::LavaDevice) = b.coopmat2.flexible_dimensions

"""
    KI.sub_group_size(backend) -> Int

The device's reported subgroup width: 32 on NVIDIA, 32 or 64 on RDNA3, 8 on
lavapipe. Kernels must not hard-code it.
"""
KI.sub_group_size(backend::LavaDevice) = caps(backend).subgroup

KI.max_work_group_size(backend::LavaDevice) = caps(backend).workgrouplimit

KI.max_work_group_dims(backend::LavaDevice) = max_workgroup_dims(backend)

KI.max_num_groups(backend::LavaDevice) = backend.max_wg_dims

KI.multiprocessor_count(backend::LavaDevice) = caps(backend).cores

# The device limit; the per-kernel limit under register pressure can be lower
# but is not queried.
KI.max_work_group_size(k::KI.Kernel{LavaDevice}) = KI.max_work_group_size(k.backend)

"""
    rangefreegroup(k::KI.Kernel{LavaDevice}) -> Int

The work-group size of a 1-D launch of `k` that names none, passed explicitly:
KernelInterface's configured size, which a call with `ndrange` alone clamps to the
range. Lava compiles the size into the kernel, so the clamp made every length below
it a kernel and pipeline of its own (each `fill!` of a short array). Large launches
get the same groups as before; a short one runs one group, and its kernel checks
the bounds.
"""
rangefreegroup(k::KI.Kernel{LavaDevice}) = KI.launch_configuration(k).workgroupsize

"""
    KI.argconvert(::LavaDevice, a)

Device-side value for KI's type derivation; holds no resource. `KI.launch`
receives the original arguments and holds their resources itself.
"""
KI.argconvert(::LavaDevice, a::LavaArray{T,N}) where {T,N} =
    LavaDeviceArray{T,N}(Ptr{T}(bda_address(a)), a.dims)
KI.argconvert(::LavaDevice, x) = x

# `tt` is ignored: the signature is compiled from the actual arguments at
# launch. `name` is ignored: kernels are named after their function.
KI.kernel_function(backend::LavaDevice, @nospecialize(f), @nospecialize(tt) = Tuple{};
                   name = nothing, kwargs...) =
    KI.Kernel(backend, f)

function KI.launch(k::KI.Kernel{LavaDevice}, groups::Dims{3}, items::Dims{3}, args::Tuple;
                   kwargs...)
    isempty(kwargs) ||
        throw(ArgumentError("Lava kernels take no launch keywords besides KernelInterface's, got $(keys(kwargs))"))
    oneshot!(batchqueue(k.backend); tag = :launch) do e
        kilaunchinto!(e, k.backend, k.kern, args, groups, items)
    end
    return nothing
end

"Record a KI launch into an existing submission, retaining its original resources."
function kilaunchinto!(e, dev::LavaDevice, kern::K, args::Tuple, groups, items) where {K}
    # Resolve top-level `Buffer`/`GPURef` arguments to their arrays as
    # `dispatch!` does; otherwise they fail compilation as non-bitstype.
    args = argmap(storage, args)
    # Before Adapt, which strips the hwtlas.
    tlas    = find_tlas_in_args(args)
    # A KI kernel's signature has no ndrange, so any host range answers.
    touches = kitouches(dev, kern, args, groups .* items)
    owner = e.owner
    holdleaves!(owner, kern)
    holdleaves!(owner, args)
    adaptor = LavaAdaptor(owner)
    adapted = argmap(a -> Adapt.adapt(adaptor, a), args)
    # As in `emitlaunch!`, but a KI kernel's signature is its arguments alone.
    readonly = readonlymask(nothing, touches, args)
    kilaunchwith!(e, kern, adapted, groups, items, tlas, readonly)
    return nothing
end

"Submit a sequence of one-dimensional KI launches together, with ordered memory access."
function runlaunches!(dev::LavaDevice, launches)
    # KA constructors and unspecified workgroup sizes use their ordinary launch path.
    # A single KI launch also skips the generic launch/configuration round trip.
    if isempty(launches) || !all(l -> l.workgroup_bound === nothing && l.ndrange isa Integer && l.ndrange > 0 &&
            0 < l.group <= min(KI.max_work_group_size(dev), KI.max_work_group_dims(dev)[1]) &&
            cld(l.ndrange, l.group) <= KI.max_num_groups(dev)[1] &&
            !buildskernel(l.kern, dev), launches)
        return invoke(runlaunches!, Tuple{Any,Any}, dev, launches)
    end
    oneshot!(batchqueue(dev); tag = :launches) do e
        for (i, l) in enumerate(launches)
            if i > 1
                both = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
                memorybarrier!(e.cmd, dev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, both, both)
            end
            groups = (cld(Int(l.ndrange), l.group), 1, 1)
            Base.invokelatest(kilaunchinto!, e, dev, l.kern, l.args, groups, (l.group, 1, 1))
        end
    end
    return nothing
end

# `ka_launch!` drops `all_args[1]`, where the KA path passes the kernel function; a KI
# kernel passes a zero-sized `nothing` there.
# `::K`, as `launchwith!` has it: a function only passed on is not specialised on.
@noinline kilaunchwith!(e, kern::K, args::Tuple, groups, items, tlas, readonly) where {K} =
    ka_launch!(e, kern, (nothing, args...), groups, items, tlas, readonly)
