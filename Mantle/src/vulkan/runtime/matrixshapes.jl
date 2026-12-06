# Queries of the driver's cooperative-matrix table, `ctx.coopmat_shapes`, read
# at device creation. `caps(ctx)` fills `DeviceCaps.shapes` from `matrixshapes`.

# `VkComponentTypeKHR` codes in order (code = index - 1), only the types Lava
# maps; an unmapped type matches no shape. The inverse is derived from this one
# table so the two cannot disagree.
const VK_COMPONENT_TYPES = (Float16, Float32, Float64, Int8, Int16, Int32, Int64,
                            UInt8, UInt16, UInt32, UInt64)

vkcomponenttype(::Type{T}) where {T} =
    (i = findfirst(==(T), VK_COMPONENT_TYPES); i === nothing ? nothing : UInt32(i - 1))

"The Julia type a `VkComponentTypeKHR` code names, or `nothing` if Lava has none."
juliacomponenttype(code::Integer) =
    (1 <= code + 1 <= length(VK_COMPONENT_TYPES)) ? VK_COMPONENT_TYPES[code+1] : nothing

const VK_SCOPE_SUBGROUP = UInt32(3)
const VK_SCOPE_WORKGROUP = UInt32(2)

"""
    matrixshapes(ctx) -> Vector{MatrixShape}

The driver's cooperative-matrix table as [`MatrixShape`](@ref)s, so kernels
pick tiles from what the device reports. Entries with an unmapped component type
or scope are dropped.
"""
function matrixshapes(ctx::LavaDevice)
    out = MatrixShape[]
    ctx.coopmat_available || return out
    for s in ctx.coopmat_shapes
        ab = juliacomponenttype(s.ab_type)
        acc = juliacomponenttype(s.c_type)
        (ab === nothing || acc === nothing) && continue
        scope = s.scope == VK_SCOPE_SUBGROUP  ? SubgroupScope()  :
                s.scope == VK_SCOPE_WORKGROUP ? WorkgroupScope() : nothing
        scope === nothing && continue
        push!(out, MatrixShape(ab, acc, s.M, s.N, s.K, scope))
    end
    return out
end

"The additional subgroup matrix shapes admitted by the driver's flexible dimensions."
function matrixshaperanges(ctx::LavaDevice)
    out = Shaders.MatrixShapeRange[]
    ctx.coopmat2.flexible_dimensions || return out
    limits = VK.get_physical_device_properties_2(ctx.physical_device,
        VK.PhysicalDeviceCooperativeMatrix2PropertiesNV).next
    maximum_dimension = Int(limits.cooperative_matrix_flexible_dimensions_max_dimension)
    properties = unwrap(VK.get_physical_device_cooperative_matrix_flexible_dimensions_properties_nv(ctx.physical_device))
    for p in properties
        p.scope == VK.SCOPE_SUBGROUP_KHR && !p.saturating_accumulation || continue
        p.a_type == p.b_type && p.c_type == p.result_type || continue
        ab = juliacomponenttype(UInt32(p.a_type)); acc = juliacomponenttype(UInt32(p.c_type))
        (ab === nothing || acc === nothing) && continue
        granularity = MatrixShape(ab, acc, Int(p.m_granularity), Int(p.n_granularity),
                                  Int(p.k_granularity), SubgroupScope())
        push!(out, Shaders.MatrixShapeRange(granularity, maximum_dimension))
    end
    out
end

"""
    coopmat_shape(ctx, T, M, N, K) -> Bool

Whether the device implements a subgroup-scope `M×N×K` cooperative-matrix tile
with A/B operand type `T`. `T` is matched, not only the extents: devices list
16×16×16 for both Float16 and Int8 operands, and an extent-only match emits
instructions the device cannot run. The accumulator type is not checked.
"""
function coopmat_shape(ctx::LavaDevice, ::Type{T}, M::Integer, N::Integer,
                       K::Integer) where {T}
    ctx.coopmat_available || return false
    want = vkcomponenttype(T)
    want === nothing && return false
    any(s -> s.M == M && s.N == N && s.K == K &&
             s.ab_type == want && s.scope == VK_SCOPE_SUBGROUP,
        ctx.coopmat_shapes)
end
