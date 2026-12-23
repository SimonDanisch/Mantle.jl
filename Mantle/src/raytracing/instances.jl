# Portable instance records: one `Raycore.InstanceRecord` (transform, custom index,
# mask) per instance, a device array per batch. Each backend converts them to its
# driver's records at build and refit, adding the geometry reference.

"""
    update_instance_records_kernel!(records, transforms)

Write `transforms[i]` into `records[i]`, keeping each record's own custom index
and mask so per-instance ids survive a transform update. A KernelInterface
kernel, one work item per transform; `records` may be longer than `transforms`.
"""
function update_instance_records_kernel!(records, transforms)
    i = KI.get_global_id().x
    i <= length(transforms) || return nothing   # the launch is whole workgroups
    @inbounds old = records[i]
    @inbounds records[i] = Raycore.InstanceRecord(transforms[i], old.id, old.mask)
    return nothing
end

"""
    instancerecord(::Type{R}, transform, id, mask, geometry, opaque) -> R

The driver's instance record `R` of one instance: its `transform` (a `Mat3x4f`), its 24-bit
custom index `id`, its 8-bit `mask`, its `geometry` ([`geometryvalue`](@ref)), opaque or not
whatever that geometry was built as. Each backend packs it for its record type.
"""
function instancerecord end

"""
    driverplacement(r::Raycore.InstanceRecord) -> (transform, mask)

The transform and mask a driver gets for `r`. Drivers need an invertible transform: Vulkan
requires one, and Metal drops an instance built without one until the next build, whatever a
refit writes. A singular transform (scale zero, say) becomes a small one that no ray sees.
"""
@inline function driverplacement(r::Raycore.InstanceRecord; scale::Float32 = 1f-6)
    m = r.transform
    abs(det(m[SOneTo(3), SOneTo(3)])) >= floatmin(Float32) && return (m, r.mask)
    small = Mat3x4f(scale, 0, 0, m[4, 1], 0, scale, 0, m[4, 2], 0, 0, scale, m[4, 3])
    return (small, zero(r.mask))
end

"""
    instances_kernel!(native, shading, records, offset, n, geometry, keep, opaque)

One batch's instances into the two arrays a build reads: `shading[offset + i] =
records[i]`, which hits read transforms from, and `native[offset + i]`, the
driver record from [`instancerecord`](@ref), with the custom index cut to the 24 bits every
driver keeps and the mask ANDed with `keep`: 0 for a hidden batch, else `0xff`.
[`driverplacement`](@ref) says what a singular transform becomes.
"""
function instances_kernel!(native, shading, records, offset::Int32, n::Int32,
                           geometry, keep::UInt32, opaque::Bool)
    i = KI.get_global_id(Int32).x
    i <= n || return nothing   # the launch is whole workgroups
    @inbounds r = records[i]
    j = offset + i
    @inbounds shading[j] = r
    transform, mask = driverplacement(r)
    @inbounds native[j] = instancerecord(eltype(native), transform, r.id & 0x00ffffff, mask & keep,
                                         geometry, opaque)
    return nothing
end
