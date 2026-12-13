"""One software TLAS for triangle instances and world-space procedural boxes."""
mutable struct SoftwareTLAS{D,T} <: Raycore.AbstractAccel
    backend::D
    tlas::T
    procedural::Any
    dirty::Bool
end

SoftwareTLAS(backend; primtype) =
    SoftwareTLAS(backend, Raycore.TLAS(backend; primtype), nothing, true)

"""Select procedural traversal using the device's ray-query capability."""
procedural_accel(backend, primtype; hardware::Bool=true) =
    procedural_accel(backend, primtype, Val(hardware && supports_procedural_traversal(backend)))

procedural_accel(backend, primtype, ::Val{true}) = HWTLAS{primtype}(backend)
procedural_accel(backend, primtype, ::Val{false}) = SoftwareTLAS(backend; primtype)

const SOFTWARE_PROCEDURAL_HANDLE = Raycore.TLASHandle(typemax(UInt32))

supports_procedural_traversal(::SoftwareTLAS) = true
Base.push!(t::SoftwareTLAS, mesh::GeometryBasics.Mesh, args...; kw...) =
    (t.dirty = true; push!(t.tlas, mesh, args...; kw...))

function Base.delete!(t::SoftwareTLAS, handle::Raycore.TLASHandle)
    if handle == SOFTWARE_PROCEDURAL_HANDLE
        t.procedural === nothing && return false
        Raycore.set_procedural_boxes!(t.tlas, nothing)
        t.procedural = nothing
        t.dirty = true
        return true
    end
    removed = delete!(t.tlas, handle)
    t.dirty |= removed
    return removed
end

function Raycore.sync!(t::SoftwareTLAS)
    Raycore.sync!(t.tlas)
    t.dirty = false
    return t
end

Raycore.set_opaque!(t::SoftwareTLAS, handle::Raycore.TLASHandle, opaque::Bool) =
    Raycore.set_opaque!(t.tlas, handle, opaque)
Raycore.set_visible!(t::SoftwareTLAS, handle::Raycore.TLASHandle, visible::Bool) =
    Raycore.set_visible!(t.tlas, handle, visible)
Raycore.instancecount(t::SoftwareTLAS, handle::Raycore.TLASHandle) =
    Raycore.instancecount(t.tlas, handle)
Raycore.update_transforms!(t::SoftwareTLAS, handle::Raycore.TLASHandle, transforms) =
    Raycore.update_transforms!(t.tlas, handle, transforms)
Raycore.world_bound(t::SoftwareTLAS) = Raycore.world_bound(t.tlas)
Raycore.n_instances(t::SoftwareTLAS) = Raycore.n_instances(t.tlas) + (t.procedural !== nothing)

function push_procedural!(t::SoftwareTLAS, boxes, payload)
    t.procedural === nothing || throw(ArgumentError("Only one procedural payload can be attached"))
    isempty(boxes) && throw(ArgumentError("No procedural boxes to trace"))
    device_boxes = KernelAbstractions.get_backend(boxes) == t.backend ? boxes : devicearray(t.backend, boxes)
    Raycore.set_procedural_boxes!(t.tlas, device_boxes)
    t.procedural = payload
    t.dirty = true
    return SOFTWARE_PROCEDURAL_HANDLE
end

struct SoftwareAccel{T,P,O} <: Raycore.AbstractAdaptedAccel
    tlas::T
    payload::P
    opacity::Val{O}
end
Adapt.@adapt_structure SoftwareAccel

function Adapt.adapt_structure(to, t::SoftwareTLAS)
    Raycore.sync!(t)
    tlas = Adapt.adapt(to, t.tlas)
    p = t.procedural
    return p === nothing ? tlas : SoftwareAccel(tlas, Adapt.adapt(to, p), Val(procedural_opaque(p)))
end

struct SoftwareCandidate
    origin::Point3f
    direction::Vec3f
    primitive::UInt32
    t_min::Float32
    t_max::Float32
end

@inline candidate_object_ray(q::SoftwareCandidate) = (q.origin, q.direction)
@inline candidate_primitive_index(q::SoftwareCandidate) = Int(q.primitive) + 1
@inline candidate_t_min(::Any) = 0f0
@inline candidate_t_max(::Any) = Inf32
@inline candidate_t_min(q::SoftwareCandidate) = q.t_min
@inline candidate_t_max(q::SoftwareCandidate) = q.t_max

@inline function software_box_visitor(payload, ::Val{Stop}) where {Stop}
    return function (record, ray, entry, exit, primitive, far)
        q = SoftwareCandidate(ray.o, ray.d, primitive, entry, exit)
        miss = procedural_miss(payload)
        hit = procedural_candidate(payload, miss, q)
        entry <= hit.t <= exit && hit.t < miss.t || return (record, far, false)
        generated = Raycore.HitRecord(hit.t, packbest(hit), typemax(UInt32), primitive,
                                     UInt32(0), Raycore.HIT_GENERATED)
        return (generated, hit.t, Stop)
    end
end

@inline Raycore.closest_hit_record(a::SoftwareAccel, ray::Raycore.AbstractRay, mask::Integer) =
    Raycore.closest_hit_record(a.tlas, ray, mask, Raycore.everything, software_box_visitor(a.payload, Val(false)))

@inline Raycore.any_hit_record(a::SoftwareAccel, ray::Raycore.AbstractRay, mask::Integer) =
    Raycore.any_hit_record(a.tlas, ray, mask, Raycore.everything, software_box_visitor(a.payload, Val(true)))

@inline function Raycore.transparent_hits(a::SoftwareAccel, ray::Raycore.AbstractRay, mask::Integer,
                                         capacity::Val, limit::Integer)
    opaque = a.opacity === Val(true)
    visit_opaque = opaque ? software_box_visitor(a.payload, Val(true)) : nothing
    visit_transparent = opaque ? nothing : software_box_visitor(a.payload, Val(false))
    return Raycore.transparent_hits(a.tlas, ray, mask, capacity, limit, visit_opaque, visit_transparent)
end

@inline Raycore.miss_primitive(a::SoftwareAccel) = Raycore.miss_primitive(a.tlas)
@inline software_best(a::SoftwareAccel, r) = unpackbest(typeof(procedural_miss(a.payload)), r.a)

@inline function Raycore.hit_primitive(a::SoftwareAccel, r::Raycore.HitRecord)
    r.kind == Raycore.HIT_GENERATED &&
        return procedural_commit(a.payload, software_best(a, r), r.primitive, r.t, Raycore.miss_primitive(a))
    return Raycore.hit_primitive(a.tlas, r)
end

@inline function Raycore.hit_barycentric(a::SoftwareAccel, r::Raycore.HitRecord)
    r.kind == Raycore.HIT_GENERATED && return procedural_bary(a.payload, software_best(a, r))
    return Raycore.hit_barycentric(a.tlas, r)
end
