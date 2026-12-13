"""A software triangle TLAS with one world-space procedural geometry."""
mutable struct SoftwareTLAS{D,T} <: Raycore.AbstractAccel
    backend::D
    triangles::T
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
    (t.dirty = true; push!(t.triangles, mesh, args...; kw...))

function Base.delete!(t::SoftwareTLAS, handle::Raycore.TLASHandle)
    if handle == SOFTWARE_PROCEDURAL_HANDLE
        t.procedural === nothing && return false
        t.procedural = nothing
        t.dirty = true
        return true
    end
    removed = delete!(t.triangles, handle)
    t.dirty |= removed
    return removed
end

function Raycore.sync!(t::SoftwareTLAS)
    Raycore.sync!(t.triangles)
    t.dirty && KernelAbstractions.synchronize(t.backend)
    t.dirty = false
    return t
end

Raycore.set_opaque!(t::SoftwareTLAS, handle::Raycore.TLASHandle, opaque::Bool) =
    Raycore.set_opaque!(t.triangles, handle, opaque)
Raycore.set_visible!(t::SoftwareTLAS, handle::Raycore.TLASHandle, visible::Bool) =
    Raycore.set_visible!(t.triangles, handle, visible)

function Raycore.world_bound(t::SoftwareTLAS)
    triangles = Raycore.world_bound(t.triangles)
    return t.procedural === nothing ? triangles : union(triangles, t.procedural.bounds)
end

@kernel inbounds=true function write_software_leaves!(nodes, @Const(boxes), @Const(order))
    i = @index(Global)
    index = length(boxes) - 1 + i
    primitive = order[i]
    box = boxes[primitive]
    nodes[index] = Raycore.BVHNode2(box.p_min, box.p_max, Point3f(0), Point3f(0),
        Raycore.INVALID_NODE, UInt32(primitive - 1), nodes[index].parent)
end

"""Build a software LBVH over boxes, keeping each original primitive index."""
function software_box_tree(boxes)
    bounds = reduce(union, boxes)
    extent = Raycore.morton_extent(bounds)
    codes = map(boxes) do box
        center = 0.5f0 * (box.p_min + box.p_max)
        Raycore.morton_code_30bit(Point3f((center - bounds.p_min) ./ extent))
    end
    cpu = KernelAbstractions.CPU()
    order = sortperm(codes)
    n = length(boxes)
    sorted = devicearray(cpu, codes[order])
    nodes = Raycore.lbvh_topology(cpu, sorted, n)
    device_boxes = devicearray(cpu, boxes)
    device_order = devicearray(cpu, Int32.(order))
    write_software_leaves!(cpu)(nodes, device_boxes, device_order; ndrange=n)
    Raycore.refit_lbvh!(nodes, n, Raycore.BoxLeaves(), cpu)
    return Array(nodes), bounds
end

function push_procedural!(t::SoftwareTLAS, boxes, payload)
    t.procedural === nothing || throw(ArgumentError("Only one procedural payload can be attached"))
    isempty(boxes) && throw(ArgumentError("No procedural boxes to trace"))
    nodes, bounds = software_box_tree(boxes)
    t.procedural = (; nodes=devicearray(t.backend, nodes), payload, bounds)
    t.dirty = true
    return SOFTWARE_PROCEDURAL_HANDLE
end

struct SoftwareAccel{T,N,P,O} <: Raycore.AbstractAdaptedAccel
    triangles::T
    nodes::N
    payload::P
    opacity::Val{O}
end
Adapt.@adapt_structure SoftwareAccel

function Adapt.adapt_structure(to, t::SoftwareTLAS)
    Raycore.sync!(t)
    triangles = Adapt.adapt(to, t.triangles)
    p = t.procedural
    return p === nothing ? triangles :
        SoftwareAccel(triangles, p.nodes, p.payload, Val(procedural_opaque(p.payload)))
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

@noinline function software_procedural_hit(a::SoftwareAccel, ray, mask, upper)
    mask & 0xff == 0 && return Raycore.HitRecord()
    best = procedural_miss(a.payload)
    far = min(Float32(upper), ray.t_max)
    selected = Raycore.INVALID_NODE
    inverse = Raycore.safe_invdir(ray.d)
    stack = MVector{64,UInt32}(undef)
    top = Int32(1)
    @inbounds stack[top] = Raycore.INVALID_NODE
    index = UInt32(1)
    @inbounds while index != Raycore.INVALID_NODE
        node = a.nodes[index]
        if Raycore.is_leaf(node)
            q = SoftwareCandidate(ray.o, ray.d, node.child1, ray.t_min, far)
            hit = procedural_candidate(a.payload, best, q)
            if ray.t_min <= hit.t <= far && hit.t < best.t
                best, selected, far = hit, node.child1, hit.t
            end
        else
            near_child, far_child = Raycore.intersect_internal_node(node, inverse, ray.o, ray.t_min, far)
            if far_child != Raycore.INVALID_NODE
                top += Int32(1)
                stack[top] = far_child
            end
            if near_child != Raycore.INVALID_NODE
                index = near_child
                continue
            end
        end
        index = stack[top]
        top -= Int32(1)
    end
    selected == Raycore.INVALID_NODE && return Raycore.HitRecord()
    return Raycore.HitRecord(best.t, packbest(best), typemax(UInt32), selected, UInt32(0), Raycore.HIT_GENERATED)
end

@inline function software_closest_hit(a::SoftwareAccel, ray, mask, opacity::Val{Opaque}) where {Opaque}
    candidate_filter = Opaque ? Raycore.is_opaque : Raycore.see_through
    triangle = Raycore.closest_hit_record(a.triangles, ray, mask, candidate_filter)
    a.opacity === opacity || return triangle
    bound = triangle.kind == Raycore.HIT_MISS ? ray.t_max : triangle.t
    generated = software_procedural_hit(a, ray, mask, bound)
    return generated.kind == Raycore.HIT_MISS ? triangle : generated
end

@inline function Raycore.closest_hit_record(a::SoftwareAccel, ray::Raycore.AbstractRay, mask::Integer)
    triangle = Raycore.closest_hit_record(a.triangles, ray, mask)
    bound = triangle.kind == Raycore.HIT_MISS ? ray.t_max : triangle.t
    generated = software_procedural_hit(a, ray, mask, bound)
    return generated.kind == Raycore.HIT_MISS ? triangle : generated
end

@inline Raycore.any_hit_record(a::SoftwareAccel, ray::Raycore.AbstractRay, mask::Integer) =
    Raycore.closest_hit_record(a, ray, mask)

@inline function Raycore.transparent_hits(a::SoftwareAccel, ray::Raycore.AbstractRay, mask::Integer,
                                         ::Val{N}, limit::Integer) where {N}
    hits = Raycore.TransparentHits{N}()
    software_closest_hit(a, ray, mask, Val(true)).kind == Raycore.HIT_MISS || return Raycore.blocked(hits)
    r = Raycore.Ray(; o=ray.o, d=ray.d, t_min=ray.t_min, t_max=ray.t_max)
    for _ in 1:N
        rec = software_closest_hit(a, r, mask, Val(false))
        rec.kind == Raycore.HIT_MISS && return hits
        hits = Raycore.record(hits, rec, limit)
        hits.blocked && return hits
        r = Raycore.Ray(r; t_min=nextfloat(rec.t))
    end
    return hits
end

@inline Raycore.miss_primitive(a::SoftwareAccel) = Raycore.miss_primitive(a.triangles)
@inline software_best(a::SoftwareAccel, r) = unpackbest(typeof(procedural_miss(a.payload)), r.a)

@inline function Raycore.hit_primitive(a::SoftwareAccel, r::Raycore.HitRecord)
    r.kind == Raycore.HIT_GENERATED &&
        return procedural_commit(a.payload, software_best(a, r), r.primitive, r.t, Raycore.miss_primitive(a))
    return Raycore.hit_primitive(a.triangles, r)
end

@inline function Raycore.hit_barycentric(a::SoftwareAccel, r::Raycore.HitRecord)
    r.kind == Raycore.HIT_GENERATED && return procedural_bary(a.payload, software_best(a, r))
    return Raycore.hit_barycentric(a.triangles, r)
end
