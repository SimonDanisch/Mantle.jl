"""
    invariant_pointerref(ptr::Union{Ptr{T},Core.LLVMPtr{T}}, i::Int, ::Val{align})::T

Element `i` (zero based) at `ptr`, loaded at alignment `align` with `!invariant.load`.
The caller promises that nothing writes the referenced memory while the kernel runs.
"""
LLVM.Interop.@llvmgenerated builder function invariant_pointerref(
    ptr::P, i::Int, ::Val{align},
)::T where {T,P<:Union{Ptr{T},Core.LLVMPtr{T}},align}
    # `LLVM.Interop._pointerref` with the metadata. On Julia 1.12 a `Ptr` and an
    # `LLVMPtr` both reach the body as an opaque `ptr`, so no cast is needed.
    eltyp = convert(LLVM.LLVMType, T)
    ld = LLVM.load!(builder, eltyp, LLVM.inbounds_gep!(builder, eltyp, ptr, [i]); align)
    ld.metadata[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
    ld
end

"""
    bounded_load(::Type{T}, base, offset, limit)::T

The `T` at byte `offset` from the device pointer `base` where `offset < limit`, and
[`zero_value`](@ref)`(T)` where it is not, without reading at or past `base + limit`.
`offset` and `limit` are unsigned integers of one type, uniform or not; `limit` should be
uniform across the subgroup.

The caller guarantees that `[base, base + limit)` is readable memory holding at least one
`T`, that `base + offset` is aligned to `T` (`Base.datatype_alignment`), and that an access
below the limit ends within it (`offset + sizeof(T) <= limit` wherever `offset < limit`):
an access is never partly in and partly out. A predicate folds into the offset: an
offset of `typemax` reads zero.

This is the buffer load of Tensile's GEMM kernels: a resource whose record count is
`limit` makes AMD hardware return zero for an offset outside it, and a backend with such
resources lowers to it. The definition here is the predicated access of the other GPUs
(CuTe's `copy_if`): the loaded value is selected, and where the offset lies outside the
load reads `base` itself, so nothing branches.
"""
@inline function bounded_load(::Type{T}, base, offset::U, limit::U) where {T,U<:Unsigned}
    inside = offset < limit
    value = aligned_load(byte_pointer(T, base, ifelse(inside, offset, zero(U))))
    return ifelse(inside, value, zero_value(T))
end

"""
    bounded_store!(base, offset, limit, value)

Store `value` at byte `offset` from the device pointer `base` where `offset < limit`;
elsewhere nothing is written. [`bounded_load`](@ref)'s contract, `[base, base + limit)`
writable. AMD hardware drops a buffer store outside its resource (Tensile's edge stores);
the definition here is one branch around the store, CuTe's predicated copy.
"""
@inline function bounded_store!(base, offset::U, limit::U, value::T) where {T,U<:Unsigned}
    offset < limit && aligned_store!(byte_pointer(T, base, offset), value)
    return nothing
end

"""
    zero_value(::Type{T})

The value of `T` with every bit clear, the result of a [`bounded_load`](@ref) outside
its limit: `zero(T)` of a number, and of a tuple of `VecElement`s each element's zero.
"""
@inline zero_value(::Type{T}) where {T<:Number} = zero(T)
@inline zero_value(::Type{NTuple{N,VecElement{T}}}) where {N,T} = ntuple(_ -> VecElement(zero(T)), Val(N))

"""
    byte_pointer(::Type{T}, p, offset)

A pointer to a `T` at `offset` bytes past the device pointer `p`.

[`bounded_load`](@ref) and [`bounded_store!`](@ref) reach memory only through this
function, [`aligned_load`](@ref) and [`aligned_store!`](@ref). The three have methods for
`Ptr` and `Core.LLVMPtr`; a backend whose device pointer is neither adds methods for its
own type.
"""
function byte_pointer end

"""
    aligned_load(p)::T

The `T` at a pointer [`byte_pointer`](@ref) returned, loaded at `T`'s alignment
(`Base.datatype_alignment`). Julia's `unsafe_load` assumes none, which splits a wide
access through an element pointer.
"""
function aligned_load end

"""
    aligned_store!(p, value::T)

Store `value` at a pointer [`byte_pointer`](@ref) returned, at `T`'s alignment. The
return value is unused.
"""
function aligned_store! end

@inline byte_pointer(::Type{T}, p::Ptr, offset) where {T} = Ptr{T}(UInt(p) + offset)
# `% Int`: LLVM.jl's `+` converts with `Int`, which checks a `UInt64` offset's sign bit, a
# branch to a throw per access. Apple's compiler ran out of memory on a GEMM with 448 of them.
@inline byte_pointer(::Type{T}, p::Core.LLVMPtr{S,A}, offset) where {T,S,A} =
    reinterpret(Core.LLVMPtr{T,A}, p) + offset % Int
@inline aligned_load(p::Ptr{T}) where {T} = Core.Intrinsics.pointerref(p, 1, Base.datatype_alignment(T))
@inline aligned_load(p::Core.LLVMPtr{T}) where {T} = unsafe_load(p, 1, Val(Base.datatype_alignment(T)))
@inline aligned_store!(p::Ptr{T}, v::T) where {T} =
    Core.Intrinsics.pointerset(p, v, 1, Base.datatype_alignment(T))
@inline aligned_store!(p::Core.LLVMPtr{T}, v::T) where {T} = unsafe_store!(p, v, 1, Val(Base.datatype_alignment(T)))
