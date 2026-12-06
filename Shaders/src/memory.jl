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
