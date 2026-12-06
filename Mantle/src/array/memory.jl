"""Load element offset `i` (zero based) at known alignment `align`.
The caller promises the referenced memory is unchanged during the kernel."""
LLVM.Interop.@llvmgenerated builder function invariant_pointerref(
    ptr::P, i::Int, ::Val{align},
)::T where {T,P<:Union{Ptr{T},Core.LLVMPtr{T}},align}
    eltyp = convert(LLVM.LLVMType, T)
    ld = LLVM.load!(builder, eltyp, LLVM.inbounds_gep!(builder, eltyp, ptr, [i]); align)
    ld.metadata[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
    ld
end
