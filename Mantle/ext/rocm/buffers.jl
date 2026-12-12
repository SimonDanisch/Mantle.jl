# The vocabulary's (`Shaders`) bounds-checked loads and stores as buffer instructions, the
# way Tensile's GEMM kernels read and write edge tiles: a resource descriptor (SRD) whose
# record count is the limit, an unsigned 32-bit lane offset, and the hardware returns zero
# for a load outside the resource and drops a store there. Nothing compares or branches.
# Tensile builds the descriptor in scalar registers (`computeLoadSrd`, `allocPostLoopSrd`
# in KernelWriterAssembly.py: words 0-1 the base address, word 2 the limit in bytes, word
# 3 `Srd127_96`) and issues `buffer_load`/`buffer_store` with `offen` lane offsets.
#
# The descriptor is assembled from the pointer inside each call's IR, as four words for
# the `<4 x i32>` resource intrinsics, not through `llvm.amdgcn.make.buffer.rsrc`: that
# intrinsic is `.p1` on LLVM 18 and `.p8.p1` on LLVM 20, and AMDGPU.jl's external LLVM 23
# back end wants an i64 record count and rejects LLVM 20's call. The base address stays
# below 2^48, so word 1's stride field is zero: a raw buffer. The pointer enters the call
# itself, so Mantle's access walk sees which argument the intrinsic reads or writes
# (`intrinsic_usage` below).

# Word 3 of a raw buffer resource (Tensile's `SrdUpperValue`, Code.py): data format 32
# bits, and from gfx10 on the raw out-of-range check (`oob_select = 3`: an offset at or
# past the record count is outside). The architecture comes from the ROCm device library
# AMDGPU.jl links for the target, as `__oclc_ISA_version` (e.g. 11501 for gfx1151), which
# folds to a constant.
@inline function buffer_flags()
    isa = Base.llvmcall(("""
        @__oclc_ISA_version = external addrspace(4) constant i32
        define i32 @entry() alwaysinline {
            %v = load i32, ptr addrspace(4) @__oclc_ISA_version, align 4
            ret i32 %v
        }
        """, "entry"), Int32, Tuple{})
    isa >= Int32(12000) ? 0x30020000 :     # gfx12: format 32, oob_select 3
    isa >= Int32(10000) ? 0x31004000 :     # gfx10, gfx11: format 4, resource level 1, oob_select 3
                          0x00020000       # gfx9: data format 4
end

# The IR type of a buffer access and its intrinsic overload suffix.
buffer_type(::Type{Float16}) = ("half", "f16")
buffer_type(::Type{Float32}) = ("float", "f32")
buffer_type(::Type{T}) where {T<:Union{Int16,UInt16}} = ("i16", "i16")
buffer_type(::Type{T}) where {T<:Union{Int32,UInt32}} = ("i32", "i32")
function buffer_type(::Type{NTuple{N,VecElement{T}}}) where {N,T}
    ir, suffix = buffer_type(T)
    ("<$N x $ir>", "v$N$suffix")
end

# The raw resource of `%limit` bytes from `%base`, in IR: `%rsrc`.
const BUFFER_RESOURCE = """
    %address = ptrtoint ptr addrspace(1) %base to i64
    %lo = trunc i64 %address to i32
    %high = lshr i64 %address, 32
    %hi = trunc i64 %high to i32
    %r0 = insertelement <4 x i32> poison, i32 %lo, i32 0
    %r1 = insertelement <4 x i32> %r0, i32 %hi, i32 1
    %r2 = insertelement <4 x i32> %r1, i32 %limit, i32 2
    %rsrc = insertelement <4 x i32> %r2, i32 %flags, i32 3
"""

@generated function buffer_load(::Type{T}, base::LLVMPtr{S,AMDGPU.AS.Global}, offset::UInt32, limit::UInt32,
                                flags::UInt32) where {T,S}
    ir, suffix = buffer_type(T)
    quote
        Base.llvmcall(($("""
            declare $ir @llvm.amdgcn.raw.buffer.load.$suffix(<4 x i32>, i32, i32, i32)
            define $ir @entry(ptr addrspace(1) %base, i32 %offset, i32 %limit, i32 %flags) alwaysinline {
            $BUFFER_RESOURCE
                %v = call $ir @llvm.amdgcn.raw.buffer.load.$suffix(<4 x i32> %rsrc, i32 %offset, i32 0, i32 0)
                ret $ir %v
            }
            """), "entry"), T, Tuple{LLVMPtr{S,AMDGPU.AS.Global},UInt32,UInt32,UInt32}, base, offset, limit, flags)
    end
end

@generated function buffer_store!(base::LLVMPtr{S,AMDGPU.AS.Global}, offset::UInt32, limit::UInt32, value::T,
                                  flags::UInt32) where {S,T}
    ir, suffix = buffer_type(T)
    quote
        Base.llvmcall(($("""
            declare void @llvm.amdgcn.raw.buffer.store.$suffix($ir, <4 x i32>, i32, i32, i32)
            define void @entry(ptr addrspace(1) %base, i32 %offset, i32 %limit, $ir %value, i32 %flags) alwaysinline {
            $BUFFER_RESOURCE
                call void @llvm.amdgcn.raw.buffer.store.$suffix($ir %value, <4 x i32> %rsrc, i32 %offset, i32 0, i32 0)
                ret void
            }
            """), "entry"), Cvoid, Tuple{LLVMPtr{S,AMDGPU.AS.Global},UInt32,UInt32,T,UInt32},
            base, offset, limit, value, flags)
        nothing
    end
end

@device_override @inline Shaders.bounded_load(::Type{T}, base::LLVMPtr{S,AMDGPU.AS.Global}, offset::UInt32,
                                              limit::UInt32) where {T,S} =
    buffer_load(T, base, offset, limit, buffer_flags())
@device_override @inline function Shaders.bounded_store!(base::LLVMPtr{S,AMDGPU.AS.Global}, offset::UInt32,
                                                         limit::UInt32, value::T) where {S,T}
    buffer_store!(base, offset, limit, value, buffer_flags())
    return nothing
end

# What the buffer intrinsics do to the pointer their descriptor is built from, for
# Mantle's access walk: a load reads it, a store writes it.
function Mantle.intrinsic_usage(::ROCmAPI, name::Symbol)
    s = String(name)
    startswith(s, "llvm.amdgcn.raw.buffer.load.") && return Mantle.READ
    startswith(s, "llvm.amdgcn.raw.buffer.store.") && return Mantle.WRITE
    return nothing
end
