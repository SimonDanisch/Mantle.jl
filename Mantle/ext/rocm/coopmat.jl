# The vocabulary's (`Shaders`) matrices on native RDNA3 WMMA (wave32).
# The opaque storage is AMDGPU's register fragment, never a SPIR-V handle.
import AMDGPU.Device: @device_override
import Core: LLVMPtr, VecElement
const Device = AMDGPU.Device

## cooperative matrices
#
# `Shaders` deliberately hides the backend storage parameter of
# `CoopMatrix`.  On AMDGPU it is the native RDNA3 WMMA register fragment, not
# Lava's Int32 SPIR-V SSA token.  Keeping the wrapper is important: portable
# kernels continue to dispatch on MatrixA/MatrixB/Accumulator while the value
# carried through LLVM is AMDGPU's real register tuple.
const WMMA3 = Device.WMMA_RDNA3
const WMMA3AB = WMMA3.Fragment{16,16,Float16,16}
const WMMA3C = WMMA3.Fragment{16,16,Float32,8}

@inline wmma3_layout(::Val{false}) = WMMA3.ColMajor
@inline wmma3_layout(::Val{true}) = WMMA3.RowMajor
# Address arithmetic in the width of the pointer's address space. A global buffer may
# exceed 2^31 bytes, so offsets, strides and element indices into it are Int64; 32-bit
# arithmetic there wrapped past 2^31 bytes and addressed memory before the matrix.
# Workgroup memory is 32-bit addressed, and its arithmetic stays Int32. `%` rather
# than a checked conversion: an offset or a map may be unsigned, and a valid one fits.
@inline indextype(::LLVMPtr{T,A}) where {T,A} = Int64
@inline indextype(::LLVMPtr{T,AMDGPU.AS.Local}) where {T} = Int32
@inline scalarpointer(ptr::LLVMPtr{T}, offset) where {T} =
    ptr + (offset % indextype(ptr)) * (sizeof(T) % indextype(ptr))
# `offset` counts from one, as `coopmat_load` and `coopmat_store` take it.
@inline wmma3_ptr(ptr::LLVMPtr, offset::Integer) =
    scalarpointer(ptr, (offset % indextype(ptr)) - one(indextype(ptr)))
@inline wmma3_scalarptr(
    ptr::LLVMPtr{NTuple{W,VecElement{Float16}},A},
) where {W,A} = reinterpret(LLVMPtr{Float16,A}, ptr)

# Physical lane index for a full participating wave; independent of OCKL's
# activelane helper and valid for multidimensional workgroups.
@inline function wmma3_lane()
    t = Device.workitemIdx()
    d = Device.workgroupDim()
    return ((t.x - Int32(1)) + d.x * ((t.y - Int32(1)) + d.y * (t.z - Int32(1)))) & Int32(31)
end
@inline wmma3_index(row, col, stride, ::Type{WMMA3.ColMajor}) = col * stride + row
@inline wmma3_index(row, col, stride, ::Type{WMMA3.RowMajor}) = row * stride + col

@inline function wmma3_load_a(ptr::LLVMPtr{Float16}, stride::Integer, layout)
    row = wmma3_lane() & Int32(15)
    WMMA3AB(ntuple(Val(16)) do k
        VecElement(unsafe_load(scalarpointer(ptr, wmma3_index(row, Int32(k - 1), stride, layout))))
    end)
end
@inline function wmma3_load_b(ptr::LLVMPtr{Float16}, stride::Integer, layout)
    col = wmma3_lane() & Int32(15)
    WMMA3AB(ntuple(Val(16)) do k
        VecElement(unsafe_load(scalarpointer(ptr, wmma3_index(Int32(k - 1), col, stride, layout))))
    end)
end
@inline function wmma3_load_c(ptr::LLVMPtr{T}, stride::Integer, layout) where {T}
    lane = wmma3_lane()
    WMMA3C(ntuple(Val(8)) do k
        i = wmma3_index(Int32(2 * (k - 1)) + (lane >> 4), lane & Int32(15), stride, layout)
        VecElement(Float32(unsafe_load(scalarpointer(ptr, i))))
    end)
end
@inline function wmma3_store_d(ptr::LLVMPtr{T}, frag::WMMA3C, stride::Integer, layout) where {T}
    lane = wmma3_lane()
    for k in 1:8
        i = wmma3_index(Int32(2 * (k - 1)) + (lane >> 4), lane & Int32(15), stride, layout)
        unsafe_store!(scalarpointer(ptr, i), T(frag.data[k].value))
    end
    return nothing
end

# `@localmem` is a `ROCDeviceArray` around an addrspace(3) pointer.  Keep that
# wrapper out of the matrix implementation just as Lava keeps its shared-array
# wrapper out of the SPIR-V lowering: unwrap once, then use the same pointer
# primitive for local and global memory.
# One array overlay avoids overlapping entries in AMDGPU's device method table.
# Element packing is ordinary dispatch on this backend's helper.
@device_override @inline Shaders.coopmat_load(
    mt::Type{<:Shaders.CoopMatrix}, src::Device.ROCDeviceArray,
    offset::Integer, stride::Integer, layout::Val=Val(false),
) = roc_coopmat_load(mt, src, offset, stride, layout)

@inline roc_coopmat_load(mt, src::Device.ROCDeviceArray,
                         offset, stride, layout) =
    Shaders.coopmat_load(mt, pointer(src), offset, stride, layout)

@inline roc_coopmat_load(mt,
    src::Device.ROCDeviceArray{NTuple{W,VecElement{Float16}},N,A},
    offset, stride, layout,
) where {W,N,A} = Shaders.coopmat_load(
    mt, wmma3_scalarptr(pointer(src)), 1 + (offset - 1) * W, stride * W, layout)

@device_override @inline Shaders.coopmat_store(
    dst::Device.ROCDeviceArray, offset::Integer, stride::Integer,
    m::Shaders.CoopMatrix, layout::Val=Val(false),
) = Shaders.coopmat_store(pointer(dst), offset, stride, m, layout)

@device_override @inline function Shaders.coopmat_load(
    ::Type{Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixA,Shaders.SubgroupScope}},
    ptr::LLVMPtr{Float16,A}, offset::Integer, stride::Integer,
    layout::Val{RM}=Val(false),
) where {A,RM}
    f = wmma3_load_a(wmma3_ptr(ptr, offset), stride % indextype(ptr), wmma3_layout(layout))
    return Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixA,Shaders.SubgroupScope}(f)
end

@device_override @inline function Shaders.coopmat_load(
    ::Type{Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixB,Shaders.SubgroupScope}},
    ptr::LLVMPtr{Float16,A}, offset::Integer, stride::Integer,
    layout::Val{RM}=Val(false),
) where {A,RM}
    f = wmma3_load_b(wmma3_ptr(ptr, offset), stride % indextype(ptr), wmma3_layout(layout))
    return Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixB,Shaders.SubgroupScope}(f)
end

@device_override @inline function Shaders.coopmat_load(
    ::Type{Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}},
    ptr::LLVMPtr{S,A}, offset::Integer, stride::Integer,
    layout::Val{RM}=Val(false),
) where {T<:Union{Float16,Float32},S<:Union{Float16,Float32},A,RM}
    f = wmma3_load_c(wmma3_ptr(ptr, offset), stride % indextype(ptr), wmma3_layout(layout))
    data = ntuple(i -> VecElement(Float32(T(f.data[i].value))), Val(8))
    return Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(WMMA3C(data))
end

@device_override @inline function Shaders.coopmat_store(
    ptr::LLVMPtr{T,A}, offset::Integer, stride::Integer,
    m::Shaders.CoopMatrix{S,16,16,Shaders.Accumulator,Shaders.SubgroupScope,WMMA3C},
    layout::Val{RM}=Val(false),
) where {T<:Union{Float16,Float32},A,S,RM}
    wmma3_store_d(wmma3_ptr(ptr, offset), m.handle, stride % indextype(ptr),
                  wmma3_layout(layout))
    return nothing
end

@device_override @inline function Shaders.coopmat_muladd(
    a::Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixA,Shaders.SubgroupScope,WMMA3AB},
    b::Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixB,Shaders.SubgroupScope,WMMA3AB},
    c::Shaders.CoopMatrix{Float32,16,16,Shaders.Accumulator,Shaders.SubgroupScope,WMMA3C},
)
    f = WMMA3.mma(a.handle, b.handle, c.handle)
    return Shaders.CoopMatrix{Float32,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(f)
end

@device_override @inline function Shaders.coopmat_mul(
    a::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,WMMA3C},
    b::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,WMMA3C},
) where {T,U}
    return Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope}(WMMA3C(ntuple(i -> VecElement(Float32(T(a.handle.data[i].value * b.handle.data[i].value))), Val(8))))
end

@device_override @inline function Shaders.coopmat_mul(
    a::Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope,WMMA3AB},
    b::Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope,WMMA3AB},
) where {U<:Union{Shaders.MatrixA,Shaders.MatrixB}}
    return Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}(a.handle .* b.handle)
end

@device_override @inline function Shaders.coopmat_mul(
    a::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,WMMA3C}, b::T,
) where {T<:Union{Float16,Float32},U}
    data = ntuple(i -> VecElement(Float32(T(a.handle.data[i].value * b))), Val(8))
    return Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope}(WMMA3C(data))
end

@device_override @inline function Shaders.coopmat_add(
    a::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,WMMA3C},
    b::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,WMMA3C},
) where {T,U}
    return Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope}(WMMA3C(ntuple(i -> VecElement(Float32(T(a.handle.data[i].value + b.handle.data[i].value))), Val(8))))
end

@device_override @inline function Shaders.coopmat_add(
    a::Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope,WMMA3AB},
    b::Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope,WMMA3AB},
) where {U<:Union{Shaders.MatrixA,Shaders.MatrixB}}
    return Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}(a.handle .+ b.handle)
end

@inline wmma3_zero_ab() =
    WMMA3AB(ntuple(_ -> VecElement(Float16(0)), Val(16)))

@device_override @inline Shaders.coopmat_zero(
    ::Type{Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}},
) where {U<:Union{Shaders.MatrixA,Shaders.MatrixB}} =
    Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}(wmma3_zero_ab())

@device_override @inline Shaders.coopmat_zero(
    ::Type{Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}},
) where {T<:Union{Float16,Float32}} = Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(
        WMMA3.fill_c(Float32, 0.0f0))

# An undefined fragment has no observable contents before a complete tensor
# load.  AMDGPU has no Julia-level undef vector value, so use zero; this changes
# no legal program and avoids manufacturing poison through a tuple constructor.
@device_override @inline Shaders.coopmat_undef(
    ::Type{Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope}},
) where {T,U} = Shaders.coopmat_zero(Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope})

@device_override @inline Shaders.coopmat_length(
    ::Type{Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}},
) where {T<:Union{Float16,Float32}} = Int32(8)

@device_override @inline Shaders.coopmat_length(
    ::Type{Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}},
) where {U<:Union{Shaders.MatrixA,Shaders.MatrixB}} = Int32(16)

@device_override @inline Shaders.coopmat_getcomp(
    m::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,WMMA3C}, i::Int32,
) where {T,U} = T(m.handle.data[Int(i) + 1].value)

@device_override @inline Shaders.coopmat_getcomp(
    m::Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope,WMMA3AB}, i::Int32,
) where {U<:Union{Shaders.MatrixA,Shaders.MatrixB}} = m.handle.data[Int(i) + 1].value

@device_override @inline function Shaders.coopmat_setcomp(
    m::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,WMMA3C}, i::Int32, v::Union{Float16,Float32},
) where {T<:Union{Float16,Float32},U}
    j = Int(i) + 1
    data = ntuple(Val(8)) do k
        # The native accumulator is physically fp32 even when the portable
        # matrix is logically fp16.  Preserve that representation, but preserve
        # the portable operation's rounding too: fused GEMM activations run
        # after the graph's fp32 -> fp16 conversion.
        x = Float32(T(v))
        k == j ? VecElement(x) : m.handle.data[k]
    end
    return Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope}(WMMA3C(data))
end


@device_override @inline function Shaders.coopmat_setcomp(
    m::Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope,WMMA3AB},
    i::Int32, v::Float16,
) where {U<:Union{Shaders.MatrixA,Shaders.MatrixB}}
    j = Int(i) + 1
    data = ntuple(Val(16)) do k
        k == j ? VecElement(v) : m.handle.data[k]
    end
    return Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}(WMMA3AB(data))
end

@device_override @inline Shaders.coopmat_convert(
    ::Type{Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}},
    m::Shaders.CoopMatrix{S,16,16,Shaders.Accumulator,Shaders.SubgroupScope,WMMA3C},
) where {T<:Union{Float16,Float32},S<:Union{Float16,Float32}} = begin
    # RDNA stores every accumulator through its fp32 fragment.  A logical fp16
    # conversion therefore has to round the fragment explicitly; leaving that
    # until `store_d` is equivalent for identity, but wrong when portable code
    # applies an activation between `convert` and the store.
    data = T === Float16 ?
        ntuple(i -> VecElement(Float32(Float16(m.handle.data[i].value))), Val(8)) :
        m.handle.data
    Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(WMMA3C(data))
end

@inline roc_coopmat_load(
    mt::Type{Shaders.CoopMatrix{T,M,K,U,SC}},
    src::Device.ROCDeviceArray{NTuple{4,VecElement{UInt32}},N,A},
    offset, stride, layout,
) where {T<:Union{Float16,Float32},M,K,U,SC,N,A} = Shaders.coopmat_load(
    mt, reinterpret(LLVMPtr{T,A}, pointer(src)),
    1 + (offset - 1) * (16 ÷ sizeof(T)), stride * (16 ÷ sizeof(T)), layout)
