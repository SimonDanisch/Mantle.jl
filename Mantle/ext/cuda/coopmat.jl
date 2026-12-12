# The vocabulary's (`Shaders`) matrices lowered to native PTX register MMA, independent
# of WMMA's memory alignment restrictions. A 16x16 result consists of two m16n8k16 instructions.
# Lane/register maps: NVIDIA PTX ISA, Matrix Fragments for mma.m16n8k16:
# https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float
import CUDACore: @device_override
const CUDAAccumulator = Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope} where {T}

@inline function cuda_lane()
    t, b = CUDA.threadIdx(), CUDA.blockDim()
    ((t.x - Int32(1)) + b.x * ((t.y - Int32(1)) + b.y * (t.z - Int32(1)))) & Int32(31)
end

# Zero-based coordinates. B and C concatenate the two eight-column subtiles;
# A is shared between them. Each lane holds eight scalar components of each.
@inline cuda_fragment_coordinates(::Type{Shaders.MatrixA}, lane, i) =
    ((lane >> 2) + ((i & 2) << 2), ((lane & 3) << 1) + (i & 1) + ((i >> 2) << 3))
@inline cuda_fragment_coordinates(::Type{Shaders.MatrixB}, lane, i) =
    (((lane & 3) << 1) + (i & 1) + ((i & 2) << 2), (lane >> 2) + ((i >> 2) << 3))
@inline cuda_fragment_coordinates(::Type{Shaders.Accumulator}, lane, i) =
    ((lane >> 2) + ((i & 2) << 2), ((lane & 3) << 1) + (i & 1) + ((i >> 2) << 3))
@inline cuda_matrix_index(row,col,stride,::Val{false}) = col*stride+row
@inline cuda_matrix_index(row,col,stride,::Val{true}) = row*stride+col

@inline cuda_matrix_pointer(::Type{T}, p::Core.LLVMPtr{T,A}, off, stride) where {T,A} =
    (p + (off - 1) * sizeof(T), stride)
@inline function cuda_matrix_pointer(::Type{T}, p::Core.LLVMPtr{NTuple{W,VecElement{S}},A},
                                    off, stride) where {T,W,S,A}
    (S === T || S === UInt32) && W * sizeof(S) % sizeof(T) == 0 ||
        throw(ArgumentError("matrix shared storage must hold its scalar type or packed UInt32 words"))
    width = W * sizeof(S) ÷ sizeof(T)
    base = reinterpret(Core.LLVMPtr{T,A}, p) + (off - 1) * W * sizeof(S)
    return base, stride * width
end

@inline function cuda_fragment_load(::Type{T},::Type{U},p,off,ld,layout) where {T,U}
    ptr,stride = cuda_matrix_pointer(T,p,off,ld)
    lane = cuda_lane()
    ntuple(Val(8)) do j
        row,col = cuda_fragment_coordinates(U,lane,Int32(j-1))
        index = cuda_matrix_index(row,col,Int32(stride),layout)
        unsafe_load(ptr + index*Int32(sizeof(T)))
    end
end

@device_override @inline Shaders.coopmat_load(mt::Type{<:Shaders.CoopMatrix}, src::CUDA.CuDeviceArray,
    off::Integer, ld::Integer, layout::Val=Val(false)) =
    Shaders.coopmat_load(mt, pointer(src), off, ld, layout)

@device_override @inline function Shaders.coopmat_load(
    ::Type{Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}}, p::Core.LLVMPtr,
    off::Integer, ld::Integer, layout::Val=Val(false),
) where {U<:Union{Shaders.MatrixA,Shaders.MatrixB}}
    Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}(cuda_fragment_load(Float16,U,p,off,ld,layout))
end

@device_override @inline function Shaders.coopmat_load(
    ::Type{Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}}, p::Core.LLVMPtr,
    off::Integer, ld::Integer, layout::Val=Val(false),
) where {T<:Union{Float16,Float32}}
    Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(
        cuda_fragment_load(T,Shaders.Accumulator,p,off,ld,layout))
end

@device_override @inline Shaders.coopmat_store(dst::CUDA.CuDeviceArray,
    off::Integer, ld::Integer, m::CUDAAccumulator, layout::Val=Val(false)) =
    Shaders.coopmat_store(pointer(dst), off, ld, m, layout)

@device_override @inline function Shaders.coopmat_store(p::Core.LLVMPtr,
    off::Integer, ld::Integer, m::Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope,NTuple{8,T}},
    layout::Val=Val(false),
) where {T<:Union{Float16,Float32}}
    ptr,stride = cuda_matrix_pointer(T,p,off,ld)
    lane = cuda_lane()
    for j in 1:8
        row,col = cuda_fragment_coordinates(Shaders.Accumulator,lane,Int32(j-1))
        index = cuda_matrix_index(row,col,Int32(stride),layout)
        unsafe_store!(ptr + index*Int32(sizeof(T)),m.handle[j])
    end
    nothing
end

@inline cuda_pack_halves(a::Float16,b::Float16) =
    UInt32(reinterpret(UInt16,a)) | (UInt32(reinterpret(UInt16,b)) << 16)

@inline function cuda_mma16816(a0::UInt32,a1::UInt32,a2::UInt32,a3::UInt32,
                              b0::UInt32,b1::UInt32,
                              c0::Float32,c1::Float32,c2::Float32,c3::Float32)
    Base.llvmcall(raw"""
        %r = call {float,float,float,float} asm "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {$0,$1,$2,$3}, {$4,$5,$6,$7}, {$8,$9}, {$10,$11,$12,$13};", "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f"(i32 %0,i32 %1,i32 %2,i32 %3,i32 %4,i32 %5,float %6,float %7,float %8,float %9) convergent
        %r0 = extractvalue {float,float,float,float} %r,0
        %r1 = extractvalue {float,float,float,float} %r,1
        %r2 = extractvalue {float,float,float,float} %r,2
        %r3 = extractvalue {float,float,float,float} %r,3
        %v0 = insertelement <4 x float> poison,float %r0,i32 0
        %v1 = insertelement <4 x float> %v0,float %r1,i32 1
        %v2 = insertelement <4 x float> %v1,float %r2,i32 2
        %v3 = insertelement <4 x float> %v2,float %r3,i32 3
        ret <4 x float> %v3
        """, NTuple{4,VecElement{Float32}},
        Tuple{UInt32,UInt32,UInt32,UInt32,UInt32,UInt32,Float32,Float32,Float32,Float32},
        a0,a1,a2,a3,b0,b1,c0,c1,c2,c3)
end

@device_override @inline function Shaders.coopmat_muladd(
    a::Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixA,Shaders.SubgroupScope,NTuple{8,Float16}},
    b::Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixB,Shaders.SubgroupScope,NTuple{8,Float16}},
    c::Shaders.CoopMatrix{Float32,16,16,Shaders.Accumulator,Shaders.SubgroupScope,NTuple{8,Float32}},
)
    aa = ntuple(i->cuda_pack_halves(a.handle[2i-1],a.handle[2i]),Val(4))
    bb = ntuple(i->cuda_pack_halves(b.handle[2i-1],b.handle[2i]),Val(4))
    lo = cuda_mma16816(aa...,bb[1],bb[2],c.handle[1],c.handle[2],c.handle[3],c.handle[4])
    hi = cuda_mma16816(aa...,bb[3],bb[4],c.handle[5],c.handle[6],c.handle[7],c.handle[8])
    values = ntuple(i->i<=4 ? lo[i].value : hi[i-4].value,Val(8))
    Shaders.CoopMatrix{Float32,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(values)
end

@device_override @inline Shaders.coopmat_zero(
    ::Type{Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}},
) where {T<:Union{Float16,Float32}} =
    Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(ntuple(_->zero(T),Val(8)))
@device_override @inline Shaders.coopmat_zero(
    ::Type{Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}},
) where {U<:Union{Shaders.MatrixA,Shaders.MatrixB}} =
    Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}(ntuple(_->Float16(0),Val(8)))
@device_override @inline Shaders.coopmat_undef(
    mt::Type{Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope}},
) where {T,U} = Shaders.coopmat_zero(mt)

@device_override @inline Shaders.coopmat_length(
    ::Type{Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope}},
) where {T,U} = Int32(8)
@device_override @inline Shaders.coopmat_getcomp(
    m::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,NTuple{8,T}}, i::Int32,
) where {T,U} = @inbounds m.handle[Int(i)+1]
@inline cuda_setcomp(f::NTuple{8,T},i::Int32,value) where {T} =
    ntuple(j->j==Int(i)+1 ? T(value) : f[j],Val(8))
@device_override @inline Shaders.coopmat_setcomp(
    m::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,NTuple{8,T}},i::Int32,value,
) where {T,U} = typeof(m)(cuda_setcomp(m.handle,i,value))

@inline cuda_fragment_map(op,a::NTuple{8,T},b::NTuple{8,T}) where {T} =
    ntuple(i->T(op(a[i],b[i])),Val(8))
@inline cuda_fragment_scale(a::NTuple{8,T},b::T) where {T} =
    ntuple(i->T(a[i]*b),Val(8))
@device_override @inline Shaders.coopmat_add(
    a::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,NTuple{8,T}},
    b::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,NTuple{8,T}},
) where {T,U} = typeof(a)(cuda_fragment_map(+,a.handle,b.handle))
@device_override @inline Shaders.coopmat_mul(
    a::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,NTuple{8,T}},
    b::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,NTuple{8,T}},
) where {T,U} = typeof(a)(cuda_fragment_map(*,a.handle,b.handle))
@device_override @inline Shaders.coopmat_mul(
    a::Shaders.CoopMatrix{T,16,16,U,Shaders.SubgroupScope,NTuple{8,T}},b::T,
) where {T,U} = typeof(a)(cuda_fragment_scale(a.handle,b))
@inline cuda_convert_accumulator(::Type{T},f::NTuple{8}) where {T} =
    ntuple(i->T(f[i]),Val(8))
@device_override @inline Shaders.coopmat_convert(
    ::Type{Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}},
    m::Shaders.CoopMatrix{S,16,16,Shaders.Accumulator,Shaders.SubgroupScope,NTuple{8,S}},
) where {T<:Union{Float16,Float32},S<:Union{Float16,Float32}} =
    Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(cuda_convert_accumulator(T,m.handle))
