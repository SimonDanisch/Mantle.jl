# The same logical coordinate contract as the vocabulary's ordinary matrix memory
# operations.
# PTX fragment ownership stays inside this adapter; common kernels never inspect
# lane/register coordinates or assume that they match another backend.
@inline cuda_mapped_pointer(p::Core.LLVMPtr{T,A},offset) where {T,A} =
    p + Int64(offset)*Int64(sizeof(T))
# Valid shared-memory offsets fit the device's Int32 address space, including
# unsigned map results. The unchecked representation conversion avoids a GPU
# exception path; it does not relax the mapped access validity contract.
@inline cuda_mapped_pointer(p::Core.LLVMPtr{T,CUDA.AS.Shared},offset) where T =
    p + (offset % Int32)*Int32(sizeof(T))

@inline function cuda_mapped_fragment(::Type{T},::Type{U},p,map,mask) where {T,U}
    lane=cuda_lane()
    ntuple(Val(8)) do j
        row,col=cuda_fragment_coordinates(U,lane,Int32(j-1))
        mask(row,col) ? T(unsafe_load(cuda_mapped_pointer(p,map(row,col)))) : zero(T)
    end
end

@device_override @inline function Shaders.coopmat_load_mapped(
    ::Type{Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}},
    p::Core.LLVMPtr{Float16,A},map,mask,
) where {U<:Union{Shaders.MatrixA,Shaders.MatrixB},A}
    Shaders.CoopMatrix{Float16,16,16,U,Shaders.SubgroupScope}(
        cuda_mapped_fragment(Float16,U,p,map,mask))
end

@device_override @inline function Shaders.coopmat_load_mapped(
    ::Type{Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}},
    p::Core.LLVMPtr{S,A},map,mask,
) where {T<:Union{Float16,Float32},S<:Union{Float16,Float32},A}
    Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(
        cuda_mapped_fragment(T,Shaders.Accumulator,p,map,mask))
end

@device_override @inline function Shaders.coopmat_store_mapped(
    p::Core.LLVMPtr{T,A},
    m::Shaders.CoopMatrix{S,16,16,Shaders.Accumulator,Shaders.SubgroupScope,NTuple{8,S}},map,mask,
) where {T<:Union{Float16,Float32},S<:Union{Float16,Float32},A}
    lane=cuda_lane()
    for j in 1:8
        row,col=cuda_fragment_coordinates(Shaders.Accumulator,lane,Int32(j-1))
        if mask(row,col)
            unsafe_store!(cuda_mapped_pointer(p,map(row,col)),T(m.handle[j]))
        end
    end
    nothing
end

Shaders.supports_coopmat_mapped(d::CUDADevice,shape::Shaders.MatrixShape) =
    shape == Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope()) &&
    any(s -> s == shape,Mantle.caps(d).shapes)
