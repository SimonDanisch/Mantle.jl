# Mapped memory is described in logical matrix coordinates. Only this native
# adapter translates those coordinates to RDNA3's opaque lane/value ownership.
# A map's offset becomes an address through `scalarpointer` (`coopmat.jl`), in the
# width of the pointer's address space.

@device_override @inline function Shaders.coopmat_load_mapped(
    ::Type{Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixA,Shaders.SubgroupScope}},
    ptr::LLVMPtr{Float16,A},map,mask,
) where A
    row=wmma3_lane()&Int32(15)
    frag=WMMA3AB(ntuple(Val(16)) do k
        col=Int32(k-1)
        VecElement(mask(row,col) ? unsafe_load(scalarpointer(ptr,map(row,col))) : Float16(0))
    end)
    Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixA,Shaders.SubgroupScope}(frag)
end
@device_override @inline function Shaders.coopmat_load_mapped(
    ::Type{Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixB,Shaders.SubgroupScope}},
    ptr::LLVMPtr{Float16,A},map,mask,
) where A
    col=wmma3_lane()&Int32(15)
    frag=WMMA3AB(ntuple(Val(16)) do k
        row=Int32(k-1)
        VecElement(mask(row,col) ? unsafe_load(scalarpointer(ptr,map(row,col))) : Float16(0))
    end)
    Shaders.CoopMatrix{Float16,16,16,Shaders.MatrixB,Shaders.SubgroupScope}(frag)
end
@device_override @inline function Shaders.coopmat_load_mapped(
    ::Type{Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}},
    ptr::LLVMPtr{S,A},map,mask,
) where {T<:Union{Float16,Float32},S<:Union{Float16,Float32},A}
    lane=wmma3_lane()
    frag=WMMA3C(ntuple(Val(8)) do k
        row=Int32(2*(k-1))+(lane>>4); col=lane&Int32(15)
        VecElement(mask(row,col) ? Float32(T(unsafe_load(scalarpointer(ptr,map(row,col))))) : 0f0)
    end)
    Shaders.CoopMatrix{T,16,16,Shaders.Accumulator,Shaders.SubgroupScope}(frag)
end
@device_override @inline function Shaders.coopmat_store_mapped(
    ptr::LLVMPtr{T,A},m::Shaders.CoopMatrix{S,16,16,Shaders.Accumulator,Shaders.SubgroupScope,WMMA3C},map,mask,
) where {T<:Union{Float16,Float32},S<:Union{Float16,Float32},A}
    lane=wmma3_lane()
    for k in 1:8
        row=Int32(2*(k-1))+(lane>>4); col=lane&Int32(15)
        if mask(row,col)
            unsafe_store!(scalarpointer(ptr,map(row,col)),T(S(m.handle.data[k].value)))
        end
    end
    nothing
end
