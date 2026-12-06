# Fragment-to-memory copy atom. Only the native adapter knows which logical
# matrix coordinate each register represents; BLAS supplies opaque fragments
# and independent logical memory maps.
@device_override @inline function Shaders.coopmat_store_bundle_mapped(
    ptr::LLVMPtr{T,AMDGPU.AS.Global},
    fragments::NTuple{4,Shaders.CoopMatrix{S,16,16,Shaders.Accumulator,Shaders.SubgroupScope,WMMA3C}},
    maps::NTuple{4},masks::NTuple{4},
) where {T<:Union{Float16,Float32},S<:Union{Float16,Float32}}
    lane=wmma3_lane()
    Base.Cartesian.@nexprs 8 k -> begin
        row=Int32(2*(k-1))+(lane>>4); col=lane&Int32(15)
        valid=Base.Cartesian.@ntuple 4 i -> masks[i](row,col)
        if all(valid)
            offsets=Base.Cartesian.@ntuple 4 i -> maps[i](row,col)
            firstptr=scalarpointer(ptr,offsets[1])
            consecutive=offsets[2]==offsets[1]+1 && offsets[3]==offsets[1]+2 && offsets[4]==offsets[1]+3
            aligned=iszero(UInt(firstptr) & UInt(4*sizeof(T)-1))
            if consecutive && aligned
                values=Base.Cartesian.@ntuple 4 i -> VecElement(T(S(fragments[i].handle.data[k].value)))
                vectorptr=Mantle.retype_pointer(typeof(values),firstptr)
                unsafe_store!(vectorptr,values,1,Val(4*sizeof(T)))
            else
                Base.Cartesian.@nexprs 4 i ->
                    unsafe_store!(scalarpointer(ptr,offsets[i]),T(S(fragments[i].handle.data[k].value)))
            end
        else
            Base.Cartesian.@nexprs 4 i -> begin
                if valid[i]
                    unsafe_store!(scalarpointer(ptr,maps[i](row,col)),T(S(fragments[i].handle.data[k].value)))
                end
            end
        end
    end
    nothing
end
