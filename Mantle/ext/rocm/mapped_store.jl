# Fragment-to-memory copy atom. Only the native adapter knows which logical
# matrix coordinate each register represents; BLAS supplies opaque fragments
# and independent logical memory maps.
const WMMA3Bundle{S} = NTuple{4,Shaders.CoopMatrix{S,16,16,Shaders.Accumulator,Shaders.SubgroupScope,WMMA3C}}

# Register `k`'s values of the four fragments as one vector at `firstptr`.
@inline function wmma3_store_bundle_vector(firstptr::LLVMPtr{T},fragments::WMMA3Bundle{S},k) where {T,S}
    values=Base.Cartesian.@ntuple 4 i -> VecElement(T(S(fragments[i].handle.data[k].value)))
    unsafe_store!(Mantle.retype_pointer(typeof(values),firstptr),values,1,Val(4*sizeof(T)))
end

@device_override @inline function Shaders.coopmat_store_bundle_mapped(
    ptr::LLVMPtr{T,AMDGPU.AS.Global},fragments::WMMA3Bundle{S},maps::NTuple{4},masks::NTuple{4},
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
                wmma3_store_bundle_vector(firstptr,fragments,k)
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

# The caller proved every coordinate's four destinations consecutive, aligned, valid
# and within 2^32 bytes of `ptr`, so each register is one vector store at a 32-bit byte
# offset from the uniform pointer: no run-time contiguity or alignment test, no scalar
# fallback, no 64-bit address arithmetic. On gfx1151 a K32 reference plan's epilogue at
# 4096x4096x256 ran 25.7 TFLOPS with the tests, 27.2 without them and 27.6 with 32-bit
# offsets as well (with an alpha = 1 epilogue).
@device_override @inline function Shaders.coopmat_store_bundle_mapped(
    ptr::LLVMPtr{T,AMDGPU.AS.Global},fragments::WMMA3Bundle{S},maps::NTuple{4},masks::NTuple{4},
    ::Shaders.ProvenVectorBundle,
) where {T<:Union{Float16,Float32},S<:Union{Float16,Float32}}
    lane=wmma3_lane()
    Base.Cartesian.@nexprs 8 k -> begin
        row=Int32(2*(k-1))+(lane>>4); col=lane&Int32(15)
        bytes=(maps[1](row,col)%UInt32)*UInt32(sizeof(T))
        wmma3_store_bundle_vector(ptr+UInt64(bytes),fragments,k)
    end
    nothing
end
