module NativeCUDAMappedTests
using Test, Mantle
import Shaders
import KernelInterface as KI

# Distinct source/destination strides and an offset test scalar element units.
struct AffineMap{I}
    offset::I
    row_stride::I
    column_stride::I
end
@inline (m::AffineMap)(r,c)=m.offset+m.row_stride*r+m.column_stride*c
struct Bounds
    rows::Int32
    columns::Int32
end
@inline (m::Bounds)(r,c)=r<m.rows && c<m.columns

function probe!(C,A,B,::Val{Masked},::Val{Shared}) where {Masked,Shared}
    ma=AffineMap(Int64(3),Int64(1),Int64(19))
    mb=AffineMap(Int64(5),Int64(23),Int64(1))
    mask=Masked ? Bounds(Int32(13),Int32(11)) : Shaders.unmasked_matrix_element
    a=Shaders.coopmat_load_mapped(Shaders.AcceleratedMatrix{Float16,16,16,Shaders.MatrixA},pointer(A),ma,mask)
    b=Shaders.coopmat_load_mapped(Shaders.AcceleratedMatrix{Float16,16,16,Shaders.MatrixB},pointer(B),mb,mask)
    mc=AffineMap(Int64(7),Int64(1),Int64(21))
    prior=Shaders.coopmat_load_mapped(Shaders.AcceleratedMatrix{Float32,16,16,Shaders.Accumulator},pointer(C),mc,mask)
    c=muladd(a,b,prior)
    out=convert(Shaders.AcceleratedMatrix{eltype(C),16,16,Shaders.Accumulator},c)
    if Shared
        scratch=KI.localmemory(eltype(C),Val((384,)))
        Shaders.coopmat_store_mapped(pointer(scratch),out,mc,mask)
        KI.barrier(KI.LOCAL_MEM_FENCE)
        out=Shaders.coopmat_load_mapped(Shaders.AcceleratedMatrix{eltype(C),16,16,Shaders.Accumulator},pointer(scratch),mc,mask)
    end
    Shaders.coopmat_store_mapped(pointer(C),out,mc,mask)
    nothing
end

# `compile` is NativeCUDACompileTests' offline compiler. This entry never enumerates
# devices, creates a CUDA context, allocates, or launches.
function cpu(compile)
    cuda=Base.get_extension(Mantle,:MantleCUDAExt).CUDA
    @testset "Mapped CUDA offline memory" begin
        array=cuda.CuDeviceArray{Float16,2,cuda.AS.Global}
        for T in (Float16,Float32), masked in (false,true), shared in (false,true)
            output=cuda.CuDeviceArray{T,2,cuda.AS.Global}
            ptx=compile(probe!,Tuple{output,array,array,Val{masked},Val{shared}};maxthreads=128)
            @test occursin("mma.sync.aligned.m16n8k16",ptx)
            @test !occursin("_lava_",ptx)
        end
    end
    nothing
end
end
