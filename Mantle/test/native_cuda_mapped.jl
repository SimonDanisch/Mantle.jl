module NativeCUDAMappedTests
using Test, Mantle
import Shaders
import KernelInterface as KI
import MantleBLAS as MB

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

# `compile` is the maintained native_cuda_offline_compile helper. This entry
# never enumerates devices, creates a CUDA context, allocates, or launches.
function cpu(compile)
    ext=Base.get_extension(Mantle,:MantleCUDAExt);cuda=ext.CUDA
    @testset "Mapped CUDA logical coordinate contracts" begin
        for use in (Shaders.MatrixA,Shaders.MatrixB,Shaders.Accumulator)
            coords=[ext.cuda_fragment_coordinates(use,Int32(lane),Int32(i)) for lane in 0:31,i in 0:7]
            @test Set(coords)==Set((Int32(r),Int32(c)) for r in 0:15,c in 0:15)
            @test length(unique(coords))==256
        end
        wide=AffineMap(Int64(1)<<30,Int64(1),Int64(32))
        @test wide(Int32(2),Int32(3))*sizeof(Float16)>typemax(Int32)
    end
    @testset "Mapped CUDA offline memory and GEMM" begin
        array=cuda.CuDeviceArray{Float16,2,cuda.AS.Global}
        for T in (Float16,Float32), masked in (false,true), shared in (false,true)
            output=cuda.CuDeviceArray{T,2,cuda.AS.Global}
            ptx=compile(probe!,Tuple{output,array,array,Val{masked},Val{shared}};maxthreads=128)
            @test occursin("mma.sync.aligned.m16n8k16",ptx)
            @test !occursin("_lava_",ptx)
        end
        for exact in (false,true), T in (Float16,Float32)
            plan=MB.reference_plan(;depth=16,stagger=0,exact)
            output=cuda.CuDeviceArray{T,2,cuda.AS.Global}
            bias=cuda.CuDeviceArray{Float32,1,cuda.AS.Global}
            tt=Tuple{output,array,array,bias,typeof(abs),Val{:r},Val{:k},Val{true},Val{true},
                Val{false},Val{false},ntuple(_->Int32,14)...,Float32,Float32}
            kernel=MB.PlannedGemmKernel{plan,true,true,Int64}()
            ptx=compile(kernel,tt;maxthreads=128)
            @test occursin("mma.sync.aligned.m16n8k16",ptx)
            @test !occursin("_lava_",ptx)
        end
    end
    nothing
end
end
