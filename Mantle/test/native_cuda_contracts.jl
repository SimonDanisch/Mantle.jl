# CPU-only checks. Loading this file does not create a CUDA context, allocate GPU
# memory, compile a GPU kernel or submit work. Hardware validation is separate.
module NativeCUDAContractTests
using Test, Mantle
import Shaders
import KernelInterface as KI

function cpu()
    ext = Base.get_extension(Mantle, :MantleCUDAExt)
    ext === nothing && error("load CUDACore or CUDA before the native CUDA contracts")
    @testset "Native CUDA host contracts" begin
        @test Mantle.CUDAAPI <: Mantle.Backend
        @test ext.CUDADevice <: Mantle.Device
        @test hasmethod(Mantle.Device, Tuple{ext.CUDA.CUDABackend})
        @test hasmethod(KI.kernel_function, Tuple{ext.CUDADevice,typeof(identity),Type{Tuple{Int32}}})
        @test hasmethod(KI.supports_shuffle, Tuple{ext.CUDADevice,Type{Float32}})
        @test !hasmethod(Shaders.coopmat_zero, Tuple{Type{Shaders.AcceleratedMatrix{Float32,16,16,Shaders.Accumulator}}})
        old = ext.cuda_caps(v"6.1", 49152, 1024, 20, 2048)
        tensor = ext.cuda_caps(v"8.9", 49152, 1024, 60, 1536)
        @test !old.coopmat && isempty(Shaders.matrix_shapes(old))
        @test tensor.sharedbudget == 49152
        @test tensor.subgroup == tensor.coopmatsubgroup == 32
        @test tensor.cores == 60 && tensor.warps == 48
        @test isempty(tensor.wggran) && isempty(tensor.shape_ranges)
        @test Shaders.supports(tensor, Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.SubgroupScope()))
        @test !Shaders.supports(tensor, Shaders.MatrixShape(Float32,Float32,16,16,16,Shaders.SubgroupScope()))
        @test !Shaders.supports(tensor, Shaders.MatrixShape(Float16,Float32,32,32,16,Shaders.SubgroupScope()))
        @test !Shaders.supports(tensor, Shaders.MatrixShape(Float16,Float32,16,16,16,Shaders.WorkgroupScope()))
        @test !ext.cuda_caps(v"7.5",49152,1024,40,2048).coopmat
        for use in (Shaders.MatrixA,Shaders.MatrixB,Shaders.Accumulator)
            coords = [ext.cuda_fragment_coordinates(use,lane,i) for lane in 0:31 for i in 0:7]
            @test Set(coords) == Set((row,col) for row in 0:15 for col in 0:15)
            @test length(unique(coords)) == 256
        end
        @test ext.cuda_fragment_coordinates(Shaders.MatrixA,5,6) == (9,10)
        @test ext.cuda_fragment_coordinates(Shaders.MatrixB,5,6) == (10,9)
        @test ext.cuda_fragment_coordinates(Shaders.Accumulator,5,6) == (9,10)
        # Address-only LLVMPtr values: no allocation or dereference. The offset
        # and leading dimension are expressed in the original storage elements.
        scalar = Core.LLVMPtr{Float16,3}(UInt(0x1000))
        scalarbase, scalarld = ext.cuda_matrix_pointer(Float16,scalar,Int32(3),Int32(132))
        @test UInt(scalarbase) == 0x1004 && scalarld == 132
        packed = Core.LLVMPtr{NTuple{4,VecElement{UInt32}},3}(UInt(0x1000))
        halfbase, halfld = ext.cuda_matrix_pointer(Float16,packed,Int32(3),Int32(17))
        floatbase, floatld = ext.cuda_matrix_pointer(Float32,packed,Int32(3),Int32(17))
        @test UInt(halfbase) == UInt(floatbase) == 0x1020
        @test halfld == 136 && floatld == 68
        @test typeof(halfbase) === Core.LLVMPtr{Float16,3}
        @test typeof(floatbase) === Core.LLVMPtr{Float32,3}
        halves = Core.LLVMPtr{NTuple{4,VecElement{Float16}},3}(UInt(0x1000))
        half4base, half4ld = ext.cuda_matrix_pointer(Float16,halves,Int32(3),Int32(33))
        @test UInt(half4base) == 0x1010 && half4ld == 132
        @test ext.cuda_matrix_index(3,5,132,Val(false)) == 663
        @test ext.cuda_matrix_index(3,5,132,Val(true)) == 401
        @test_throws ArgumentError ext.cuda_matrix_pointer(Float32,halves,Int32(1),Int32(16))
        frag = ntuple(i -> Float32(i) + 0.0007f0, 8)
        half = ext.cuda_convert_accumulator(Float16, frag)
        @test half == map(Float16, frag)
        @test ext.cuda_convert_accumulator(Float32, half) == map(Float32, half)
        @test ext.cuda_setcomp(half,Int32(2),1.0007f0)[3] == Float16(1.0007f0)
        @test ext.cuda_fragment_map(+,half,half) == map((a,b)->Float16(a+b),half,half)
        @test ext.cuda_fragment_map(*,half,half) == map((a,b)->Float16(a*b),half,half)
        @test ext.cuda_fragment_scale(frag,0.7f0) == map(x->x*0.7f0,frag)
        @test ext.cuda_fragment_scale(half,Float16(0.7)) == map(x->Float16(x*Float16(0.7)),half)
    end
end

end
