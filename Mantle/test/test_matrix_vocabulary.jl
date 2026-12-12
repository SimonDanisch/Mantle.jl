using Test, Mantle
import Shaders
import KernelInterface as KI
import Lava

@testset "Matrix vocabulary belongs to Shaders" begin
    for name in (:CoopMatrix, :AcceleratedMatrix, :MatrixA, :MatrixB, :Accumulator,
                 :MatrixShape, :DeviceCaps, :caps, :coopmat_load, :coopmat_store,
                 :coopmat_zero, :coopmat_muladd, :coopmat_mul, :coopmat_convert)
        @test getproperty(Mantle, name) === getproperty(Shaders, name)
        # Lava lowers the vocabulary and declares none of it.
        @test !Base.ispublic(Lava, name)
        # KernelInterface is the registered upstream package, which has no matrices.
        @test !isdefined(KI, name)
    end
    @test parentmodule(Shaders.CoopMatrix) === Shaders
    @test parentmodule(Shaders.DeviceCaps) === Shaders
    # Backends choose the representation; portable kernels name only the shape,
    # component type, operand role and scope.
    fragment = (1f0, 2f0, 3f0, 4f0)
    m = Shaders.AcceleratedMatrix{Float32,8,8,Shaders.Accumulator}(fragment)
    @test m.handle === fragment
    @test size(m) == (8,8)
    @test Shaders.matrixuse(m) === Shaders.Accumulator
    @test Shaders.matrixscope(m) === Shaders.SubgroupScope
    # Lava's SPIR-V llvmcall stubs are overlays in its own method table. As global
    # methods, a native ROCm or CUDA compile would reach them and fail on unresolved
    # `_lava_coopmat_*` symbols.
    for f in (Shaders.coopmat_load, Shaders.coopmat_store, Shaders.coopmat_zero,
              Shaders.coopmat_muladd, Shaders.coopmat_convert, Shaders.coopmat_getcomp,
              Shaders.coopmat_setcomp, Shaders.coopmat_mul, Shaders.coopmat_add)
        @test all(m -> m.module !== Lava, methods(f))
    end
end
