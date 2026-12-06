# CPU-only entry point, separate from runtests.jl's device inventory/GPU suites.
# In the active ROOT environment, with CUDA and MantleBLAS available:
#   using MantleBLAS
#   Revise.revise(MantleBLAS; force=true) # when reusing a development session
#   include("dev/Mantle/test/runtests_cuda_offline.jl")
#   NativeCUDAOfflineTests.runtests(MantleBLAS)
# Force-refresh after editing generator helpers: ordinary Revise can update the
# helper's source while a generated kernel retains its old definition world.
# After removing/changing helper signatures, inspect the method table. If Revise
# retains deleted overloads, restart the root session before accepting results;
# force-refresh alone can restore those stale definitions from its tracking.
# In a fresh session the package is already loaded from current sources.
# This does not call functional(), devices(), Device(), allocate, or launch.
# PTX compilation is not evidence of GPU correctness or performance.
module NativeCUDAOfflineTests

using CUDA, Mantle, Test

include("native_cuda_contracts.jl")
include("native_cuda_compile.jl")
include("native_cuda_mapped.jl")

function runtests(blas)
    @testset "Native CUDA offline regression suite" begin
        native_cuda_contracts()
        native_cuda_compile_checks()
        native_cuda_blas_compile_checks(blas)
        native_cuda_planned_blas_compile_checks(blas)
        NativeCUDAMappedTests.cpu(native_cuda_offline_compile)
    end
end

end
