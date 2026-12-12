# The device half of the native CUDA backend's contracts, on a CUDA device only. Its
# CPU half, which creates no context, is `native_cuda_contracts.jl`, `native_cuda_compile.jl`
# and `native_cuda_mapped.jl`, which runtests.jl runs when CUDA is loaded.
using Test, Mantle
include(joinpath(@__DIR__, "testbackend.jl"))

# What the placer and the pool bound allocations by: `capacity`, the device's free
# memory, and `maxalloc`, its largest allocation, as the ROCm backend reports them.
# CUDA reported neither, so both were core's default `typemax(Int)`, and a caller
# sizing work to the device (MantleBLAS's operands past 4 GiB) was told an 8 GB card
# holds any of them.
let d = Mantle.Device(TESTBACKEND)
    if Mantle.syncbackend(d) isa Mantle.CUDAAPI
        @testset "Native CUDA memory reports" begin
            total = Int(Base.get_extension(Mantle, :MantleCUDAExt).CUDA.totalmem(d.dev))
            @test 0 < Mantle.capacity(d) <= total
            @test 0 < Mantle.maxalloc(d) <= total
        end
    end
end
