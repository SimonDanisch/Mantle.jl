# The WebGPU backend tests of the suite, on the device of this desktop (`setup.jl`).
include(joinpath(@__DIR__, "setup.jl"))
@testset "Mantle WebGPU" begin
    for f in ("first_kernels.jl", "atomics.jl", "arrays.jl", "heaps.jl", "grids.jl")
        include(joinpath(@__DIR__, "..", "..", "test", "webgpu", f))
    end
end
