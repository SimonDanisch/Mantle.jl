# A fragment stage's own depth (`(color = …, depth = z)`), which Lava prints as WGSL's
# `@builtin(frag_depth)`: the scene of test_fragment_depth.jl on the WebGPU device.
using Test
isdefined(@__MODULE__, :test_fragment_depth) || include(joinpath(@__DIR__, "..", "fragment_depth_helpers.jl"))

@testset "a fragment's own depth is what later draws are tested against" begin
    test_fragment_depth(dev)
end
