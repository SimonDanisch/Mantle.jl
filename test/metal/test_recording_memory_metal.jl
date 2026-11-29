module RecordingMemoryMetal

using Test, Mantle, Metal
using KernelAbstractions: @kernel, @index, @Const

@kernel function increment!(dst, @Const(n))
    i = @index(Global, Linear)
    @inbounds if i <= n[1]
        dst[i] += 1f0
    end
end

function run_and_drop!(graph)
    plan = Mantle.record!(Mantle.Plan(graph; budget = Inf))
    # Check real buffer addresses so a managed ledger entry cannot hide a
    # retained residency membership and the virtual GPU still checks ownership.
    recording = plan.recording
    arg = UInt(pointer(only(plan.args.indirect).store))
    ranges = UInt(pointer(recording.ranges.data[].buffer))
    Mantle.run!(plan)
    Mantle.free!(plan)
    return arg, ranges
end

@testset "Metal returns recorded plan memory" begin
    dev = Mantle.Device(Mantle.MetalAPI())
    dst = Mantle.Buffer(dev, zeros(Float32, 1024))
    n = Mantle.Buffer(dev, Int32[1024])
    graph = Mantle.Graph(dev)
    Mantle.dispatch!(graph, increment!, (dst, n), Mantle.DeviceRange(n; max = 1024);
                     group = 64, name = "increment")

    run_and_drop!(graph)
    Mantle.trim_gpu_pool!(dev)
    live = Mantle.live_buffer_count(dev)
    managed = length(dev.managed)
    retired = [run_and_drop!(graph) for _ in 1:4]
    Mantle.trim_gpu_pool!(dev)

    @test Array(Mantle.storage(dst)) == fill(5f0, 1024)
    @test Mantle.live_buffer_count(dev) == live
    @test length(dev.managed) == managed
    members = Mantle.residency(dev).members
    for (arg, ranges) in retired
        @test !haskey(dev.managed, arg)
        @test !haskey(members, arg)
        @test !haskey(members, ranges)
    end
end

end
