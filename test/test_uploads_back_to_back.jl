"""
Work handed to the device back to back, with nothing waited on in between, all
lands, in order.

Every path that reaches the device — an ad hoc launch, an upload, a readback, a
plan's run with a store in front of it — closes what it wrote inside the call
and hands it over. Two uploads in a row are the sharp case: the staging bytes
belong to the submission that copies out of them, so a second upload must never
reuse a buffer the first is still reading. A queue-level staging buffer could not
promise that once every transfer became its own submission.

What a user sees is the numbers, and that is what is asserted. How many
submissions and head barriers each call makes, and that the queue has nowhere to
keep an open command buffer, are asserted from the Vulkan queue's own counters in
`test/vulkan/test_closed_command_buffers.jl`, which this file was split from: no
portable submission count exists.
"""

using Test, Mantle, KernelAbstractions
using StaticArrays: SVector
include(joinpath(@__DIR__, "testbackend.jl"))
const KA = KernelAbstractions

@kernel function ccb_bump!(a)
    i = @index(Global)
    @inbounds a[i] += 1f0
end

@kernel function ccb_add!(out, kref)
    i = @index(Global)
    @inbounds out[i] += kref[1]
end

@testset "every kind of call, back to back" begin
    dev = Mantle.Device(TESTBACKEND)
    be = dev
    n = 256

    # An ad hoc launch…
    a = KA.allocate(be, Float32, n)
    fill!(a, 0f0)
    ccb_bump!(be, 64)(a; ndrange = n)
    # …an upload and a readback…
    b = Mantle.Buffer(dev, zeros(Float32, n))
    Mantle.update!(b, fill(3f0, n))
    @test Array(b) == fill(3f0, n)
    @test Array(a) == fill(1f0, n)

    # …and a recorded run, alone and with a store pending in front of it.
    kref = Mantle.GPURef(dev, Int32(2))
    out = Mantle.Buffer(dev, zeros(Int32, n))
    g = Mantle.Graph(dev)
    Mantle.dispatch!(g, ccb_add!, (out, kref), n; name = "add")
    # `budget = Inf`: recorded whole, never measured; how a plan is cut by its
    # budget is `test_partitioned_recording.jl`.
    pl = Base.invokelatest(Mantle.Plan, g; budget = Inf)
    Mantle.record!(pl)
    Mantle.run!(pl)
    kref[] = Int32(5)
    Mantle.run!(pl)
    Mantle.waitfor!(pl)
    @test Array(out) == fill(Int32(7), n)
    Mantle.free!(pl)
end

@testset "two uploads back to back are both correct with nothing waited on between" begin
    dev = Mantle.Device(TESTBACKEND)
    n = 1 << 16
    x, y = rand(Float32, n), rand(Float32, n)
    bx = Mantle.Buffer(dev, zeros(Float32, n))
    by = Mantle.Buffer(dev, zeros(Float32, n))
    Mantle.update!(bx, x)
    Mantle.update!(by, y)
    @test Array(bx) == x
    @test Array(by) == y
    for _ in 1:8
        x .= rand(Float32, n); y .= rand(Float32, n)
        Mantle.update!(bx, x)
        Mantle.update!(by, y)
    end
    @test Array(bx) == x
    @test Array(by) == y
end

@testset "host uploads preserve layout, bits and view bounds" begin
    dev = Mantle.Device(TESTBACKEND)
    dense = reshape(Float32.(1:6), 2, 3)
    sources = (fill(9f0), Float32[], dense, view(Float32.(1:12), 2:2:12),
               PermutedDimsArray(dense, (2, 1)), reshape(UInt8.(1:6), 3, 2),
               Float16.(dense), ComplexF32.(dense),
               reinterpret(Float32, UInt32[0, 0x80000000, 0x7fc01234, 0x7f800000]),
               BitArray([true, false, true]), SVector(7f0, 8f0))
    for source in sources
        dst = Mantle.Buffer(dev, eltype(source), size(source))
        try
            Mantle.update!(dst, vec(source))
            got = Array(dst)
            @test size(got) == size(source)
            @test reinterpret(UInt8, vec(got)) == reinterpret(UInt8, vec(collect(source)))
        finally
            Mantle.free!(dst)
        end
    end

    original = UInt32[101, 102, 103, 104, 105]
    dst = Mantle.devicearray(dev, original)
    src = Mantle.devicearray(dev, UInt32[10, 20, 30, 40, 50])
    destview, srcview = view(dst, 2:4), view(src, 2:4)
    for (doff, soff, count) in ((0, 1, 1), (4, 1, 1), (1, 0, 1), (1, 4, 1), (1, 1, 4))
        @test_throws BoundsError copyto!(destview, doff, srcview, soff, count)
    end
    @test Array(dst) == original
    copyto!(destview, 2, srcview, 1, 2)
    @test Array(dst) == UInt32[101, 102, 20, 30, 105]
end
