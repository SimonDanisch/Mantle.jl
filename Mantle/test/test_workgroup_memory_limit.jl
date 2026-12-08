# A kernel declaring more workgroup memory than its device has is refused while it
# is prepared, with an error naming the kernel, its size and the limit, and nothing
# runs. Nothing checked it on Vulkan, and drivers do not refuse such a pipeline:
# an RTX ran it on garbage, RADV crashed, Lavapipe ran it. A kernel at exactly the
# limit runs.

using Test, Mantle, KernelAbstractions
include(joinpath(@__DIR__, "testbackend.jl"))
const KA = KernelAbstractions

# Writes all `N` slots of its workgroup memory, then sums them, 64 lanes striding.
@kernel function wgmem_sum!(out, ::Val{N}) where {N}
    i = @index(Local, Linear)
    s = @localmem Float32 (N,)
    j = i
    while j <= N
        @inbounds s[j] = Float32(j)
        j += 64
    end
    @synchronize
    acc = 0f0
    j = i
    while j <= N
        @inbounds acc += s[j]
        j += 64
    end
    @inbounds out[i] = acc
end

# Integer sums far below 2^24, so exact in any order.
wgmem_expected(N) = Float32[sum(Float32, i:64:N; init = 0f0) for i in 1:64]

@testset "workgroup memory past the device's limit" begin
    dev = Mantle.Device(TESTBACKEND)
    limit = Mantle.caps(dev).sharedbudget
    n = limit ÷ sizeof(Float32)
    out = KA.allocate(TESTBACKEND, Float32, 64)

    @testset "a kernel at exactly the limit runs" begin
        fill!(out, -1f0)
        wgmem_sum!(TESTBACKEND, 64)(out, Val(n); ndrange = 64)
        KA.synchronize(TESTBACKEND)
        @test Array(out) == wgmem_expected(n)
    end

    @testset "a launch past it throws and runs nothing" begin
        fill!(out, -1f0)
        KA.synchronize(TESTBACKEND)
        t = @test_throws Mantle.WorkgroupMemoryExceeded wgmem_sum!(TESTBACKEND, 64)(out, Val(n + 1);
                                                                                     ndrange = 64)
        e = t.value
        @test e.limit == limit
        @test e.bytes > limit
        msg = sprint(showerror, e)
        @test occursin("wgmem_sum", msg)
        @test occursin(string(e.bytes), msg)
        @test occursin(string(limit), msg)
        KA.synchronize(TESTBACKEND)
        @test Array(out) == fill(-1f0, 64)
    end

    @testset "a plan with it throws at Plan, before any run" begin
        g = Mantle.Graph(dev)
        Mantle.dispatch!(g, wgmem_sum!, (out, Val(n + 1)), 64; group = 64)
        @test_throws Mantle.WorkgroupMemoryExceeded Mantle.Plan(g)
        KA.synchronize(TESTBACKEND)
        @test Array(out) == fill(-1f0, 64)
    end

    @testset "the device runs the kernel at the limit afterwards" begin
        wgmem_sum!(TESTBACKEND, 64)(out, Val(n); ndrange = 64)
        KA.synchronize(TESTBACKEND)
        @test Array(out) == wgmem_expected(n)
    end
end
