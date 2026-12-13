# A kernel declaring more workgroup memory than its device has is refused while it
# is prepared, with an error naming the kernel, its size and the limit, and nothing
# runs. Nothing checked it on Vulkan, and drivers do not refuse such a pipeline:
# an RTX ran it on garbage, RADV crashed, Lavapipe ran it. A kernel at exactly the
# limit runs.

using Test, Mantle, KernelAbstractions
import KernelInterface as KI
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

function wgmem_exchange!(out, rounds::Int32, ::Val{WG}) where {WG}
    lane = (KI.get_local_id().x - 1) % Int32
    group = (KI.get_group_id().x - 1) % Int32
    width = Int32(WG)
    value = group * width + lane
    shared = KI.localmemory(Int32, Val((WG,)))
    step = Int32(0)
    while step < rounds
        @inbounds shared[lane + Int32(1)] = value
        KI.barrier(KI.LOCAL_MEM_FENCE)
        @inbounds value = shared[((lane + Int32(1)) & (width - Int32(1))) + Int32(1)]
        KI.barrier(KI.LOCAL_MEM_FENCE)
        step += Int32(1)
    end
    @inbounds out[group * width + lane + Int32(1)] = value
    return nothing
end

@testset "independent workgroups can repeatedly exchange their shared data" begin
    dev = Mantle.Device(TESTBACKEND)
    groups, rounds = 31, 13
    for width in (64, 128, 256)
        width <= Mantle.caps(dev).workgrouplimit || continue
        out = KI.allocate(dev, Int32, (width * groups,))
        expected = Int32[width * group + mod(lane + rounds, width)
                         for group in 0:(groups - 1) for lane in 0:(width - 1)]
        for _ in 1:40
            KI.@launch dev numgroups=groups workgroupsize=width wgmem_exchange!(out, Int32(rounds), Val(width))
            @test Array(out) == expected
        end
    end
end

if TESTBACKEND isa Mantle.LavaDevice
    @testset "workgroup reservation preserves a valid SPIR-V block" begin
        tt = Tuple{Mantle.devicebuffertype(TESTBACKEND, Int32, 1),Int32,Val{64}}
        job = Mantle.lava_kernel_job(wgmem_exchange!, tt;
                                   workgroup_size = (64, 1, 1), features = TESTBACKEND.features)
        spirv = Mantle.compile_or_lookup(job).spirv_bytes
        layout, types = Mantle.spirv_workgroup_layout(spirv)
        bytes = Mantle.spirv_workgroup_bytes(layout, types)
        padded = Mantle.reserve_workgroup_memory(spirv, layout, types, bytes, 32 * 1024)
        @test Mantle.spirv_workgroup_bytes(spirv) == bytes == 64 * sizeof(Int32)
        @test Mantle.spirv_workgroup_bytes(padded) == 32 * 1024
        @test Mantle.validate_spirv(padded) === nothing
    end
end

@testset "workgroup memory past the device's limit" begin
    dev = Mantle.Device(TESTBACKEND)
    limit = Mantle.caps(dev).sharedbudget
    n = limit ÷ sizeof(Float32)
    out = KA.allocate(TESTBACKEND, Float32, 64)

    @testset "the memory guard reports the kernel and budget" begin
        @test Mantle.checkworkgroupmemory(dev, wgmem_sum!, limit) === nothing
        t = @test_throws Mantle.WorkgroupMemoryExceeded Mantle.checkworkgroupmemory(
            dev, wgmem_sum!, limit + sizeof(Float32))
        @test t.value.limit == limit
        @test t.value.bytes == limit + sizeof(Float32)
        @test occursin("wgmem_sum", sprint(showerror, t.value))
    end

    @testset "a kernel at exactly the limit runs" begin
        fill!(out, -1f0)
        wgmem_sum!(TESTBACKEND, 64)(out, Val(n); ndrange = 64)
        KA.synchronize(TESTBACKEND)
        @test Array(out) == wgmem_expected(n)
    end

    # Metal obtains the static allocation size from a linked pipeline. Compiling
    # an oversized kernel can fail before that query and disable the virtual GPU
    # for the rest of the process. Exercise the guard above without that link.
    can_link_oversize = !(Mantle.syncbackend(dev) isa Mantle.MetalAPI)
    test_capability("a launch past it throws and runs nothing", can_link_oversize,
                    "oversized workgroup memory can be inspected before native linking") do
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

    test_capability("a plan with it throws at Plan, before any run", can_link_oversize,
                    "oversized workgroup memory can be inspected before native linking") do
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
