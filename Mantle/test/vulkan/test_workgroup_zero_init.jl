# Workgroup (shared) memory must start zeroed.
#
# Vulkan leaves Workgroup storage undefined at the start of a dispatch, so a
# kernel that reads a slot it never wrote sees garbage. AcceleratedKernels'
# block-level merge does exactly that when `len < 2 * block_size`, which
# produces wrong results without zero-init and forces an
# `AK.merge_sort_by_key!` override in
# array/mapreduce.jl. That override was circular — AK builds `sortperm` *on top
# of* `merge_sort_by_key!` — so the two recursed until either a
# StackOverflowError or 34 GB of pool growth and ERROR_OUT_OF_DEVICE_MEMORY.
#
# The fix is at the source: the Workgroup Block variable is emitted with an
# OpConstantNull initializer (shaderZeroInitializeWorkgroupMemory, Vulkan 1.3
# core), so every kernel starts with zeroed shared memory.

using Test, KernelAbstractions
import KernelInterface as KI
include(joinpath(@__DIR__, "..", "testbackend.jl"))
const KA = KernelAbstractions

@kernel function _read_unwritten_shared!(out)
    i = @index(Local, Linear)
    scratch = @localmem Float32 (64,)
    # Write only the first half; the second half is never stored to.
    if i <= 32
        @inbounds scratch[i] = 1.0f0
    end
    @synchronize
    @inbounds out[i] = scratch[i]
end

@testset "workgroup memory is zero-initialized" begin
    be = TESTBACKEND
    out = KA.allocate(be, Float32, 64)
    fill!(out, -1.0f0)
    _read_unwritten_shared!(be, 64)(out; ndrange = 64)
    KA.synchronize(be)
    got = Array(out)

    @test all(got[1:32] .== 1.0f0)     # written half
    @test all(got[33:64] .== 0.0f0)    # never written -> must read as zero
end

function _exchange_workgroup!(out)
    lane = KI.get_local_id().x
    scratch = KI.localmemory(Int32, Val((64,)))
    @inbounds scratch[lane] = Int32(lane)
    KI.barrier(KI.LOCAL_MEM_FENCE)
    @inbounds out[lane] = scratch[65 - lane]
    return nothing
end

@testset "workgroup reservation preserves a valid SPIR-V block" begin
    tt = Tuple{Mantle.devicebuffertype(TESTBACKEND, Int32, 1)}
    job = Mantle.lava_kernel_job(_exchange_workgroup!, tt;
                                workgroup_size = (64, 1, 1), features = TESTBACKEND.features)
    spirv = Mantle.compile_or_lookup(job).spirv_bytes
    layout, types = Mantle.spirv_workgroup_layout(spirv)
    bytes = Mantle.spirv_workgroup_bytes(layout, types)
    padded = Mantle.reserve_workgroup_memory(spirv, layout, types, bytes, 32 * 1024)
    @test Mantle.spirv_workgroup_bytes(spirv) == bytes == 64 * sizeof(Int32)
    @test Mantle.spirv_workgroup_bytes(padded) == 32 * 1024
    @test Mantle.validate_spirv(padded) === nothing
end
