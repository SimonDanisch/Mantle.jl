# `Shaders.bounded_load` and `Shaders.bounded_store!` on a device: zero past the limit,
# nothing written past it, a predicate folded into the offset. ROCm lowers them to buffer
# instructions through a resource whose record count is the limit; Vulkan keeps the load
# a select and the store a call until Lava makes it a selection after structurization;
# CUDA and Metal take Shaders' definitions. Mantle's access walk must see the store as a
# write and the loads as reads on every one of them (an undeclared intrinsic is refused).
#
# A window of a larger buffer, the limit inside the window, a canary past it: the limit,
# not the memory, decides what is read and written. Offsets and limits of 32 and of 64 bits
# (MantleBLAS addresses guarded tiles of operands past 4 GiB with 64-bit ones): ROCm's buffer
# resources hold a 32-bit record count, so 64-bit offsets take Shaders' definitions there.

using Test, Mantle, Shaders
import KernelInterface as KI

const BOUNDED_BACKEND = isdefined(Main, :MANTLE_TEST_BACKEND) ?
    Main.MANTLE_TEST_BACKEND : Mantle.defaultbackend()

const U4 = NTuple{4,VecElement{UInt32}}

# Lane i: element i of `src` below `n` elements, plus the first element of its i-th
# 16-byte vector below `n4` elements; stored as element i of `out` where i < `m` (folded
# into the offset) and below `limit` elements. Offsets and limits of type `U`.
function bounded_kernel!(out, src, n::Int32, n4::Int32, m::Int32, limit::Int32, ::Val{U}) where {U}
    i = (KI.get_global_id().x - 1) % Int32
    v = Shaders.bounded_load(Float32, pointer(src), (i % U) * U(4), (n % U) * U(4))
    w = Shaders.bounded_load(U4, pointer(src), (i % U) * U(16), (n4 % U) * U(4))
    offset = ifelse(i < m, (i % U) * U(4), typemax(U))
    Shaders.bounded_store!(pointer(out), offset, (limit % U) * U(4), v + reinterpret(Float32, w[1].value))
    return nothing
end

@testset "bounded loads and stores, $U offsets, $(nameof(typeof(BOUNDED_BACKEND)))" for U in (UInt32, UInt64)
    dev = Mantle.todevice(BOUNDED_BACKEND)
    src = Mantle.devicearray(dev, Float32.(1:64))
    store = Mantle.devicearray(dev, fill(-1f0, 96))
    out = view(store, 1:40)
    n, n4, m, limit = 37, 32, 33, 30
    args = (out, src, Int32(n), Int32(n4), Int32(m), Int32(limit), Val(U))
    kernel = KI.kernel_function(dev, bounded_kernel!, Tuple{map(a -> Core.Typeof(KI.argconvert(dev, a)), args)...})
    kernel(args...; ndrange = 64, workgroupsize = 64)
    KI.synchronize(dev)
    got = Array(store)
    want = fill(-1f0, 96)
    for i in 0:min(m, limit)-1
        want[i+1] = (i < n ? Float32(i + 1) : 0f0) + (4i < n4 ? Float32(4i + 1) : 0f0)
    end
    @test got == want
end
