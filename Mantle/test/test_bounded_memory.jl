# `Shaders.bounded_load` and `Shaders.bounded_store!` on a device: zero past the limit,
# nothing written past it, a predicate folded into the offset. ROCm lowers them to buffer
# instructions through a resource whose record count is the limit; Vulkan keeps the load
# a select and the store a call until Lava makes it a selection after structurization;
# CUDA and Metal take Shaders' definitions. Mantle's access walk must see the store as a
# write and the loads as reads on every one of them (an undeclared intrinsic is refused).
#
# A window of a larger buffer, the limit inside the window, a canary past it: the limit,
# not the memory, decides what is read and written.

using Test, Mantle, Shaders
import KernelInterface as KI

const BOUNDED_BACKEND = isdefined(Main, :MANTLE_TEST_BACKEND) ?
    Main.MANTLE_TEST_BACKEND : Mantle.defaultbackend()

const U4 = NTuple{4,VecElement{UInt32}}

# Lane i: element i of `src` below `n` elements, plus the first element of its i-th
# 16-byte vector below `n4` elements; stored as element i of `out` where i < `m` (folded
# into the offset) and below `limit` elements.
function bounded_kernel!(out, src, n::Int32, n4::Int32, m::Int32, limit::Int32)
    i = (KI.get_global_id().x - 1) % Int32
    v = Shaders.bounded_load(Float32, pointer(src), (i % UInt32) * UInt32(4), (n % UInt32) * UInt32(4))
    w = Shaders.bounded_load(U4, pointer(src), (i % UInt32) * UInt32(16), (n4 % UInt32) * UInt32(4))
    offset = ifelse(i < m, (i % UInt32) * UInt32(4), typemax(UInt32))
    Shaders.bounded_store!(pointer(out), offset, (limit % UInt32) * UInt32(4), v + reinterpret(Float32, w[1].value))
    return nothing
end

@testset "bounded loads and stores — $(nameof(typeof(BOUNDED_BACKEND)))" begin
    dev = Mantle.todevice(BOUNDED_BACKEND)
    src = Mantle.devicearray(dev, Float32.(1:64))
    store = Mantle.devicearray(dev, fill(-1f0, 96))
    out = view(store, 1:40)
    n, n4, m, limit = 37, 32, 33, 30
    args = (out, src, Int32(n), Int32(n4), Int32(m), Int32(limit))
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
