# What ends a membership of the device's residency set, on Metal.
#
# Two owners end memberships: the pool, which forgets a block when it frees it, and the
# use record of a Metal.jl array a recording reaches, whose collection queues a removal
# for after the next drain. The pool frees first, the address goes back to Metal, and a
# new buffer there joins the set; the queued removal must not end that one. It did: a
# removal named only the address, and in RayDemo's benchmark the scene rendered after
# two others lost its mesh under hardware traversal.
#
# A third owner frees before collection: a `KI.allocate` array a launch made resident.
# Its membership has to end at the next synchronize, or the set keeps the memory until a
# garbage collection; MantleBLAS' tests ran out of GPU memory that way after a 10 GB case.
# An allocation that would not fit beside the freed members waits for the device first.

using Test, Mantle, Metal
import KernelInterface as KI
const MB = Mantle.MetalBindings

function residency_setone!(a)
    i = KI.get_global_id().x
    i <= length(a) && (@inbounds a[i] = 1f0)
    return nothing
end

@testset "Metal: a queued removal ends only the membership it was queued for" begin
    dev = Metal.device()
    r = MB.Residency(dev)
    buf = Metal.MTL.MTLBuffer(dev, 256; storage = Metal.SharedStorage)
    owner = Ref(0)
    MB.resident!(r, buf, owner)
    first = r.members[UInt(pointer(buf))]
    # The other owner ends it now, and the buffer joins again.
    MB.forget!(r, buf)
    @test !haskey(r.members, UInt(pointer(buf)))
    MB.resident!(r, (buf,))
    @test r.members[UInt(pointer(buf))] != first
    # The first owner's removal arrives late.
    MB.forget_after_drain!(r, buf, first)
    MB.forget_drained!(r)
    @test haskey(r.members, UInt(pointer(buf)))
    # A removal of the current membership ends it.
    MB.forget_after_drain!(r, buf, r.members[UInt(pointer(buf))])
    MB.forget_drained!(r)
    @test !haskey(r.members, UInt(pointer(buf)))
    Metal.free(buf)
end

@testset "Metal: a membership ends after the drain that follows its owner's collection" begin
    dev = Metal.device()
    r = MB.Residency(dev)
    buf = Metal.MTL.MTLBuffer(dev, 256; storage = Metal.SharedStorage)
    key = UInt(pointer(buf))
    owner, other = Ref(0), Ref(0)
    MB.resident!(r, buf, owner)
    gen = r.members[key]
    # Known already: the membership and its removal stay the first owner's.
    MB.resident!(r, buf, other)
    @test r.members[key] == gen
    finalize(other)
    MB.forget_drained!(r)
    @test haskey(r.members, key)
    # Collected, the owner queues the removal; the drain applies it.
    finalize(owner)
    @test haskey(r.members, key)
    MB.forget_drained!(r)
    @test !haskey(r.members, key)
    Metal.free(buf)
end

@testset "Metal: a freed scratch array leaves the set at the next synchronize" begin
    d = Mantle.Device(MetalBackend())
    r = Mantle.residency(d)
    a = KI.allocate(d, Float32, (1024,))
    buf = a.data[].buffer
    key = UInt(pointer(buf))
    # Not a member until a launch takes it.
    @test !haskey(r.members, key)
    KI.@launch d ndrange=1024 residency_setone!(a)
    KI.synchronize(d)
    # A virtual GPU has no set, and nothing joins one.
    @test haskey(r.members, key) == MB.has_residency_set(r)
    @test all(==(1f0), Array(a))
    KI.unsafe_free!(a)
    @test haskey(r.members, key) == MB.has_residency_set(r)
    KI.synchronize(d)
    @test !haskey(r.members, key)
end

@testset "Metal: an allocation past the working set first drops freed members" begin
    d = Mantle.Device(MetalBackend())
    r = Mantle.residency(d)
    a = KI.allocate(d, Float32, (1024,))
    key = UInt(pointer(a.data[].buffer))
    KI.@launch d ndrange=1024 residency_setone!(a)
    KI.synchronize(d)
    KI.unsafe_free!(a)
    # Room left: nothing waits, and the freed buffer stays until a drain.
    Mantle.releasefreed!(d, 0)
    @test haskey(r.members, key) == MB.has_residency_set(r)
    # Past the working set: the wait takes it out.
    Mantle.releasefreed!(d, Int(d.dev.recommendedMaxWorkingSetSize))
    @test !haskey(r.members, key)
end
