"""
The memory pool returns empty blocks while a plan holds a recording, except the
blocks that recording names.

A recording is submitted again on the next `run!`, so a block its command buffer
names must stay for as long as the recording does, even when no region of the
block is live: waiting for the device does not change that. The pool asks each
recording per block (`namesblock`).

It once refused every trim instead as soon as any plan was recorded, so a program
that keeps a plan never gave memory back. A film render whose geometry grows
uploads a slightly larger triangle array each frame; each left its old block
behind, empty, and the device was out of memory after 80 frames with 39 GB
reserved.

A backend that cannot tell which blocks a recording names answers `true` for all,
and keeps every block while a plan is recorded.
"""

using Test, Mantle, KernelAbstractions
include(joinpath(@__DIR__, "testbackend.jl"))
const KA = KernelAbstractions

@kernel function trimchain_bump!(dst, @Const(src))
    i = @index(Global)
    @inbounds dst[i] = src[i] + 1f0
end

"""
A chain of `npass` passes, each reading the previous transient and adding one.

Its own function, and reached through `invokelatest`, as every graph builder in
this suite is.
"""
function chainplan(dev, out, n, npass)
    g = Mantle.Graph(dev)
    seed = Mantle.Buffer(dev, zeros(Float32, n))
    t = [Mantle.Transient.Buffer(g, Float32, n) for _ in 1:(npass + 1)]
    Mantle.dispatch!(g, trimchain_bump!, (t[1], seed), n; name = "seed")
    for k in 1:npass
        Mantle.dispatch!(g, trimchain_bump!, (t[k + 1], t[k]), n; name = "s$k")
    end
    Mantle.dispatch!(g, trimchain_bump!, (out, t[end]), n; name = "out")
    # `seed` is only reachable from the closure above, and the plan has to keep
    # it alive for as long as the recording names it.
    (Mantle.Plan(g), seed)
end

@testset "a trim leaves a recorded plan working" begin
    dev = Mantle.Device(TESTBACKEND)
    sp = Mantle.pool(dev)
    n = 256
    npass = 4

    out = Mantle.Buffer(dev, zeros(Float32, n))
    pl, _seed = Base.invokelatest(chainplan, dev, out, n, npass)
    Mantle.record!(pl)
    @test !Mantle.remappable(pl)

    # Asked directly rather than through the automatic trim, which has gates a
    # test-sized graph never passes. A block the recording names going back to the
    # device shows as a wrong result or a lost device in the run below.
    Mantle.makeroom!(sp, dev)
    Mantle.run!(pl)
    Mantle.waitfor!(pl)
    @test Array(Mantle.storage(out)) == fill(Float32(npass + 2), n)

    Mantle.free!(pl)
    @test Mantle.remappable(pl)
end

"""The block of `b`'s storage."""
blockof(b) = Mantle.region(b.store).block

"""Whether `block` is still one of the pool's."""
inpool(p, block) = any(x -> x === block, Iterators.flatten(values(p.blocks)))

"""
Allocate `frames` buffers of growing size, freeing each once the next exists, with
the automatic trim due at every allocation. Returns the most the pool reserved and
the blocks the buffers were in. Each size is above the pool's block size, so each
buffer gets a block no later one fits.
"""
function growframes!(dev, p, frames)
    old, peak, used = nothing, 0, Mantle.Block[]
    for k in 1:frames
        new = Mantle.Buffer(dev, Float32, ((68 + 4k) << 18,))
        old === nothing || Mantle.free!(old)
        old = new
        push!(used, blockof(new))
        p.policy.last_trim = 0.0
        peak = max(peak, Mantle.reserved(p))
    end
    Mantle.free!(old)
    return peak, used
end

@testset "blocks no recording names go back while a plan is recorded" begin
    dev = Mantle.Device(TESTBACKEND)
    p = Mantle.pool(dev)
    n = 256
    out = Mantle.Buffer(dev, zeros(Float32, n))
    pl, _seed = Base.invokelatest(chainplan, dev, out, n, 4)
    Mantle.record!(pl)

    spare = Mantle.Buffer(dev, Float32, (17 << 20,))     # 68 MiB, a block of its own
    block = blockof(spare)
    named = Mantle.namesblock(dev, pl, block.memory)
    Mantle.free!(spare)
    Mantle.makeroom!(p, dev)
    @test inpool(p, block) == named

    # The automatic trim, on the allocation path, bounds a workload that grows.
    was = (p.policy.trim_threshold, p.policy.last_trim)
    p.policy.trim_threshold = 128 << 20
    try
        base = Mantle.reserved(p)
        # 12 buffers of 72 to 116 MiB: 1128 MiB if none of their blocks goes back.
        peak, used = growframes!(dev, p, 12)
        @test named ? all(b -> inpool(p, b), used) : peak - base < 600 << 20
    finally
        p.policy.trim_threshold, p.policy.last_trim = was
    end

    Mantle.run!(pl)
    Mantle.waitfor!(pl)
    @test Array(Mantle.storage(out)) == fill(6f0, n)
    Mantle.free!(pl)
end

@testset "a block a recording names stays until the recording is dropped" begin
    dev = Mantle.Device(TESTBACKEND)
    p = Mantle.pool(dev)
    n = 17 << 20                                         # 68 MiB, a block of its own
    src = Mantle.Buffer(dev, ones(Float32, n))
    out = Mantle.Buffer(dev, zeros(Float32, 256))
    g = Mantle.Graph(dev)
    Mantle.dispatch!(g, trimchain_bump!, (out, src), 256)
    pl = Base.invokelatest(Mantle.Plan, g)
    Mantle.record!(pl)
    Mantle.run!(pl)
    Mantle.waitfor!(pl)

    # The move patches the recording's addresses; what its commands bind by handle
    # still names the old block, which now has no live region.
    old = blockof(src)
    resize!(src, n + 1024)
    Mantle.makeroom!(p, dev)
    @test isempty(old.live)
    @test inpool(p, old)
    Mantle.run!(pl)
    Mantle.waitfor!(pl)
    @test Array(Mantle.storage(out)) == fill(2f0, 256)

    # Not asserted where another file's recorded plan may name every block.
    named = any(x -> Mantle.namesblock(dev, x, old.memory),
                filter(x -> x !== pl, Mantle.recordedplans(p)))
    Mantle.free!(pl)
    Mantle.makeroom!(p, dev)
    @test inpool(p, old) == named
    Mantle.free!(src)
    Mantle.free!(out)
end

@testset "record! a plan that allocates while it is being written" begin
    dev = Mantle.Device(TESTBACKEND)
    be = TESTBACKEND
    n = 4096
    npass = 64

    out = Mantle.Buffer(dev, zeros(Float32, n))
    pl, seed = Base.invokelatest(chainplan, dev, out, n, npass)

    # Enough passes that recording outgrows one unified block and allocates from
    # inside itself, which is the path Hikari's 72-pass chunk plan took.
    Mantle.record!(pl)
    @test Mantle.recorded(pl)

    Mantle.run!(pl)
    KA.synchronize(be)
    @test Array(Mantle.storage(out)) == fill(Float32(npass + 2), n)

    fill!(Mantle.storage(out), 0f0)
    KA.synchronize(be)
    Mantle.run!(pl)
    KA.synchronize(be)
    @test Array(Mantle.storage(out)) == fill(Float32(npass + 2), n)

    Mantle.free!(pl)
end
