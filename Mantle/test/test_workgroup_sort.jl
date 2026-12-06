using Test, KernelAbstractions
include(joinpath(@__DIR__, "testbackend.jl"))
const AK = Mantle.AcceleratedKernels

# The observable symptom: AK's block-level merge for len < 2*block_size (256).
# AcceleratedKernels 0.5 spells it `sort_by_key!` with the algorithm as an
# argument; the block size is pinned so that 7 and 100 stay below two blocks.
@testset "merge sort by key is correct below 2*block_size" begin
    for n in (7, 100, 511, 1000)
        h = rand(UInt32, n)
        k = Mantle.devicearray(TESTBACKEND, copy(h))
        v = Mantle.devicearray(TESTBACKEND, collect(Int32(1):Int32(n)))
        AK.sort_by_key!(k, v; alg = AK.MergeSort(block_size = 128))
        Mantle.flush!(Mantle.Device(TESTBACKEND))
        @test Array(k) == sort(h)
        @test h[Array(v)] == sort(h)   # values permuted consistently with keys
    end
end

# sortperm must terminate (no mutual recursion) and not blow up the pool.
@testset "sortperm terminates and does not balloon the pool" begin
    n = 100_000
    # What the device's pool holds: device arrays suballocate from it.
    held() = Mantle.reserved(Mantle.pool(Mantle.Device(TESTBACKEND)))
    before = held()
    h = rand(UInt32, n)
    v = Mantle.devicearray(TESTBACKEND, copy(h))
    ix = Mantle.devicearray(TESTBACKEND, collect(Int32(1):Int32(n)))
    AK.sortperm!(ix, v)
    Mantle.flush!(Mantle.Device(TESTBACKEND))
    @test h[Array(ix)] == sort(h)
    # Recursion through that override grows the pool by tens of GB before dying.
    @test held() - before < 256_000_000
end
