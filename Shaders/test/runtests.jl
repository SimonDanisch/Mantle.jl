using Test
import Shaders
using Shaders: MatrixShape, MatrixShapeRange, DeviceCaps, SubgroupScope, WorkgroupScope,
    supports, matrix_shapes

@testset "Shaders" begin

@testset "a shape range covers multiples of its granularity up to the limit" begin
    g = MatrixShape(Float16, Float32, 16, 16, 16, SubgroupScope())
    r = MatrixShapeRange(g, 256)
    @test supports(r, MatrixShape(Float16, Float32, 64, 32, 16, SubgroupScope()))
    @test supports(r, MatrixShape(Float16, Float32, 256, 256, 256, SubgroupScope()))
    @test !supports(r, MatrixShape(Float16, Float32, 272, 16, 16, SubgroupScope()))
    @test !supports(r, MatrixShape(Float16, Float32, 24, 16, 16, SubgroupScope()))
    @test !supports(r, MatrixShape(Float16, Float16, 32, 32, 16, SubgroupScope()))
    @test !supports(r, MatrixShape(Float16, Float32, 32, 32, 16, WorkgroupScope()))
end

@testset "device caps answer from the table and the ranges, gated by coopmat" begin
    tile = MatrixShape(Float16, Float32, 16, 16, 16, SubgroupScope())
    wide = MatrixShape(Float16, Float32, 64, 32, 16, SubgroupScope())
    eight = DeviceCaps(true, 16, 32, 32, 65536, 1024, 0, 0)
    @test matrix_shapes(eight) == [tile]
    @test isempty(eight.shape_ranges)
    @test supports(eight, tile)
    @test !supports(eight, wide)

    ranged = DeviceCaps(eight; shape_ranges = [MatrixShapeRange(tile, 128)])
    @test supports(ranged, wide)
    @test DeviceCaps(ranged; tile = 8).shape_ranges == ranged.shape_ranges
    off = DeviceCaps(ranged; coopmat = false)
    @test !supports(off, tile)
    @test !supports(off, wide)
    @test length(off.shape_ranges) == 1
end

# A fragment the bundle fallback stores, recording where each store went.
struct RecordedFragment
    id::Int
end
Shaders.coopmat_store_mapped(log::Vector{Any}, m::RecordedFragment, map, mask) =
    push!(log, (m.id, map(0, 0), mask(0, 0)))

@testset "the mapped bundle fallback stores each fragment through its own map" begin
    log = Any[]
    maps = (Returns(10), Returns(20))
    masks = (Returns(true), Returns(false))
    @test Shaders.coopmat_store_bundle_mapped(
        log, (RecordedFragment(1), RecordedFragment(2)), maps, masks) === nothing
    @test log == [(1, 10, true), (2, 20, false)]
    empty!(log)
    Shaders.coopmat_store_mapped(log, RecordedFragment(3), Returns(7))
    @test log == [(3, 7, true)]
    @test Shaders.unmasked_matrix_element(5, 9)
end

@testset "reference implementations and host answers" begin
    @test Shaders.compiler_phase_boundary() === nothing
    @test Shaders.dot4x8(0x04030201, 0xfffefdff) == Int32(-1 * 1 - 3 * 2 - 2 * 3 - 1 * 4)
    @test_throws ErrorException Shaders.vertex_index()
    @test_throws ErrorException Shaders.set_frag_depth!(0.5f0)
    @test Shaders.clip_y(0.25f0) == 0.25f0
end

end
