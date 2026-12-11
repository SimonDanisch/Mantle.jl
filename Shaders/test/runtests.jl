using Test
using InteractiveUtils: code_llvm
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

@testset "short constructors state the facts that hold on every device" begin
    eight = DeviceCaps(true, 16, 32, 32, 65536, 1024, 0, 0)
    @test !eight.mapped_matrix && !eight.scheduling_barrier && !eight.buffer_loads
    @test eight.address_index === Int32
    known = DeviceCaps(eight; mapped_matrix = true, scheduling_barrier = true,
                       buffer_loads = true, address_index = Int64)
    @test known.mapped_matrix && known.scheduling_barrier && known.buffer_loads
    @test known.address_index === Int64
    # A copy changes exactly the fields it names.
    @test DeviceCaps(known; subgroup = 64).mapped_matrix
    @test DeviceCaps(known; subgroup = 64).address_index === Int64
    @test DeviceCaps(known).shapes === known.shapes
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
    # The caller's vector proof changes nothing where no backend combines stores.
    empty!(log)
    @test Shaders.coopmat_store_bundle_mapped(
        log, (RecordedFragment(1), RecordedFragment(2)), maps, masks, Shaders.ProvenVectorBundle()) === nothing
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

# The definitions every backend without buffer resources uses: a load selected against a
# read of `base` itself, a store behind one branch. A predicate folds into the offset.
@testset "bounded loads read zero and bounded stores drop at or past the limit" begin
    xs = Float32[1, 2, 3, 4, 5, 6, 7, 8]
    U4 = NTuple{4,VecElement{UInt32}}
    GC.@preserve xs begin
        for p in (pointer(xs), reinterpret(Core.LLVMPtr{Float32,0}, pointer(xs)))
            @test Shaders.bounded_load(Float32, p, UInt32(8), UInt32(16)) === 3f0
            @test Shaders.bounded_load(Float32, p, UInt32(12), UInt32(16)) === 4f0
            @test Shaders.bounded_load(Float32, p, UInt32(16), UInt32(16)) === 0f0
            @test Shaders.bounded_load(Float32, p, typemax(UInt32), UInt32(16)) === 0f0
            @test Shaders.bounded_load(Float32, p, UInt64(28), UInt64(32)) === 8f0
            @test Shaders.bounded_load(U4, p, UInt32(16), UInt32(32)) === U4(VecElement.(reinterpret(UInt32, xs[5:8])))
            @test Shaders.bounded_load(U4, p, UInt32(16), UInt32(16)) === Shaders.zero_value(U4)
        end
    end
    ys = zeros(Float32, 4)
    GC.@preserve ys begin
        p = pointer(ys)
        Shaders.bounded_store!(p, UInt32(4), UInt32(8), 5f0)
        Shaders.bounded_store!(p, UInt32(8), UInt32(8), 7f0)
        Shaders.bounded_store!(p, typemax(UInt32), UInt32(16), 9f0)
        Shaders.bounded_store!(reinterpret(Core.LLVMPtr{Float32,0}, p), UInt32(0), UInt32(8), 3f0)
    end
    @test ys == Float32[3, 5, 0, 0]
    @test Shaders.zero_value(Float16) === Float16(0)
    @test Shaders.zero_value(NTuple{2,VecElement{Float16}}) === (VecElement(Float16(0)), VecElement(Float16(0)))
    # The load is a select, not a branch: an address is chosen, and the value.
    ir = sprint(io -> code_llvm(io, Shaders.bounded_load, Tuple{Type{Float32},Ptr{Float32},UInt32,UInt32};
                                debuginfo = :none))
    @test !occursin(r"\bbr i1", ir)
    @test length(collect(eachmatch(r"select i1", ir))) >= 2
end

# Lava's `Const` arrays load through a `Ptr`, MantleBLAS through a `Ptr` or an `LLVMPtr`.
# Optimized host IR does not keep the metadata, so the unoptimized module is read.
@testset "invariant_pointerref loads through a Ptr and an LLVMPtr" begin
    xs = Float32[1, 2, 3, 4]
    GC.@preserve xs begin
        p = pointer(xs)
        @test Shaders.invariant_pointerref(p, 2, Val(4)) === 3f0
        @test Shaders.invariant_pointerref(reinterpret(Core.LLVMPtr{Float32,0}, p), 0,
                                           Val(4)) === 1f0
    end
    for P in (Ptr{Float32}, Core.LLVMPtr{Float32,1})
        ir = sprint(io -> code_llvm(io, Shaders.invariant_pointerref, Tuple{P,Int,Val{16}};
                                    optimize = false, raw = true, dump_module = true,
                                    debuginfo = :none))
        @test occursin(r"load float, ptr( addrspace\(1\))? %\d+, align 16, !invariant.load", ir)
    end
end

end
