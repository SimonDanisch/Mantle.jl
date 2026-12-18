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
    # A 64-bit offset into a device pointer is a plain address: no sign check, no throw.
    for U in (UInt32, UInt64)
        ir = sprint(io -> code_llvm(io, Shaders.bounded_load, Tuple{Type{Float32},Core.LLVMPtr{Float32,1},U,U};
                                    debuginfo = :none))
        @test !occursin(r"\bbr i1", ir)
        @test !occursin("throw", ir)
    end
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

# A backend's own device pointer: an offset into a byte table. `bounded_load` and
# `bounded_store!` reach it through the three pointer primitives.
struct TablePointer{T}
    bytes::Vector{UInt8}
    offset::Int
end
Shaders.byte_pointer(::Type{T}, p::TablePointer, offset) where {T} =
    TablePointer{T}(p.bytes, p.offset + Int(offset))
Shaders.aligned_load(p::TablePointer{T}) where {T} =
    only(reinterpret(T, p.bytes[(p.offset + 1):(p.offset + sizeof(T))]))
function Shaders.aligned_store!(p::TablePointer{T}, v::T) where {T}
    p.bytes[(p.offset + 1):(p.offset + sizeof(T))] .= reinterpret(UInt8, [v])
    return nothing
end

@testset "bounded accesses go through a backend's own pointer type" begin
    bytes = collect(reinterpret(UInt8, Float32[1, 2, 3, 4]))
    p = TablePointer{Float32}(bytes, 0)
    @test Shaders.bounded_load(Float32, p, UInt32(8), UInt32(16)) === 3f0
    @test Shaders.bounded_load(Float32, p, UInt32(16), UInt32(16)) === 0f0
    Shaders.bounded_store!(p, UInt32(4), UInt32(16), 9f0)
    Shaders.bounded_store!(p, UInt32(16), UInt32(16), 7f0)
    @test reinterpret(Float32, bytes) == Float32[1, 9, 3, 4]
end

@testset "bestshape prefers the squarest, then the largest shape of a type pair and scope" begin
    sub(M, N, K) = MatrixShape(Float16, Float32, M, N, K, SubgroupScope())
    int8 = MatrixShape(Int8, Int32, 32, 32, 32, SubgroupScope())
    whole = MatrixShape(Float16, Float32, 32, 32, 16, WorkgroupScope())
    shapes = [sub(16, 8, 8), sub(8, 8, 8), sub(16, 16, 16), int8, whole]
    @test Shaders.bestshape(shapes, Float16, Float32) == sub(16, 16, 16)
    @test Shaders.bestshape(shapes, Int8, Int32) == int8
    @test Shaders.bestshape(shapes, Float16, Float32; scope = WorkgroupScope()) == whole
    @test Shaders.bestshape(shapes, Float32, Float32) === nothing

    caps = DeviceCaps(true, 16, 32, 32, 65536, 1024, 0, 0,
                      [(128, 32, 16, 16), (256, 32, 32, 16)], shapes)
    @test Shaders.bestshape(caps, Float16, Float32) == sub(16, 16, 16)
    @test Shaders.bestshape(DeviceCaps(caps; coopmat = false), Float16, Float32) === nothing
    @test Shaders.wggranularity(caps, 256) == (32, 32, 16)
    @test Shaders.wggranularity(caps, 64) === nothing

    # A shape's identity is its values.
    @test hash(sub(8, 8, 8)) == hash(sub(8, 8, 8))
    @test unique([sub(8, 8, 8), sub(8, 8, 8), sub(16, 8, 8)]) == [sub(8, 8, 8), sub(16, 8, 8)]
    @test sprint(show, sub(16, 8, 8)) == "MatrixShape(Float16->Float32 16x8x8 SubgroupScope)"
end

struct TableBackend <: Shaders.KI.Backend end
Shaders.caps(::TableBackend) = DeviceCaps(true, 16, 32, 32, 65536, 1024, 0, 0)

@testset "a backend answers the shape queries through caps, and no extension by default" begin
    backend = TableBackend()
    tile = MatrixShape(Float16, Float32, 16, 16, 16, SubgroupScope())
    @test matrix_shapes(backend) == [tile]
    @test supports(backend, tile)
    @test Shaders.bestshape(backend, Float16, Float32) == tile
    @test !Shaders.supports_coopmat_perelement(backend)
    @test !Shaders.supports_coopmat_reduce(backend)
    @test !Shaders.supports_coopmat_convert(backend)
    @test !Shaders.supports_flexible_coopmat_shapes(backend)
    @test !Shaders.supports_tensor_addressing(backend)
end

@testset "a cooperative matrix type states its shape, use and scope" begin
    A = Shaders.AcceleratedMatrix{Float16,16,8,Shaders.MatrixA}
    @test Shaders.matrixuse(A) === Shaders.MatrixA
    @test Shaders.matrixscope(A) === SubgroupScope
    a = A(Int32(0))
    @test size(a) == (16, 8)
    @test Shaders.matrixuse(a) === Shaders.MatrixA
    @test Shaders.matrixscope(Shaders.WorkgroupMatrix{Float32,32,32,Shaders.Accumulator}) ===
          WorkgroupScope
end

@testset "tensor clamp values are the bits of the fill in the component type" begin
    @test Shaders.tensor_clampbits(1.0, Float32) === reinterpret(Int32, 1f0)
    @test Shaders.tensor_clampbits(1.0, Float16) === Int32(0x3c00)
    @test Shaders.tensor_clampbits(7, Int8) === Int32(7)
end

@testset "a topology gives its vertices per primitive, its stride and its primitive count" begin
    topologies = (Shaders.PointList(), Shaders.LineList(), Shaders.LineStrip(),
                  Shaders.TriangleList(), Shaders.TriangleStrip(),
                  Shaders.LineListAdjacency(), Shaders.LineStripAdjacency())
    @test Shaders.primitivevertices.(topologies) == (1, 2, 2, 3, 3, 4, 4)
    @test Shaders.inputvertices.(topologies) == (1, 2, 2, 3, 3, 4, 4)
    @test Shaders.primitivestride.(topologies) == (1, 2, 1, 3, 1, 4, 1)
    @test Shaders.primitivecount(Shaders.TriangleList(), 7) == 2
    @test Shaders.primitivecount(Shaders.TriangleStrip(), 7) == 5
    @test Shaders.primitivecount(Shaders.LineListAdjacency(), 9) == 2
    @test Shaders.primitivecount(Shaders.LineStripAdjacency(), 9) == 6
    # Fewer vertices than one primitive needs draw nothing.
    @test Shaders.primitivecount(Shaders.LineStrip(), 1) == 0
    @test Shaders.primitivecount(Shaders.TriangleStrip(), 1) == 0
    @test Shaders.firstinputvertex(Shaders.TriangleList(), Int32(3)) === Int32(7)
    @test Shaders.firstinputvertex(Shaders.TriangleStrip(), Int32(3)) === Int32(3)
    @test_throws ArgumentError Shaders.primitivevertices(Shaders.PatchList())
    @test_throws ArgumentError Shaders.primitivestride(Shaders.PatchList())
end

@testset "stage configurations hold their constants and refuse bounds no stage has" begin
    geometry = Shaders.GeometryConfig(; input = Shaders.LineStripAdjacency(), max_vertices = 4)
    @test geometry.input_topology === Shaders.LineStripAdjacency()
    @test geometry.output_topology === Shaders.TriangleStrip()
    @test (geometry.max_vertices, geometry.invocations) == (4, 1)
    @test_throws ArgumentError Shaders.GeometryConfig(; max_vertices = 0)
    @test_throws ArgumentError Shaders.GeometryConfig(; invocations = 0)

    mesh = Shaders.MeshConfig(; max_vertices = 64, max_primitives = 32, threads = 16)
    @test (mesh.max_vertices, mesh.max_primitives, mesh.threads) == (64, 32, 16)
    @test mesh.topology === Shaders.TriangleList()
    @test_throws ArgumentError Shaders.MeshConfig(; max_vertices = 0, max_primitives = 1)
    @test_throws ArgumentError Shaders.MeshConfig(; max_vertices = 257, max_primitives = 1)
    @test_throws ArgumentError Shaders.MeshConfig(; max_vertices = 3, max_primitives = 0)
    @test_throws ArgumentError Shaders.MeshConfig(; max_vertices = 3, max_primitives = 1, threads = 0)
    @test Shaders.ObjectConfig().threads == 1
end

@testset "a vertex body asks for its index with a leading VertexIndex" begin
    indexed(vid::Shaders.VertexIndex, x::Float32) = x + vid.value
    plain(x::Float32) = x
    @test Shaders.wantsvertexindex(indexed, (Float32,))
    @test !Shaders.wantsvertexindex(plain, (Float32,))
    @test Shaders.VertexIndex(3).value === Int32(3)
end

@testset "an interface list splits into per-vertex and per-primitive outputs" begin
    outputs = (uv = NTuple{2,Float32}, halfwidth = Shaders.Flat{Float32},
               color = Shaders.Flat{NTuple{4,Float32}})
    @test Shaders.flatnames(outputs) == (:halfwidth, :color)
    @test Shaders.smoothnames(outputs) == (:uv,)
    @test Shaders.valuetypes(outputs) ==
          (uv = NTuple{2,Float32}, halfwidth = Float32, color = NTuple{4,Float32})
    @test Shaders.isflat(Shaders.Flat{Float32}) && !Shaders.isflat(Float32)
    @test Shaders.unflat(Shaders.Flat{Float32}) === Float32
    @test Shaders.unflat(Float32) === Float32
end

@testset "the mesh emitter assembles primitives in a host output object" begin
    vertex(i) = (position = (Float32(i), 0f0, 0f0, 1f0), uv = Float32(i))
    emitted(topology, n; vbase = 1, pbase = 1, maxprimitives = n) = begin
        out = Shaders.HostMeshOutput()
        e = Shaders.MeshEmitter{topology}(out, vbase, pbase, maxprimitives)
        for i in 1:n
            Shaders.emit!(e, vertex(i))
        end
        (out, e)
    end

    # A strip alternates winding, so that every triangle faces the same way.
    out, e = emitted(Shaders.TriangleStrip, 4)
    @test (Shaders.nvertices(e), Shaders.nprimitives(e)) == (4, 2)
    @test Shaders.primitives(out) == [(1, 2, 3), (3, 2, 4)]
    @test Shaders.vertices(out) == vertex.(1:4)

    # `endprimitive!` restarts the strip, and `finish!` points the unused slots at
    # one vertex outside the clip volume.
    Shaders.endprimitive!(e)
    for i in 5:7
        Shaders.emit!(e, vertex(i))
    end
    @test Shaders.primitives(out) == [(1, 2, 3), (3, 2, 4), (5, 6, 7)]
    cull = (position = (2f0, 2f0, 2f0, 1f0), uv = 0f0)
    Shaders.finish!(e, cull)
    @test (Shaders.nvertices(e), Shaders.nprimitives(e)) == (7, 4)
    @test Shaders.primitives(out) == [(1, 2, 3), (3, 2, 4), (5, 6, 7), (8, 8, 8)]
    @test last(Shaders.vertices(out)) == cull
    # An emitter that filled its budget writes no cull vertex.
    full, filled = emitted(Shaders.TriangleList, 6; maxprimitives = 2)
    Shaders.finish!(filled, cull)
    @test Shaders.primitives(full) == [(1, 2, 3), (4, 5, 6)]
    @test length(Shaders.vertices(full)) == 6

    @test Shaders.primitives(first(emitted(Shaders.LineStrip, 3))) == [(1, 2), (2, 3)]
    @test Shaders.primitives(first(emitted(Shaders.LineList, 4))) == [(1, 2), (3, 4)]
    @test Shaders.primitives(first(emitted(Shaders.PointList, 2))) == [(1,), (2,)]
    # An invocation writes the slots from its own bases.
    @test Shaders.primitives(first(emitted(Shaders.TriangleList, 3; vbase = 9, pbase = 5))) ==
          [(9, 10, 11)]

    # A `Flat` output is written once per primitive, and not with the vertex.
    out = Shaders.HostMeshOutput()
    e = Shaders.MeshEmitter{Shaders.PointList,(:size,)}(out, 1, 1, 1)
    Shaders.emit!(e, (position = (0f0, 0f0, 0f0, 1f0), size = 2f0))
    @test Shaders.vertices(out) == [(position = (0f0, 0f0, 0f0, 1f0),)]
    @test Shaders.primitivedata(out) == [(size = 2f0,)]

    @test_throws ErrorException Shaders.mesh_thread_index()
    @test_throws ErrorException Shaders.emit!(Shaders.NativeEmitter{Nothing}(), (position = 1,))
    @test_throws ErrorException Shaders.endprimitive!(Shaders.NativeEmitter{Nothing}())
end

end
