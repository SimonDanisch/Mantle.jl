const TEST_LAVAPIPE = "--lavapipe" in ARGS
const TEST_METAL = "--metal" in ARGS
TEST_LAVAPIPE && include(joinpath(@__DIR__, "select_lavapipe.jl"))

using Mantle, Test

if TEST_METAL
    availablebackends() == [:metal] || error("Metal CI requires Metal as the sole backend")
    @info "Metal test device" device = Mantle.devicename(Mantle.Device())
end

include(joinpath(@__DIR__, "test_capabilities.jl"))
include(joinpath(@__DIR__, "test_inventory.jl"))

if TEST_LAVAPIPE
    availablebackends() == [:vulkan] || error("Lavapipe CI requires the Vulkan backend")
    name = Mantle.devicename(Mantle.Device())
    occursin("llvmpipe", lowercase(name)) || error("Expected Lavapipe, selected $name")
end

# ONE outer testset around everything, and the reason is the failure mode the
# comment below already describes — from the other side.
#
# `@testset` only throws at the END of the OUTERMOST one. Several of those at
# top level, with bare `include`s between them, means the first one with a
# failure ended the run and everything after it never ran. Measured on
# 2026-08-30: nine errors in `sync` — one ambiguous name — and the 130 Vulkan
# backend files below reported nothing at all, which reads as "the suite
# stopped" when it should read "one testset failed and here is the rest".
#
# Nested, they record and the run continues; the summary at the bottom is still
# one number and the process still exits non-zero.
@testset "Mantle.jl" begin

if TEST_LAVAPIPE || TEST_METAL
    @testset "CI device can exercise the shared suite" begin
        dev = Mantle.Device()
        @test Mantle.supports_graphics(dev)
        @test Mantle.supports_mesh_pipeline(dev)
        @test !Mantle.supports_procedural_traversal(dev) || Mantle.supports_hwtlas(dev)
        @test !TEST_LAVAPIPE || Mantle.supports_procedural_traversal(dev)
        @test Mantle.supportspredicate(dev)
        @test get(ENV, "MANTLE_TEST_WINDOWS", "1") != "0"
    end
end

# The device vocabulary belongs to the `Shaders` package; Lava only lowers it.
include(joinpath(@__DIR__, "test_matrix_vocabulary.jl"))
# Native ROCm contracts that need AMDGPU loaded but no device: the capture adapter,
# the mapped bundle store's validated gfx1151 code and the matrix address width.
# Their device halves run in `test_native_rocm_matrix.jl`.
if Base.get_extension(Mantle, :MantleROCmExt) !== nothing
    include(joinpath(@__DIR__, "test_rocm_capture_contract.jl"))
    ROCmCaptureTests.cpu()
    include(joinpath(@__DIR__, "native_mapped_store.jl"))
    NativeMappedStoreTests.cpu()
    include(joinpath(@__DIR__, "native_rocm_address_width.jl"))
    NativeROCmAddressWidth.cpu()
end
# Native CUDA contracts that need CUDA loaded but no device: the extension's host
# arithmetic and the PTX of its matrix, mapped-memory and barrier lowerings. Their
# device half runs in `test_native_cuda_device.jl`.
if Base.get_extension(Mantle, :MantleCUDAExt) !== nothing
    include(joinpath(@__DIR__, "native_cuda_contracts.jl"))
    NativeCUDAContractTests.cpu()
    include(joinpath(@__DIR__, "native_cuda_compile.jl"))
    NativeCUDACompileTests.cpu()
    include(joinpath(@__DIR__, "native_cuda_mapped.jl"))
    NativeCUDAMappedTests.cpu(NativeCUDACompileTests.native_cuda_offline_compile)
end

# Relative to this checkout, not to the tree it was first written in: `dev/Mantle`
# and `dev/minimalloc` are siblings wherever the project is checked out, and an
# absolute path here silently reads another tree's benchmarks — or fails on a
# machine that has only one of them.
global BENCH = normpath(joinpath(@__DIR__, "..", "..", "..", "minimalloc", "benchmarks"))

# The corpus is an EXTERNAL checkout, and unguarded its absence takes the whole
# suite down: the four testsets below err, the enclosing `@testset "Mantle"`
# throws at its `end`, and the exception propagates out of this file, so the
# `sync` testset and all six GPU test files never run. That reads as "the suite
# failed", not as "six files were skipped", which is the worse of the two
# failure modes by a distance.
#
# Guarded rather than deleted: with the corpus present these are the only thing
# pinning how GOOD the packing is, as opposed to merely legal. Clone it beside this checkout to get them back:
#     git clone https://github.com/google/minimalloc ../../../minimalloc
global HAVE_BENCH = isdir(BENCH)
HAVE_BENCH || @warn """
    minimalloc benchmarks not found at $BENCH — the packing-QUALITY ratchet is \
    NOT running. Everything else in this suite still is. Clone google/minimalloc \
    as a sibling of this checkout to enable it."""

@testset "Mantle" begin

@testset "spans are half-open" begin
    @test length(Span(3, 9)) == 6
    @test isempty(Span(4, 4))
    @test_throws ArgumentError Span(9, 3)
    # Qualified: GeometryBasics also exports `overlaps`, so an unqualified call
    # is ambiguous the moment anything has loaded it — which is any session that
    # ran a bench first.
    @test Mantle.overlaps(Span(0, 3), Span(2, 5))
    @test !Mantle.overlaps(Span(0, 3), Span(3, 5))   # touching is not overlapping
    @test Mantle.from_closed(0, 2) == Span(0, 3)
end

@testset "csv: the end-column trap" begin
    dir = mktempdir()
    upper = joinpath(dir, "u.csv"); write(upper, "id,lower,upper,size\nb,0,3,4\n")
    ending = joinpath(dir, "e.csv"); write(ending, "id,lower,end,size\nb,0,3,4\n")
    @test readproblem(upper, 10).items[1].live == Span(0, 3)
    @test readproblem(ending, 10).items[1].live == Span(0, 4)   # inclusive, +1
end

@testset "csv: gaps" begin
    dir = mktempdir()
    f = joinpath(dir, "g.csv")
    write(f, "id,lower,upper,size,gaps\nb,0,20,4,9-11 12-14@2:13\n")
    g = readproblem(f, 10).items[1].gaps
    @test length(g) == 2
    @test g[1].during == Span(9, 11) && g[1].window === nothing
    @test g[2].during == Span(12, 14) && g[2].window == OffsetWindow(2, 13)
end

@testset "segments apply gaps" begin
    i = Item("x", Span(0, 10), 4; gaps = [Gap(Span(4, 6), nothing)])
    @test segments(i) == [(Span(0, 4), 4), (Span(6, 10), 4)]
    j = Item("y", Span(0, 10), 4; gaps = [Gap(Span(4, 6), OffsetWindow(0, 1))])
    @test segments(j) == [(Span(0, 4), 4), (Span(4, 6), 1), (Span(6, 10), 4)]
end

HAVE_BENCH && @testset "the README instance is solved optimally" begin
    p = readproblem(joinpath(BENCH, "examples", "input.12.csv"), 12)
    pl = place(p)
    @test [pl.offsets[i.id] for i in p.items] == [8, 8, 4, 4, 0]
    @test pl.height == 12
    @test maxload(p) == 12
    @test first(fragmentation(p, pl)) == 1.0
end

"""No two items that are ever simultaneously live may share a byte."""
function valid(p::Problem, pl::Placement)
    for a in p.items, b in p.items
        a.id < b.id || continue
        Mantle.conflicts(a, b) || continue
        oa, ob = pl.offsets[a.id], pl.offsets[b.id]
        oa < ob + b.size && ob < oa + a.size && return false
    end
    true
end

HAVE_BENCH && @testset "placement is valid on every benchmark" begin
    for f in readdir(joinpath(BENCH, "challenging"); join = true)
        p = readproblem(f)
        for strategy in (LowestFit(), BestFit())
            pl = place(p, strategy)
            @test valid(p, pl)
            @test pl.height >= maxload(p)
            @test all(i -> pl.offsets[i.id] % i.alignment == 0, p.items)
        end
    end
end

"""minimalloc names each instance `<letter>.<capacity>.csv` — the height it is
   known to be solvable at, which is the only external number in the corpus."""
capacity(f) = parse(Int, split(basename(f), ".")[2])

HAVE_BENCH && @testset "the gap to minimalloc's capacity does not grow" begin
    # `valid` and `height >= maxload` say the packing is legal and not below the
    # lower bound. Neither says anything about how *good* it is, so packing could
    # get arbitrarily worse and every placement test would still pass.
    #
    # minimalloc solves all twelve of these at 1048576 with an exact search; a
    # greedy first-fit does not, and is not meant to. Measured, the overshoot is
    # 1.23x (D) to 1.41x (I). Pinned a little above that: this is a ratchet, so a
    # change that packs worse fails here, and one that packs better fails too and
    # gets the bound lowered on purpose rather than by accident.
    worst = 0.0
    for f in readdir(joinpath(BENCH, "challenging"); join = true)
        p, cap = readproblem(f), capacity(f)
        for strategy in (LowestFit(), BestFit())
            worst = max(worst, place(p, strategy).height / cap)
        end
    end
    @test worst <= 1.45
    @test worst > 1.0        # if this ever fails we are matching an exact solver
end

HAVE_BENCH && @testset "lowest fit is not worse than best fit" begin
    ratios = map(readdir(joinpath(BENCH, "challenging"); join = true)) do f
        p = readproblem(f)
        (place(p, LowestFit()).height / maxload(p),
         place(p, BestFit()).height / maxload(p))
    end
    mean(xs) = sum(xs) / length(xs)
    lowest, best = mean(first.(ratios)), mean(last.(ratios))
    @test lowest <= best
    @test lowest < 1.36            # pins the measured 1.3426
    @test count(r -> r[1] < r[2], ratios) > count(r -> r[2] < r[1], ratios)
end

@testset "pinned items keep their offset" begin
    p = Problem([Item("a", Span(0, 10), 4; offset = 16),
                 Item("b", Span(0, 10), 4),
                 Item("c", Span(0, 10), 4)], 64)
    pl = place(p)
    @test pl.offsets["a"] == 16
    @test valid(p, pl)
end

@testset "alignment is honoured" begin
    p = Problem([Item("a", Span(0, 10), 3),
                 Item("b", Span(0, 10), 3; alignment = 256)], 1024)
    pl = place(p)
    @test pl.offsets["b"] % 256 == 0
    @test valid(p, pl)
end

# Two items whose windows are disjoint can interlock: MiniMalloc packs the Tetris
# case into 3 units where a size-only placer needs 4 (minimalloc_test.cc:91-99).
# Gaps currently narrow the lower bound but not the placement, so we take 4.
# `conflicts` compares only the time segments of two items and ignores the offset
# window a `Gap` carries, so two items that could interleave within each other's
# bytes are forced disjoint. Reaching 3 means testing candidate offsets against
# the window — the collision is a function of both offsets, not a static property
# of the pair, so `blocked` would become forbidden *offset* intervals rather than
# occupied byte ranges, and both strategies would move with it.
#
# Left alone on purpose. Nothing generates gaps: the Place phase builds its items
# as `Item(id, span, size; alignment)` and never passes any, and no benchmark CSV
# has a gaps column — the whole corpus is `id,lower,upper,size`. So this would be
# a rewrite of a placer the benchmarks do exercise, to improve one they do not.
@testset "gaps do not yet tighten placement" begin
    p = Problem([Item("a", Span(0, 10), 2; gaps = [Gap(Span(0, 5), OffsetWindow(0, 1))]),
                 Item("b", Span(0, 10), 2; gaps = [Gap(Span(5, 10), OffsetWindow(1, 2))])], 16)
    @test place(p).height == 4
    @test maxload(p) == 3
end

end

include(joinpath(@__DIR__, "test_inorder_host.jl"))

@testset "a load op says whether the target's contents survive" begin
    # Three answers, not two. `Discard` exists because it is the only route to
    # LOAD_OP_DONT_CARE, and because `discards` is what lets the barrier into
    # the attachment come from UNDEFINED and drop the read access bit.
    @test !Mantle.discards(Mantle.Keep)
    @test Mantle.discards(Mantle.Discard)
    @test Mantle.discards(Mantle.Clear((0f0, 0f0, 0f0, 1f0)))

    # ...which is exactly the parameter of the usage a render pass declares.
    @test Mantle.discards(ColorAttachment{true})
    @test !Mantle.discards(ColorAttachment{false})
    @test !Mantle.reads(ColorAttachment{true})     # nothing is loaded, so nothing is read
    @test Mantle.reads(ColorAttachment{false})
end

# CPU-only, so they go first and fail fast.
#
# Outside the driver gate on purpose: that they need no GPU is the assertion.
include(joinpath(@__DIR__, "test_pool.jl"))
include(joinpath(@__DIR__, "test_memory_extents.jl"))
# `DebugConfig`'s rules: core's, and a device is not needed to hold them.
include(joinpath(@__DIR__, "test_debug_config.jl"))
include(joinpath(@__DIR__, "test_basealignment.jl"))
# Also outside the driver gate, and for a stronger reason than "needs no GPU":
# it reads the extension SOURCE, so it checks the Metal extension's import list
# on a Linux box and the Vulkan one on a Mac. Gating it on a loaded backend
# would confine each half to the machine that cannot be the one to catch it.
# Also needs no GPU: the stages a pipeline is made of, the interfaces between
# them, and the names a shader body reaches the mesh stage through. The emitter
# arithmetic those names lower to is tested in KernelInterface, over its host
# output object.
include(joinpath(@__DIR__, "test_pipeline_stages.jl"))
include(joinpath(@__DIR__, "test_raytracing_geometry.jl"))
include(joinpath(@__DIR__, "test_device_registry.jl"))
include(joinpath(@__DIR__, "test_precompile_statements.jl"))
include(joinpath(@__DIR__, "test_storebits.jl"))
include(joinpath(@__DIR__, "test_collection_policy.jl"))
include(joinpath(@__DIR__, "test_compilation_cache.jl"))
include(joinpath(@__DIR__, "test_video_bitstream.jl"))
# Also needs no GPU, and that is the point of the design rather than a happy
# accident: everything the geometry-to-mesh lowering does except read one builtin
# is portable code over an output object, so `runprimitive` plus
# `Shaders.HostMeshOutput` runs what a mesh stage runs and shows the
# vertices, indices and per-primitive values a frame can only imply.
include(joinpath(@__DIR__, "test_lowering.jl"))
# Whether a ray query through an accel is a call already; no device needed.

# The isubd example's pass A (adaptive refinement) against a CPU reference written
# independently of it (`test/fixtures/isubd/reference.jl`, vendored from
# koehlerson/mantle_mwe), key sets compared as EXACT integers. Unguarded and not
# under `vulkan/`: it asks `Mantle.defaultbackend()`, so it runs everywhere.
include(joinpath(@__DIR__, "test_isubd_mesh.jl"))
# A MeshPipeline drawn through the GRAPH, and `discard()` declared where both
# backends can reach it. Unguarded for the same reason as the file above: each
# gates itself on the capability, so the same assertions run on every backend
# that has it. Both were found by RayMakie's RASTER mode on a Mac.
include(joinpath(@__DIR__, "test_discard.jl"))
include(joinpath(@__DIR__, "test_headless_rebindable_draw.jl"))
# A shader drawn after a method it inlines was redefined (Revise).
include(joinpath(@__DIR__, "test_shader_redefinition.jl"))
# A texture from device data, and one updated in place. Found by RayMakie's
# `test_device_arrays.jl`: an `image!` of a device array drew nothing on Metal.
include(joinpath(@__DIR__, "test_texture_upload.jl"))
# More stage arguments than Metal's 31-entry buffer table; RayMakie's mesh
# shader has 51.
include(joinpath(@__DIR__, "test_many_stage_args.jl"))
# Mapping such an argument tuple allocates nothing, at any length.
include(joinpath(@__DIR__, "test_argmap.jl"))
# A varying spelled `NTuple{N,Float32}`, which Metal takes and Lava had no
# method for.
include(joinpath(@__DIR__, "test_tuple_varyings.jl"))
include(joinpath(@__DIR__, "test_integer_attachments.jl"))
# A fragment's own depth (`(color = …, depth = z)`), which later draws are tested
# against: RayMakie's composite blit writes the traced picture's depth this way.
include(joinpath(@__DIR__, "test_fragment_depth.jl"))
include(joinpath(@__DIR__, "test_core_names_no_backend.jl"))
# The guards for the plan's first rule, core decides and device types implement
# verbs (`docs/recording-plan.md`, Rules). Mostly `@test_broken`: they are
# written before the refactor deletes anything, so each one fails today and
# turns into an "Unexpectedly Pass" the moment its phase lands.
include(joinpath(@__DIR__, "test_mantle_owns_it.jl"))

include(joinpath(@__DIR__, "test_contact_record.jl"))
include(joinpath(@__DIR__, "test_convex_shape.jl"))
include(joinpath(@__DIR__, "test_gjk.jl"))
include(joinpath(@__DIR__, "test_epa.jl"))
include(joinpath(@__DIR__, "test_backend_vocabulary.jl"))

include(joinpath(@__DIR__, "test_geometry_types.jl"))
include(joinpath(@__DIR__, "test_hold_lifetime.jl"))
include(joinpath(@__DIR__, "test_no_ambient_allocation.jl"))

include(joinpath(@__DIR__, "test_submit_channel.jl"))
include(joinpath(@__DIR__, "test_catch_returns_no_sentinel.jl"))
include(joinpath(@__DIR__, "foreachbackend.jl"))

# Everything below runs once per backend
# `Mantle.eachbackend()` reports, which on a machine with no Vulkan driver is
# the whole point: these files check PORTABLE behaviour, and gating them on one
# driver is how they came to hardcode `VulkanAPI()` 57 times between them.
# Needs a GPU but no display — every graph in it is headless, which is also the
# only kind `bake!` takes — so it runs before the window tests rather than inside
# their DISPLAY guard.
#
# It used to have to come first among the files that build a plan, because it
# counted every tenant of the device's arena; files added above it broke it. It
# now counts its own tenants and compares against what the arena already held.
# Early is still better: an arena some earlier file grew past its plans leaves
# the remap half of its first testset unexercised (it says so).
foreachbackend(joinpath(@__DIR__, "test_arena_recording.jl"))
# What every declaration is derived from. Before the files that build plans,
# because a wrong answer there is a wrong barrier in every one of them, and this
# is the file that says what right looks like. Split in two: the type questions
# need no device, and the walk needs the interpreter a backend compiles with.
include(joinpath(@__DIR__, "test_access.jl"))
foreachbackend(joinpath(@__DIR__, "test_compile_golden.jl"))
foreachbackend(joinpath(@__DIR__, "test_recorded_buffer_sync.jl"))
# Same shape: headless, GPU-only. A `DeviceRange` is the one ndrange whose value
# never reaches the host, so the Host backend cannot pin the half that matters.
foreachbackend(joinpath(@__DIR__, "test_devicerange.jl"))
foreachbackend(joinpath(@__DIR__, "test_run_ordering.jl"))
# A dispatch's kernel is a plain Julia function, and one core predicate decides
# whether it is that or a `@kernel` constructor. Per-backend because the decision
# was being made three times and the three did not agree.
foreachbackend(joinpath(@__DIR__, "test_declared_kernel.jl"))
foreachbackend(joinpath(@__DIR__, "test_kernel_preparation.jl"))
# A plain kernel guards its own tail; eight lost the guard with `@kernel` and
# wrote past their outputs. Every backend's launch pads to whole workgroups.
foreachbackend(joinpath(@__DIR__, "test_kernel_tails.jl"))
# Shaders' bounds-checked loads and stores on every backend's lowering.
foreachbackend(joinpath(@__DIR__, "test_bounded_memory.jl"))
# A run-time index into a tuple of device arrays, `ml[l][T]` as in BiotSavartBCs'
# FMM kernel: the stack copy of the tuple is stepped in bytes.
foreachbackend(joinpath(@__DIR__, "test_dynamic_tuple_getindex.jl"))
# And a library call declared as a pass member: `mul!` with no ndrange. The two
# GPU backends answer `runscalls` differently and the file asserts both sides.
foreachbackend(joinpath(@__DIR__, "test_declared_call.jl"))
# How each argument of a dispatch reaches the kernel: which take a slot, which
# bind an allocation, which the compiled kernel has no parameter for at all. One
# rule in core, checked against GPUCompiler's own: two rules in two backends is
# only ever one of them in a build.
foreachbackend(joinpath(@__DIR__, "test_argument_packing.jl"))

# ── device tests from test/vulkan and test/metal, now on every backend ──

foreachbackend(joinpath(@__DIR__, "test_broadcast_paths.jl"))
foreachbackend(joinpath(@__DIR__, "test_diagonal_mul.jl"))
foreachbackend(joinpath(@__DIR__, "test_mul_nonnumeric_eltype.jl"))
foreachbackend(joinpath(@__DIR__, "test_norm_overflow.jl"))
foreachbackend(joinpath(@__DIR__, "test_permutedims.jl"))
foreachbackend(joinpath(@__DIR__, "test_mapreduce_transposed.jl"))
foreachbackend(joinpath(@__DIR__, "test_basealignment_device.jl"))
foreachbackend(joinpath(@__DIR__, "test_buffer_alias.jl"))
foreachbackend(joinpath(@__DIR__, "test_buffer_resize_length.jl"))
foreachbackend(joinpath(@__DIR__, "test_download_readback.jl"))
foreachbackend(joinpath(@__DIR__, "test_narrow_phase_contacts.jl"))
foreachbackend(joinpath(@__DIR__, "test_narrow_phase_kernel.jl"))
# Forgetting `free!` is not a leak: every persistent resource and
# every plan carries a finalizer, and the release happens on the
# owning thread at the next `reclaim!`.
foreachbackend(joinpath(@__DIR__, "test_dropped_resources.jl"))
# A device's life and its queues, on every backend (DECISIONS.md 5 and 6): how
# many submissions a call makes, what `error()` in a kernel means, the pool's own
# trim policy, and a refused allocation that is `nothing`.
foreachbackend(joinpath(@__DIR__, "test_readback.jl"))
foreachbackend(joinpath(@__DIR__, "test_kernel_error.jl"))
foreachbackend(joinpath(@__DIR__, "test_pool_trim_policy.jl"))
foreachbackend(joinpath(@__DIR__, "test_tolerated_alloc_failure.jl"))
# …and the parts that change the process, each in a process of its own: a device
# reset, the exit hook, and validation, which Metal decides when a process starts.
foreachbackend(joinpath(@__DIR__, "test_device_reset_finalizer.jl"))
foreachbackend(joinpath(@__DIR__, "test_readback_layout.jl"))
foreachbackend(joinpath(@__DIR__, "test_kernel_cache_reset.jl"))
foreachbackend(joinpath(@__DIR__, "test_twodevice_shutdown.jl"))
foreachbackend(joinpath(@__DIR__, "test_arena_memory_device_address.jl"))
# An eager launch over a `DeviceRange` is ordered after what wrote its count.
foreachbackend(joinpath(@__DIR__, "test_indirect_prepare_ordering.jl"))

# Recording a plan that has already run: the recording is one
# command buffer and belongs to no argument slot.
foreachbackend(joinpath(@__DIR__, "test_record_after_run.jl"))
foreachbackend(joinpath(@__DIR__, "test_record_does_not_execute.jl"))
# Which plans can be recorded at all, and that a render pass and both
# `Update` routes come out the same either way.
foreachbackend(joinpath(@__DIR__, "test_recordable_plans.jl"))
# A recorded plan survives its storage moving: a resized buffer and
# a grown buffers arena are patched, a grown images arena re-records.
foreachbackend(joinpath(@__DIR__, "test_recorded_move_patch.jl"))
# What a recording has to survive between the run that wrote it and
# the runs that submit it: a collection, ad hoc work on the same
# queue, and input rewritten in place.
foreachbackend(joinpath(@__DIR__, "test_recording_lifecycle.jl"))
# The point of all of the above: `run!` of a recorded plan, with
# nothing pending, allocates zero bytes.
foreachbackend(joinpath(@__DIR__, "test_gemm_workspaces.jl"))
# And where a `DeviceRange`'s workgroup counts live: in the plan, laid out at
# compile beside its arguments, rather than in a slab ring the queue rewinds.
# The path is spelled out because `VULKAN_TESTS` is not bound until further down.
foreachbackend(joinpath(@__DIR__, "test_plan_indirect_ownership.jl"))
foreachbackend(joinpath(@__DIR__, "test_device_selection.jl"))
foreachbackend(joinpath(@__DIR__, "test_fastdiv.jl"))
foreachbackend(joinpath(@__DIR__, "test_fft.jl"))
foreachbackend(joinpath(@__DIR__, "test_gemv.jl"))
foreachbackend(joinpath(@__DIR__, "test_gemv_splitk.jl"))
foreachbackend(joinpath(@__DIR__, "test_launch_plan_key.jl"))
foreachbackend(joinpath(@__DIR__, "test_workgroup_sort.jl"))
foreachbackend(joinpath(@__DIR__, "test_select_width_mismatch.jl"))
foreachbackend(joinpath(@__DIR__, "test_shared_memory_stress.jl"))
foreachbackend(joinpath(@__DIR__, "test_struct_alignment_systematic.jl"))
foreachbackend(joinpath(@__DIR__, "test_struct_copy_alignment.jl"))
foreachbackend(joinpath(@__DIR__, "test_typepun_trunc_bitcast.jl"))
foreachbackend(joinpath(@__DIR__, "test_multiindex_getindex.jl"))
foreachbackend(joinpath(@__DIR__, "test_double_indirect.jl"))
foreachbackend(joinpath(@__DIR__, "test_const_table_index.jl"))
foreachbackend(joinpath(@__DIR__, "test_gemm_fp16_accum.jl"))
foreachbackend(joinpath(@__DIR__, "test_negative_offset_loads.jl"))
foreachbackend(joinpath(@__DIR__, "test_bar_memcpy_sync.jl"))

foreachbackend(joinpath(@__DIR__, "test_coopmat_gemm_subgroup.jl"))
foreachbackend(joinpath(@__DIR__, "test_coopmat_shape.jl"))
foreachbackend(joinpath(@__DIR__, "test_coopmat_vector_shared.jl"))
foreachbackend(joinpath(@__DIR__, "test_tensor_view_phi.jl"))

foreachbackend(joinpath(@__DIR__, "test_aabb_blas_overlap.jl"))
foreachbackend(joinpath(@__DIR__, "test_aabb_blas_device.jl"))
foreachbackend(joinpath(@__DIR__, "test_blas_offset_inputs.jl"))
foreachbackend(joinpath(@__DIR__, "test_atomics_and_dispatch.jl"))
foreachbackend(joinpath(@__DIR__, "test_float_conversion_exact.jl"))
foreachbackend(joinpath(@__DIR__, "test_bit_intrinsics.jl"))
foreachbackend(joinpath(@__DIR__, "test_odd_integers.jl"))
foreachbackend(joinpath(@__DIR__, "test_punned_store_into_array.jl"))
foreachbackend(joinpath(@__DIR__, "test_integer_division.jl"))
foreachbackend(joinpath(@__DIR__, "test_int32_cartesian_miscompile.jl"))
foreachbackend(joinpath(@__DIR__, "test_logical_pointer_bitcast.jl"))
foreachbackend(joinpath(@__DIR__, "test_loop_unswitch_miscompile.jl"))
foreachbackend(joinpath(@__DIR__, "test_psb_chain_fold.jl"))
foreachbackend(joinpath(@__DIR__, "test_branch_between_views.jl"))
foreachbackend(joinpath(@__DIR__, "test_smatrix_in_kernel.jl"))
foreachbackend(joinpath(@__DIR__, "test_spirv_pattern_correctness.jl"))
foreachbackend(joinpath(@__DIR__, "test_struct_broadcast.jl"))
foreachbackend(joinpath(@__DIR__, "test_vector_pointer_access.jl"))
foreachbackend(joinpath(@__DIR__, "test_element_rebuild_store.jl"))
foreachbackend(joinpath(@__DIR__, "test_lane_reductions.jl"))
foreachbackend(joinpath(@__DIR__, "test_native_integer_widths.jl"))
foreachbackend(joinpath(@__DIR__, "test_constant_pointer_icmp.jl"))

foreachbackend(joinpath(@__DIR__, "test_trace_closest_hit.jl"))
foreachbackend(joinpath(@__DIR__, "test_math_intrinsics.jl"))
foreachbackend(joinpath(@__DIR__, "test_workgroup_struct_accesschain.jl"))
foreachbackend(joinpath(@__DIR__, "test_kernel_print.jl"))
foreachbackend(joinpath(@__DIR__, "test_array_capability_queries.jl"))

foreachbackend(joinpath(@__DIR__, "test_holdleaves_stops_at_tlas.jl"))
foreachbackend(joinpath(@__DIR__, "test_tlas_mutation.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_batch_delete.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_batch_triangles.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_device.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_mesh_update.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_nonblocking_sync.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_stress.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_uaf_safety.jl"))
# Instances a kernel writes (`Raycore.instance_buffer`, `Raycore.refit!`), per-ray
# cull masks, and BLAS refit: the portable API that replaced Vulkan's instance
# records and hardcoded 0xFF masks.
foreachbackend(joinpath(@__DIR__, "test_hwtlas_instance_buffer.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_push_instances.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_refit.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_sync_batch.jl"))
foreachbackend(joinpath(@__DIR__, "test_hwtlas_refit_stress.jl"))
# The software structure, `Raycore.TLAS`, returns the hit the hardware one does:
# the same scene traced through both, before and after a kernel-written refit.
foreachbackend(joinpath(@__DIR__, "test_tlas_same_hit.jl"))
# ...and the same recorded hits through see-through instances (`transparent_hits`).
foreachbackend(joinpath(@__DIR__, "test_transparent_hits.jl"))
foreachbackend(joinpath(@__DIR__, "test_instance_writer_kernel.jl"))
foreachbackend(joinpath(@__DIR__, "test_instance_masks.jl"))
foreachbackend(joinpath(@__DIR__, "test_blas_refit.jl"))
foreachbackend(joinpath(@__DIR__, "test_indexbuffer.jl"))

foreachbackend(joinpath(@__DIR__, "test_workgroup_limit.jl"))
foreachbackend(joinpath(@__DIR__, "test_default_workgroup.jl"))
foreachbackend(joinpath(@__DIR__, "test_shared_index_division.jl"))
foreachbackend(joinpath(@__DIR__, "test_shared_vector_access.jl"))
foreachbackend(joinpath(@__DIR__, "test_subgroup_shuffle.jl"))
foreachbackend(joinpath(@__DIR__, "test_static_workgroup.jl"))

foreachbackend(joinpath(@__DIR__, "test_kernelinterface.jl"))

foreachbackend(joinpath(@__DIR__, "test_alloc_budget.jl"))
foreachbackend(joinpath(@__DIR__, "test_argument_memory_isolation.jl"))
foreachbackend(joinpath(@__DIR__, "test_caching_and_allocations.jl"))
foreachbackend(joinpath(@__DIR__, "test_copyto_dropped_source.jl"))
foreachbackend(joinpath(@__DIR__, "test_free_during_recording.jl"))
foreachbackend(joinpath(@__DIR__, "test_gpu_memory_safety.jl"))
foreachbackend(joinpath(@__DIR__, "test_kernel_cache.jl"))
foreachbackend(joinpath(@__DIR__, "test_multitypeset_surgical.jl"))
# Recording a plan big enough to allocate while it is being written.
foreachbackend(joinpath(@__DIR__, "test_no_pool_trim_while_recorded.jl"))
# The other end of the same allocator: what happens when the
# device says no. Only reachable by asking for more VRAM than
# exists, so nothing else covers it.
foreachbackend(joinpath(@__DIR__, "test_pool_alloc_oom.jl"))
foreachbackend(joinpath(@__DIR__, "test_pool_trim.jl"))
foreachbackend(joinpath(@__DIR__, "test_rapid_alloc_free.jl"))
foreachbackend(joinpath(@__DIR__, "test_backend_context.jl"))
foreachbackend(joinpath(@__DIR__, "test_backend_equality.jl"))
foreachbackend(joinpath(@__DIR__, "test_batch_queue_lifetime.jl"))
foreachbackend(joinpath(@__DIR__, "test_device_caps.jl"))
foreachbackend(joinpath(@__DIR__, "test_workgroup_memory_limit.jl"))
foreachbackend(joinpath(@__DIR__, "test_native_rocm_matrix.jl"))
foreachbackend(joinpath(@__DIR__, "test_native_cuda_device.jl"))
foreachbackend(joinpath(@__DIR__, "test_device_identity.jl"))
foreachbackend(joinpath(@__DIR__, "test_discarded_iteration_prepare.jl"))
foreachbackend(joinpath(@__DIR__, "test_partitioned_recording.jl"))
foreachbackend(joinpath(@__DIR__, "test_phase3_lifecycle.jl"))
foreachbackend(joinpath(@__DIR__, "test_recorded_run_semantics.jl"))
foreachbackend(joinpath(@__DIR__, "test_pending_stores.jl"))
foreachbackend(joinpath(@__DIR__, "test_repeat.jl"))
foreachbackend(joinpath(@__DIR__, "test_gated_loop_batches.jl"))
foreachbackend(joinpath(@__DIR__, "test_nested_repeat.jl"))
foreachbackend(joinpath(@__DIR__, "test_repeat_inner_3d.jl"))
foreachbackend(joinpath(@__DIR__, "test_waitidle_submits.jl"))
foreachbackend(joinpath(@__DIR__, "test_graphics_pipeline.jl"))
foreachbackend(joinpath(@__DIR__, "test_video_decode.jl"))

foreachbackend(joinpath(@__DIR__, "test_access_kernels.jl"))
foreachbackend(joinpath(@__DIR__, "test_readonly_args.jl"))
# What the access walk says a dispatch only reads compiles as read-only memory, at the walked types.
foreachbackend(joinpath(@__DIR__, "test_device_array_wrappers.jl"))
foreachbackend(joinpath(@__DIR__, "test_two_devices.jl"))
foreachbackend(joinpath(@__DIR__, "test_mapreduce_struct_eltypes.jl"))
foreachbackend(joinpath(@__DIR__, "test_uploads_back_to_back.jl"))
foreachbackend(joinpath(@__DIR__, "test_mesh_geometry_draw.jl"))
foreachbackend(joinpath(@__DIR__, "test_mesh_pipeline_graph.jl"))
foreachbackend(joinpath(@__DIR__, "test_software_mesh.jl"))
foreachbackend(joinpath(@__DIR__, "test_texture_sampling.jl"))
foreachbackend(joinpath(@__DIR__, "test_render_graph.jl"))
foreachbackend(joinpath(@__DIR__, "test_trace_hwtlas.jl"))
foreachbackend(joinpath(@__DIR__, "test_trace_hit_record.jl"))
foreachbackend(joinpath(@__DIR__, "test_trace_procedural.jl"))
foreachbackend(joinpath(@__DIR__, "test_recorded_plan_runs.jl"))
foreachbackend(joinpath(@__DIR__, "test_hostwait.jl"))
foreachbackend(joinpath(@__DIR__, "test_pool_on_device.jl"))
foreachbackend(joinpath(@__DIR__, "test_stored_device_array.jl"))
foreachbackend(joinpath(@__DIR__, "test_wrapped_array_args.jl"))
foreachbackend(joinpath(@__DIR__, "test_live_buffers.jl"))

# ── the window tests, in their own process, on a clock ────────────────────────
#
# `test_window.jl` can BLOCK, and its own header says so and says to run it alone
# with a timeout. It was `include`d here anyway, which is the worst of the two:
# measured 2026-08-30, a full run reached it, sat in `glfwCreateWindow` at 100 %
# CPU and never came back — and because it produces no output before the hang and
# everything before it is buffered, the run looks idle rather than stuck. That
# cost an hour and a half before anyone looked at a stack.
#
# The hang is not Mantle's: on this XWayland session a VISIBLE GLFW window never
# receives its `VisibilityNotify`, so `_glfwCreateWindowX11` spins forever.
# Hidden windows take 0.07 s. GLMakie's precompile workload dies the same way.
#
# A subprocess with a deadline turns that into a reported failure, which is what
# the file is worth: skipping it is how it rotted through the runtime move
# unnoticed, and blocking on it is how the rest of the suite stops existing.
# Once per backend, like the portable files above — a window, a surface, a
# resize and a presentation are the same question on every backend, and this
# file asked it on Vulkan alone for 2,021 lines.
# BOTH window files go in a child with a deadline, and the portable one is here
# rather than in `foreachbackend` above for the reason the note gives: it opens
# a window, so it can block, and a file that can block must not run in this
# process. It did, and the whole suite stopped at it — 100 % of one core inside
# `_glfwCreateWindowX11`, uninterruptible (a SIGINT cannot land inside a C call),
# with everything before it still in the stdout buffer. One child per FILE, so a
# hang in one does not hide what the other would have said.
# `MANTLE_TEST_WINDOWS=0` skips them on a machine someone is working at, where a
# window opening mid-work is the interruption; run them where windows may appear.
if get(ENV, "MANTLE_TEST_WINDOWS", "1") == "0"
    @info "window tests skipped (MANTLE_TEST_WINDOWS=0)"
else
@testset "windows (separate process): $(nameof(typeof(WINDOW_BE)))" for WINDOW_BE in Mantle.eachbackend()
    # Both files on every backend, each in a child of its own with a deadline, so a
    # hang in the long one does not hide the short one's results.
    for wf in ("test_window_portable.jl", "test_window.jl")
        log = joinpath(mktempdir(), "window.log")
        # The child picks the backend by NAME and re-derives the object, because a
        # backend object does not survive being interpolated into a command line.
        #
        # `repr` of a STRING, not of the Symbol `nameof` answers: the child
        # compares `string(nameof(typeof(b)))` against this, and a `String` is
        # never `==` a `Symbol` — the comparison read false for every backend
        # and the child died on an empty `only`.
        bename = string(nameof(typeof(WINDOW_BE)))
        child = """$TEST_LAVAPIPE && include($(repr(joinpath(@__DIR__, "select_lavapipe.jl"))))
            using Mantle, Test
            found = [b for b in Mantle.eachbackend() if string(nameof(typeof(b))) == $(repr(bename))]
            isempty(found) && error("child: no backend named $bename here; loaded: " *
                                    string(collect(Mantle.eachbackend())))
            @eval Main MANTLE_TEST_BACKEND = \$(only(found))
            include($(repr(joinpath(@__DIR__, "test_inventory.jl"))))
            @testset $(repr(wf)) begin
                include($(repr(joinpath(@__DIR__, wf))))
                save_test_inventory(; check_unrecorded = $(TEST_LAVAPIPE || TEST_METAL))
            end"""
        cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $child`
        # `append`: both streams name one file, and opened twice without it each
        # writes from offset 0 over the other, so the log read on failure was garbled.
        proc = run(pipeline(cmd; stdout = log, stderr = log, append = true); wait = false)
        deadline = time() + 600
        while process_running(proc) && time() < deadline
            sleep(1)
        end
        blocked = process_running(proc)
        blocked && kill(proc, Base.SIGKILL)
        wait(proc)
        blocked && @warn """$wf did not finish in 600 s — almost certainly \
                            blocked creating a visible window. This is a display-stack \
                            problem, not a Mantle one; see the note above."""
        # Not `success(...)`: a failure has to say what failed, and the child's
        # output is the only place that is written down.
        ok = !blocked && success(proc)
        ok || println(read(log, String))
        @test ok
    end
end
end

# The WebGPU device runs in a hidden Electron window, in a child with a deadline
# for the same reason as the windows above: a page that never answers blocks.
# It needs a display on Linux. The Lavapipe run has no GPU, so Chromium uses its
# software adapter there.
webgpu_electron = !(Sys.islinux() && !haskey(ENV, "DISPLAY") && !haskey(ENV, "WAYLAND_DISPLAY"))
test_capability("WebGPU (separate process)", webgpu_electron, "WebGPU in an Electron window") do
    log = joinpath(mktempdir(), "webgpu.log")
    child = """using Test
        @testset "test_webgpu.jl" begin
            include($(repr(joinpath(@__DIR__, "test_webgpu.jl"))))
        end"""
    adapter = TEST_LAVAPIPE ? ["--swiftshader"] : String[]
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) -e $child -- $adapter`
    proc = run(pipeline(cmd; stdout = log, stderr = log, append = true); wait = false)
    deadline = time() + 900
    while process_running(proc) && time() < deadline
        sleep(1)
    end
    blocked = process_running(proc)
    blocked && kill(proc, Base.SIGKILL)
    wait(proc)
    ok = !blocked && success(proc)
    ok || println(read(log, String))
    @test ok
end

save_test_inventory("suite"; check_unrecorded = TEST_LAVAPIPE || TEST_METAL)
end  # @testset "Mantle.jl"
