# Native backend diagnostics, outside the Mantle API test suite. Include this
# file explicitly to inspect driver-specific behavior on the default device.
using Test, Mantle
const TEST_ROOT = dirname(@__DIR__)
include(joinpath(TEST_ROOT, "foreachbackend.jl"))

@testset "native diagnostics" begin
    if availablebackends() == [:vulkan]
        dev = Mantle.Device()
        include(joinpath(TEST_ROOT, "test_array_algorithm_portability.jl"))
        include(joinpath(TEST_ROOT, "test_lava_import_completeness.jl"))
        include(joinpath(TEST_ROOT, "test_no_stale_exports.jl"))
        include(joinpath(TEST_ROOT, "vulkan", "test_sync_lowering.jl"))
        include(joinpath(TEST_ROOT, "vulkan", "test_inline_argument_extent.jl"))
        include(joinpath(TEST_ROOT, "vulkan", "test_buffer_barrier_policy.jl"))
        include(joinpath(TEST_ROOT, "vulkan", "test_collection_policy.jl"))
        check_pressure_collection(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_cache_invalidation.jl"))
        check_cache_invalidation(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_pipeline_publication.jl"))
        check_pipeline_publication(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_draw_argument_lifetime.jl"))
        check_draw_argument_lifetime(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_host_upload.jl"))
        check_host_upload(dev)
        check_bounded_staging(dev)
        check_extent_refusal(dev)
        check_copy_bounds(dev)
        check_append_view(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_gemm_workspace.jl"))
        check_workspace_retirement(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_flush_report.jl"))
        check_flush_report(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_pipeline_creation.jl"))
        check_pipeline_creation(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_recording_trim.jl"))
        check_recording_trim(dev)
        check_store_submission(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_external_image.jl"))
        check_external_image(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_channel_waits.jl"))
        check_channel_waits(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_video_sessions.jl"))
        check_video_sessions(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_launch_size_kernels.jl"))
        check_launch_size_kernels(dev)
        include(joinpath(TEST_ROOT, "vulkan", "test_compile_kernels_at_once.jl"))
        check_compile_kernels_at_once(dev)
        for file in ("test_readonly_args.jl", "test_pipeline_cache_merge.jl",
                     "test_pipeline_resource_summary.jl", "test_resource_walk_device.jl",
                     "test_workgroup_zero_init.jl")
            foreachbackend(joinpath(TEST_ROOT, "vulkan", file))
        end
    elseif availablebackends() == [:metal]
        for file in ("test_kernelinterface_metal.jl", "test_array_uploads_metal.jl",
                     "test_hwtlas_memory_metal.jl", "test_mtl4_hostwait.jl",
                     "test_recorded_profile.jl", "test_recorded_inlines.jl",
                     "test_graphics_metal.jl", "test_indirect_metal.jl",
                     "test_mtl4_metal.jl", "test_linalg_metal.jl", "test_residency_metal.jl",
                     "test_recording_memory_metal.jl")
            @testset "$file" begin
                include(joinpath(TEST_ROOT, "metal", file))
            end
        end
    else
        error("Native diagnostics require a single Vulkan or Metal backend")
    end
    # Exercise native tensor instructions on devices that advertise them.
    for file in ("test_tensor_load.jl", "test_tensor_clampvalue.jl", "test_tensor_gemm.jl",
                 "test_tensor_clamp.jl", "test_tensor_store.jl", "test_coopmat_flexible_dims.jl",
                 "test_coopmat_perelement.jl", "test_coopmat_reduce.jl",
                 "test_coopmat_shared.jl", "test_coopmat_epilogue.jl",
                 "test_gemm_batched.jl", "test_gemm_tensile.jl", "test_coopmat_components.jl",
                 "test_coopmat_add.jl", "test_coopmat_phi_cycle.jl",
                 "test_subgroup_size_pinning.jl", "test_workgroup_scope.jl",
                 "test_gemm_cm2.jl")
        foreachbackend(joinpath(TEST_ROOT, file))
    end
    withenv("MANTLE_TEST_NATIVE_DIAGNOSTICS" => "true") do
        for file in ("test_gpuarrays.jl", "test_submission_count.jl", "test_dispatch_allocation.jl",
                     "test_run_allocates_nothing.jl", "test_kernel_persistence.jl",
                     "test_kernel_cache.jl", "test_gemm_workspaces.jl",
                     "test_atomics_and_dispatch.jl", "test_branch_between_views.jl",
                     "test_bar_memcpy_sync.jl", "test_gemv_splitk.jl", "test_math_intrinsics.jl",
                     "test_kernel_print.jl", "test_struct_broadcast.jl",
                     "test_logical_pointer_bitcast.jl", "test_readback.jl",
                     "test_spirv_pattern_correctness.jl", "test_smatrix_in_kernel.jl",
                     "test_shared_memory_stress.jl", "test_mul_nonnumeric_eltype.jl",
                     "test_norm_overflow.jl", "test_struct_alignment_systematic.jl",
                     "test_gemm_staged_scalar.jl", "test_subgroup_shuffle.jl",
                     "test_gemm_staged.jl", "test_access_kernels.jl",
                     "test_gemv.jl", "test_hwtlas_refit_stress.jl",
                     "test_recorded_move_patch.jl",
                     "test_arena_recording.jl")
            foreachbackend(joinpath(TEST_ROOT, file))
        end
    end
end
