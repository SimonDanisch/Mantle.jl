# KI's flagged barrier can restrict visibility to LDS. Unflagged and global
# barriers retain AMDGPU's full workgroup memory semantics.
# LLVM treats the MMRA as an optimization hint; a backend that does not retain
# it safely falls back to synchronizing every address space.
# https://releases.llvm.org/23.1.0/docs/AMDGPUUsage.html#fence-and-address-spaces
@inline function rocm_local_barrier()
    Base.llvmcall((raw"""
        declare void @llvm.amdgcn.s.barrier() convergent
        define void @entry() alwaysinline convergent {
            fence syncscope("workgroup") seq_cst, !mmra !0
            call void @llvm.amdgcn.s.barrier()
            fence syncscope("workgroup") seq_cst, !mmra !0
            ret void
        }
        !0 = !{!"amdgpu-synchronize-as", !"local"}
        """, "entry"), Cvoid, Tuple{})
end

@device_override @inline function KI.barrier(flags::KI.MemFenceFlags)
    if flags.bits == KI.LOCAL_MEM_FENCE.bits
        rocm_local_barrier()
    else
        KI.barrier()
    end
    nothing
end
