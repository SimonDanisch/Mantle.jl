# A compiler scheduling boundary, not a memory fence or execution barrier.
# Mask zero prevents instruction classes from crossing this point during native
# machine scheduling. Keeping LLVM operand loads on the intended side is also
# covered by full-kernel codegen contracts before enabling a bounded recipe.
@device_override @inline function Shaders.compiler_phase_boundary()
    Base.llvmcall((raw"""
        declare void @llvm.amdgcn.sched.barrier(i32 immarg)
        define void @entry() alwaysinline {
            call void @llvm.amdgcn.sched.barrier(i32 0)
            ret void
        }
        """, "entry"), Cvoid, Tuple{})
    nothing
end
