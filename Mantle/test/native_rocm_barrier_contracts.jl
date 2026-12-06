module NativeROCmBarrierContracts
using Test, AMDGPU, Mantle, GPUCompiler, LLVM
import KernelInterface as KI

function exchange_local(out, input, ::Val{flag}) where {flag}
    i = KI.get_local_id(Int32).x
    shared = KI.localmemory(Float32, Val((64,)))
    @inbounds shared[i] = input[i]
    if flag === :local
        KI.barrier(KI.LOCAL_MEM_FENCE)
    elseif flag === :global
        KI.barrier(KI.GLOBAL_MEM_FENCE)
    elseif flag === :mixed
        KI.barrier(KI.LOCAL_MEM_FENCE | KI.GLOBAL_MEM_FENCE)
    else
        KI.barrier()
    end
    @inbounds out[i] = shared[Int32(65) - i]
    nothing
end

function check_codegen(; output_directory=nothing)
    target = GPUCompiler.GCNCompilerTarget(; dev_isa="gfx1103", features="+wavefrontsize32,-wavefrontsize64")
    params = AMDGPU.Compiler.HIPCompilerParams(false, true, true)
    config = GPUCompiler.CompilerConfig(target, params; kernel=true, always_inline=true)
    array = AMDGPU.ROCDeviceArray{Float32,1,AMDGPU.AS.Global}
    result = Dict{Symbol,String}()
    @testset "Native local-memory barrier codegen" begin
        for flag in (:local, :global, :mixed, :default)
            tt = Tuple{array,array,Val{flag}}
            source = GPUCompiler.methodinstance(typeof(exchange_local), tt)
            job = GPUCompiler.CompilerJob(source, config)
            asm = sprint(io -> GPUCompiler.code_native(io, job))
            ir = sprint(io -> GPUCompiler.code_llvm(io, job; dump_module=true, raw=true))
            result[flag] = asm
            if output_directory !== nothing
                write(joinpath(output_directory, "barrier-$(flag).s"), asm)
                write(joinpath(output_directory, "barrier-$(flag).ll"), ir)
            end
            @test occursin("s_barrier", asm)
            @test occursin(r"ds_(read|load)", asm) && occursin(r"ds_(write|store)", asm)
            @test occursin("lgkmcnt(0)", asm)
            @test occursin("buffer_gl0_inv", asm) == (flag !== :local)
            @test occursin("amdgpu-synchronize-as", ir) == (flag === :local)
        end
    end
    result
end

# 64 lanes exchange across two wavefronts repeatedly. The second barrier prevents
# next-iteration writers from racing readers still consuming the current tile.
function exchange_repeated(out, input, scratch, ::Val{flag}) where {flag}
    i = KI.get_local_id(Int32).x
    storage = flag === :local ? KI.localmemory(Float32, Val((64,))) : scratch
    total = 0f0
    for step in Int32(1):Int32(64)
        @inbounds storage[i] = input[i] + Float32(step)
        if flag === :local
            KI.barrier(KI.LOCAL_MEM_FENCE)
        elseif flag === :global
            KI.barrier(KI.GLOBAL_MEM_FENCE)
        elseif flag === :mixed
            KI.barrier(KI.LOCAL_MEM_FENCE | KI.GLOBAL_MEM_FENCE)
        else
            KI.barrier()
        end
        @inbounds total += storage[Int32(65) - i]
        if flag === :local
            KI.barrier(KI.LOCAL_MEM_FENCE)
        elseif flag === :global
            KI.barrier(KI.GLOBAL_MEM_FENCE)
        elseif flag === :mixed
            KI.barrier(KI.LOCAL_MEM_FENCE | KI.GLOBAL_MEM_FENCE)
        else
            KI.barrier()
        end
    end
    @inbounds out[i] = total
    nothing
end

function check_runtime(d)
    host = Float32.(1:64)
    input = Mantle.devicearray(d, host)
    output = KI.allocate(d, Float32, (64,))
    scratch = KI.allocate(d, Float32, (64,))
    @testset "Native flagged workgroup memory visibility" begin
        for flag in (:local, :global, :mixed, :default)
            KI.@launch d numgroups=1 workgroupsize=64 exchange_repeated(output,input,scratch,Val(flag))
            KI.synchronize(d)
            @test Array(output) == 64f0 .* reverse(host) .+ Float32(sum(1:64))
        end
    end
end
end
