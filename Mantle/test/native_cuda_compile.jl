# Offline NVPTX compilation only; no CUDA context or device is queried/created.
# runtests.jl runs it when CUDA is loaded.
module NativeCUDACompileTests
using Test, Mantle
import Shaders
import KernelInterface as KI

function native_cuda_matrix_probe!(C,A,B,::Val{R}) where {R}
    a = Shaders.AcceleratedMatrix{Float16,16,16,Shaders.MatrixA}(A,1,16,Val(R))
    b = Shaders.AcceleratedMatrix{Float16,16,16,Shaders.MatrixB}(B,1,16,Val(false))
    c = muladd(a,b,zero(Shaders.AcceleratedMatrix{Float32,16,16,Shaders.Accumulator}))
    out = convert(Shaders.AcceleratedMatrix{eltype(C),16,16,Shaders.Accumulator},c)
    copyto!(C,1,16,out)
    nothing
end

function native_cuda_barrier_probe!(C,::Val{LOCAL}) where {LOCAL}
    scratch = KI.localmemory(Float32,Val((32,)))
    tid = KI.get_local_id().x
    @inbounds scratch[tid] = Float32(tid)
    if LOCAL
        KI.barrier(KI.LOCAL_MEM_FENCE)
    else
        KI.barrier()
    end
    @inbounds C[tid] = scratch[33-tid]
    nothing
end

function native_cuda_unsupported_shape_probe!(C)
    c = zero(Shaders.AcceleratedMatrix{Float32,32,16,Shaders.Accumulator})
    copyto!(C,1,32,c)
    nothing
end

function native_cuda_offline_compile(f,tt; output=nothing,maxthreads=nothing)
    ext = Base.get_extension(Mantle,:MantleCUDAExt)
    cuda = ext.CUDA
    gc = Mantle.GPUCompiler
    target = gc.PTXCompilerTarget(;cap=v"8.9",ptx=v"8.0",debuginfo=false,maxthreads)
    params = cuda.CUDACompilerParams(;sm=cuda.SMVersion(v"8.9"),ptx=v"8.0")
    config = gc.CompilerConfig(target,params;kernel=true)
    source = gc.methodinstance(typeof(f),tt)
    gc.JuliaContext() do ctx
        asm,meta = gc.compile(:asm,gc.CompilerJob(source,config))
        output === nothing || write(output,asm)
        return asm
    end
end

function cpu()
    ext = Base.get_extension(Mantle,:MantleCUDAExt)
    cuda = ext.CUDA
    @testset "Native CUDA matrix offline compilation" begin
        for T in (Float32,Float16), rowmajor in (false,true)
            array = cuda.CuDeviceArray{Float16,2,cuda.AS.Global}
            output = cuda.CuDeviceArray{T,2,cuda.AS.Global}
            ptx = native_cuda_offline_compile(native_cuda_matrix_probe!,Tuple{output,array,array,Val{rowmajor}})
            @test occursin("mma.sync.aligned.m16n8k16",ptx)
            @test !occursin("_lava_coopmat",ptx)
        end
        output = cuda.CuDeviceArray{Float32,2,cuda.AS.Global}
        @test_throws Mantle.GPUCompiler.InvalidIRError native_cuda_offline_compile(
            native_cuda_unsupported_shape_probe!,Tuple{output})
    end
    @testset "CUDA local fence preserves workgroup rendezvous" begin
        output = cuda.CuDeviceArray{Float32,1,cuda.AS.Global}
        barriers = map((false,true)) do localonly
            ptx = native_cuda_offline_compile(native_cuda_barrier_probe!,Tuple{output,Val{localonly}})
            filter(line->occursin(r"\bbar\.sync\b|\bbarrier\.cta\.sync\b",line),split(ptx,'\n'))
        end
        @test length(barriers[1]) == 1
        @test barriers[1] == barriers[2]
    end
end

end
