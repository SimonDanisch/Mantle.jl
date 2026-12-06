# Offline NVPTX compilation only; no CUDA context or device is queried/created.
# Run this explicitly from the root environment with CUDA loaded.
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

function native_cuda_compile_checks()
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

"""Compile the shared MantleBLAS body through CUDA, without allocating or launching."""
function native_cuda_blas_compile_checks(blas)
    cuda = Base.get_extension(Mantle,:MantleCUDAExt).CUDA
    cases = (
        (blas.Config{blas.Coop,4,4,2,2,2,(2,2),true,8,Int32,1},Float16,Float32,false,identity),
        (blas.Config{blas.Coop,4,4,2,2,2,(2,2),true,8,Int32,blas.Pipeline{1,true,false}},Float16,Float16,false,identity),
        (blas.Config{blas.Coop,4,4,2,2,1,(0,1),true,8,Int32,blas.Pipeline{1,true,true}},Float16,Float32,false,identity),
        (blas.Config{blas.Coop,2,2,2,2,2,(2,2),false,8,Int32,1},Float16,Float16,true,abs),
        (blas.Config{blas.FMA{2,2},2,2,2,2,4,(1,1),false,8,Int32,1},Float32,Float32,true,abs),
    )
    @testset "Shared GEMM offline CUDA compilation" begin
        for (cfg,ta,tc,bias,epi) in cases
            array = cuda.CuDeviceArray{ta,2,cuda.AS.Global}
            output = cuda.CuDeviceArray{tc,2,cuda.AS.Global}
            bt = bias ? cuda.CuDeviceArray{Float32,1,cuda.AS.Global} : Nothing
            tt = Tuple{output,array,array,bt,typeof(epi),Val{:r},Val{:k},Val{true},Val{true},
                       Val{false},Val{false},ntuple(_->Int32,14)...,Float32,Float32}
            bound = blas.wgsize(cfg)
            ptx = native_cuda_offline_compile(blas.GemmKernel{cfg,true,true,Int64}(),tt;maxthreads=bound)
            @test occursin("mma.sync.aligned.m16n8k16",ptx) == (ta===Float16)
            @test !occursin("_lava_coopmat",ptx)
            @test occursin(Regex("\\.maxntid\\s+"*string(bound)*"\\b"),ptx)
        end
    end
end

"""Compile map-driven staging through native CUDA; no CUDA device or context is used."""
function native_cuda_planned_blas_compile_checks(blas)
    cuda = Base.get_extension(Mantle,:MantleCUDAExt).CUDA
    cases = (
        (blas.Config{blas.Coop,4,4,2,2,1,(0,1),true,8,Int32,blas.Pipeline{1,true,true}},
         Float16,Float32,(:r,:k),true,Int64),
        (blas.Config{blas.Coop,4,4,2,2,1,(0,1),true,8,Int32,blas.Pipeline{1,true,true}},
         Float16,Float32,(:k,:r),true,Int64),
        (blas.Config{blas.FMA{2,2},2,2,2,2,4,(1,1),false,8,Int32,1},
         Float32,Float32,(:k,:r),false,Int32),
    )
    @testset "Planned GEMM offline CUDA compilation" begin
        for (cfg,ta,tc,order,wide,ai) in cases
            plan = blas.GemmPlan(cfg;input_types=(ta,ta),copy_order=order)
            @test blas.validated_plan(Val(plan))
            array = cuda.CuDeviceArray{ta,2,cuda.AS.Global}
            output = cuda.CuDeviceArray{tc,2,cuda.AS.Global}
            tt = Tuple{output,array,array,Nothing,typeof(identity),Val{:r},Val{:k},Val{wide},Val{wide},
                       Val{false},Val{false},ntuple(_->Int32,14)...,Float32,Float32}
            bound = blas.wgsize(cfg)
            ptx = native_cuda_offline_compile(blas.PlannedGemmKernel{plan,true,true,ai}(),tt;maxthreads=bound)
            @test occursin("mma.sync.aligned.m16n8k16",ptx) == (ta===Float16)
            @test !occursin("_lava_coopmat",ptx)
            @test occursin(Regex("\\.maxntid\\s+"*string(bound)*"\\b"),ptx)
        end
    end
end
