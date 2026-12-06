# Host-only contract tests. No physical device construction or discovery.
module KnownWorkgroupTests
using Test, Mantle
import KernelInterface as KI

struct ProbeDevice{Bounded} <: Mantle.Device
    lastlaunch::Base.RefValue{Any}
end
Mantle.caps(::ProbeDevice) = Mantle.DeviceCaps(false,0,32,32,49152,1024,1,32)
Mantle.ki_compile_options(::Type{ProbeDevice{true}},bound::Int) = (;maxthreads=bound)
Mantle.supports_workgroup_bound(::Type{ProbeDevice{true}}) = true
KI.argconvert(::ProbeDevice,x) = x
KI.kernel_function(d::ProbeDevice,f::F,tt::TT=Tuple{};kwargs...) where {F,TT} =
    KI.Kernel(d,(;f,tt,options=(;kwargs...)))
KI.max_work_group_size(k::KI.Kernel{<:ProbeDevice}) = get(k.kern.options,:maxthreads,1024)
KI.max_work_group_dims(::ProbeDevice) = (1024,1024,64)
KI.max_num_groups(::ProbeDevice) = (65535,65535,65535)
Mantle.ordered(c::Mantle.Compile{<:ProbeDevice}) = Mantle.passes(c.graph)
Mantle.compilekernels!(::Mantle.Compile{<:ProbeDevice}) = nothing
Mantle.buildpasspipelines!(::ProbeDevice,c::Mantle.Compile) = c
function KI.launch(k::KI.Kernel{<:ProbeDevice},groups::Dims{3},items::Dims{3},args::Tuple;kwargs...)
    k.backend.lastlaunch[] = (;groups,items,args,options=k.kern.options)
    nothing
end

function cpu()
    d = ProbeDevice{true}(Ref{Any}(nothing))
    plain = ProbeDevice{false}(Ref{Any}(nothing))
    @testset "known workgroup compilation contract" begin
        @test Mantle.ki_group_bound(d,nothing) === nothing
        @test Mantle.ki_group_bound(d,()) === nothing
        @test Mantle.ki_group_bound(d,128) == 128
        @test Mantle.ki_group_bound(d,(16,8)) == 128
        for invalid in (0,-1,(16,0),(1,1,1,1),(1024,2),(typemax(Int),2))
            @test_throws ArgumentError Mantle.ki_group_bound(d,invalid)
        end
        automatic = Mantle.kikernel(identity,d,(1,))
        default = Mantle.kikernel(identity,d,(1,);workgroupsize=128)
        small = Mantle.kikernel(identity,d,(1,);workgroupsize=128,workgroup_bound=128)
        large = Mantle.kikernel(identity,d,(1,);workgroupsize=128,workgroup_bound=256)
        shaped = Mantle.kikernel(identity,d,(1,);workgroupsize=(16,8),workgroup_bound=128)
        @test automatic.kern.options == (;)
        @test default.kern.options == (;)
        @test small.kern.options == shaped.kern.options == (;maxthreads=128)
        @test large.kern.options == (;maxthreads=256)
        @test Mantle.kikernel(identity,plain,(1,);workgroupsize=128).kern.options == (;)
        @test_throws ArgumentError Mantle.kikernel(identity,plain,(1,);workgroupsize=128,workgroup_bound=128)
        for (group,bound) in ((nothing,128),((),128),(128,64),(128,0),(128,2048))
            @test_throws ArgumentError Mantle.kikernel(identity,d,(1,);workgroupsize=group,workgroup_bound=bound)
        end
        @test Mantle.ArrayLaunch(identity,(1,),256).workgroup_bound === nothing
        @test Mantle.ArrayLaunch(identity,(1,),256,128).workgroup_bound === nothing
        @test Mantle.Dispatch(identity,(1,),256,128).workgroup_bound === nothing
        @test Mantle.Dispatch(identity,(1,),256,128;workgroup_bound=256).workgroup_bound == 256
        @test_throws ArgumentError small(1;ndrange=256,workgroupsize=256)
        small(1;ndrange=(16,8),workgroupsize=(16,8))
        @test d.lastlaunch[].items == (16,8,1)
        Mantle.runlaunches!(d,[Mantle.ArrayLaunch(identity,(1,),256,128)])
        @test d.lastlaunch[].options == (;)
        Mantle.runlaunches!(d,[Mantle.ArrayLaunch(identity,(1,),256,128;workgroup_bound=256)])
        @test d.lastlaunch[].options == (;maxthreads=256)
        @test d.lastlaunch[].items == (128,1,1)
        @test d.lastlaunch[].groups == (2,1,1)
        g = Mantle.Graph(d)
        p = Mantle.newpass(g,"opaque backend dispatch",:compute)
        push!(Mantle.passes(g),p)
        push!(p.dispatches,(ndrange=256,))
        compilation = Mantle.Compile(g)
        @test Mantle.run!(Mantle.Pipelines(),compilation) === compilation
    end
end

"Check native translation using extension types, without constructing devices."
function native_options()
    @testset "native workgroup compiler options" begin
        for name in (:MantleROCmExt,:MantleCUDAExt)
            ext = Base.get_extension(Mantle,name)
            @test ext !== nothing
            device = name === :MantleROCmExt ? ext.ROCmDevice : ext.CUDADevice
            @test Mantle.supports_workgroup_bound(device)
            @test Mantle.ki_compile_options(device,nothing) == (;)
            @test Mantle.ki_compile_options(device,128) == (;maxthreads=128)
            @test Mantle.ki_compile_options(device,256) == (;maxthreads=256)
        end
    end
end

function bound_probe!(out)
    i = KI.get_local_id(Int32).x
    @inbounds out[i] = Float32(i)
    nothing
end

function runtime_probe!(out)
    i = KI.get_global_id(Int32).x
    i <= length(out) && (@inbounds out[i] = Float32(i))
    nothing
end

"Explicit hardware entry; never called by the CPU tests or module loading."
function runtime(d; graphs=true,recorded=true)
    output = KI.allocate(d,Float32,(256,))
    bounded = Mantle.supports_workgroup_bound(d)
    @testset "known workgroup prepared/eager runtime" begin
        small = Mantle.kikernel(runtime_probe!,d,(output,);workgroupsize=128,workgroup_bound=bounded ? 128 : nothing)
        again = Mantle.kikernel(runtime_probe!,d,(output,);workgroupsize=128,workgroup_bound=bounded ? 128 : nothing)
        large = Mantle.kikernel(runtime_probe!,d,(output,);workgroupsize=128,workgroup_bound=bounded ? 256 : nothing)
        default = Mantle.kikernel(runtime_probe!,d,(output,);workgroupsize=128)
        if bounded
            @test KI.max_work_group_size(small) == 128
            @test KI.max_work_group_size(large) == 256
            @test small.kern === again.kern
            @test small.kern !== large.kern
            @test small.kern !== default.kern
            @test_throws ArgumentError small(output;ndrange=256,workgroupsize=256)
        end
        if !bounded
            @test_throws ArgumentError Mantle.runlaunches!(d,
                [Mantle.ArrayLaunch(runtime_probe!,(output,),256,128;workgroup_bound=128)])
        end
        for group in (0,128,256)
            fill!(output,0f0)
            Mantle.runlaunches!(d,[Mantle.ArrayLaunch(runtime_probe!,(output,),256,group)])
            KI.synchronize(d)
            @test Array(output) == Float32.(1:256)
        end
        if bounded
            for bound in (128,256)
                fill!(output,0f0)
                Mantle.runlaunches!(d,[Mantle.ArrayLaunch(runtime_probe!,(output,),256,128;workgroup_bound=bound)])
                KI.synchronize(d)
                @test Array(output) == Float32.(1:256)
            end
        end
    end
    graphs || return
    @testset "known workgroup graph runtime (recorded=$recorded)" begin
        choices = bounded ? ((nothing,nothing),(128,nothing),(128,128),(128,256),(256,256)) :
                            ((nothing,nothing),(128,nothing),(256,nothing))
        for (group,bound) in choices
            g = Mantle.Graph(d)
            out = Mantle.Transient.Buffer(g,Float32,256)
            Mantle.dispatchlaunches!(g,[Mantle.ArrayLaunch(runtime_probe!,(out,),256,something(group,0);
                workgroup_bound=bound)];name="known-group")
            plan = Mantle.Plan(g)
            if bounded && bound !== nothing
                # The only implemented native recorded backend here is ROCm.
                # Inspect its actual captured HIP function, not a reflected copy.
                ext = Base.get_extension(Mantle,:MantleROCmExt)
                cd = only([cd for pass in plan.passes for cd in pass.dispatches])
                @test cd isa ext.ROCmCompiledDispatch
                maximum = Ref{Cint}()
                ext.AMDGPU.HIP.hipFuncGetAttribute(maximum,
                    ext.AMDGPU.HIP.HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,cd.kernel.fun)
                @test maximum[] == bound
                @test cd.groupsize == (group,1,1)
            end
            recorded && Mantle.record!(plan)
            for repetition in 1:2
                fill!(Mantle.storage(out),0f0)
                if recorded
                    Mantle.run!(plan)
                else
                    # Check the compiled dispatches directly while capture is
                    # unavailable; this is not a recorded-plan replay test.
                    Mantle.adopt!(d)
                    for pass in plan.passes, cd in pass.dispatches
                        cd()
                    end
                end
                Mantle.waitidle(d)
                @test Array(Mantle.storage(out)) == Float32.(1:256)
            end
            Mantle.free!(plan)
        end
    end
    bounded && graph_rewrite(d)
    nothing
end

"A source-dispatch argument rewrite must retain its explicit compiler policy."
function graph_rewrite(d)
    @testset "compiler bound survives graph argument rewrite" begin
        g = Mantle.Graph(d)
        pred = Mantle.Transient.Buffer(g,Mantle.Predicate,1)
        parent = Mantle.Transient.Buffer(g,Mantle.Predicate,1)
        flag = Mantle.Transient.Buffer(g,UInt32,1)
        p = Mantle.dispatch!(g,Mantle.gate_nonzero!,(pred,flag,()),1;
                             group=1,workgroup_bound=128)
        @test Mantle.inheritgate!(g,p,parent)
        @test only(p.dispatches).workgroup_bound == 128
        plan = Mantle.Plan(g)
        Mantle.record!(plan)
        fill!(Mantle.storage(flag),UInt32(1))
        for value in (UInt32(0),UInt32(1))
            fill!(Mantle.storage(parent),Mantle.Predicate(value))
            Mantle.run!(plan); Mantle.waitidle(d)
            @test only(Array(Mantle.storage(pred))) == Mantle.Predicate(value)
        end
        Mantle.free!(plan)
    end
end

"Offline native compiler targets only; no device/context is queried."
function native_codegen()
    gc = Mantle.GPUCompiler
    rocm = Base.get_extension(Mantle,:MantleROCmExt)
    cuda = Base.get_extension(Mantle,:MantleCUDAExt)
    @testset "known workgroup native codegen" begin
        for (ext,devicetype,label) in ((rocm,rocm.ROCmDevice,:rocm),(cuda,cuda.CUDADevice,:cuda))
            targets = []
            for bound in (nothing,128,256)
                options = Mantle.ki_compile_options(devicetype,bound)
                if label === :rocm
                    amd = ext.AMDGPU
                    target = gc.GCNCompilerTarget(;dev_isa="gfx1151",features="+wavefrontsize32,-wavefrontsize64",options...)
                    params = amd.Compiler.HIPCompilerParams(false,true,true)
                    arr = amd.ROCDeviceArray{Float32,1,amd.AS.Global}
                else
                    target = gc.PTXCompilerTarget(;cap=v"8.9",ptx=v"8.0",debuginfo=false,options...)
                    params = ext.CUDA.CUDACompilerParams(;sm=ext.CUDA.SMVersion(v"8.9"),ptx=v"8.0")
                    arr = ext.CUDA.CuDeviceArray{Float32,1,ext.CUDA.AS.Global}
                end
                push!(targets,target)
                config = gc.CompilerConfig(target,params;kernel=true)
                job = gc.CompilerJob(gc.methodinstance(typeof(bound_probe!),Tuple{arr}),config)
                if label === :rocm
                    ir = sprint(io->gc.code_llvm(io,job;dump_module=true,raw=true))
                    # The unconstrained target leaves LLVM's default implicit.
                    @test bound === nothing ? !occursin("amdgpu-flat-work-group-size",ir) :
                        occursin("\"amdgpu-flat-work-group-size\"=\"1,$bound\"",ir)
                else
                    ptx = gc.JuliaContext() do ctx
                        first(gc.compile(:asm,job))
                    end
                    if bound === nothing
                        @test !occursin(".maxntid",ptx)
                    else
                        @test occursin(Regex("\\.maxntid\\s+"*string(bound)*"\\b"),ptx)
                    end
                end
            end
            @test length(unique(hash.(targets))) == 3
        end
    end
end
end
