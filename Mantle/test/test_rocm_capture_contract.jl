# CPU-only exception/ownership contract. The injected capture mimics AMDGPU2.13's
# return-in-finally behavior without opening a device, stream or HIP graph.
module ROCmCaptureTests
using Test, Mantle
import KernelInterface as KI

function cpu()
    ext = Base.get_extension(Mantle,:MantleROCmExt)
    ext === nothing && error("load AMDGPU before the ROCm capture contract")
    active = Ref(false)
    endings = Ref(0)
    capture = function (f)
        active[] = true
        try
            f()
        finally
            active[] = false
            endings[] += 1
            return :owned_graph
        end
    end
    @testset "ROCm capture callback contract" begin
        order = Int[]
        e = ext.ROCmCapture()
        push!(e.walks,() -> push!(order,1),() -> push!(order,2))
        @test isempty(order)
        graph = ext.capture_checked(() -> foreach(f -> f(),e.walks),capture)
        @test graph === :owned_graph
        @test order == [1,2]
        @test !active[] && endings[] == 1
        original = ErrorException("original recording walk failure")
        empty!(e.walks)
        push!(e.walks,() -> push!(order,3),() -> throw(original),() -> push!(order,4))
        caught = try
            ext.capture_checked(() -> foreach(f -> f(),e.walks),capture)
            nothing
        catch err
            err
        end
        @test caught === original
        @test order == [1,2,3]
        @test !active[] && endings[] == 2
        # A failed recording cannot poison a later capture.
        @test ext.capture_checked(() -> push!(order,5),capture) === :owned_graph
        @test order == [1,2,3,5]
        @test !active[] && endings[] == 3
        closingerror = ErrorException("capture close failure")
        badcapture = f -> (f(); throw(closingerror))
        caught = try
            ext.capture_checked(() -> throw(original),badcapture)
            nothing
        catch err
            err
        end
        @test caught === original
        caught = try
            ext.capture_checked(() -> nothing,badcapture)
            nothing
        catch err
            err
        end
        @test caught === closingerror
    end
end

function capture_probe!(out)
    i = KI.get_global_id(Int32).x
    @inbounds out[i] = Float32(i)
    return nothing
end

function gpu(d)
    ext = Base.get_extension(Mantle,:MantleROCmExt)
    HIP = ext.AMDGPU.HIP
    @testset "ROCm capture cleanup and replay" begin
        # `HIP.capture` captures the task's stream, so the capture runs inside
        # `onstream`, as `closerecording!`'s does; so does the `fill!` the raw graph
        # launch below must follow.
        original = ErrorException("failed recording walk")
        caught = try
            ext.onstream(() -> ext.capture_checked(() -> throw(original)), d)
            nothing
        catch err
            err
        end
        @test caught === original
        @test !HIP.is_capturing(d.stream)
        output = KI.allocate(d,Float32,(128,))
        kernel = Mantle.kikernel(capture_probe!,d,(output,))
        graph = ext.onstream(d) do
            ext.capture_checked(() -> kernel(output;ndrange=128,workgroupsize=128))
        end
        @test !HIP.is_capturing(d.stream)
        executable = HIP.instantiate(graph)
        for _ in 1:2
            ext.onstream(() -> fill!(output,-1f0), d)
            HIP.launch(executable,d.stream)
            KI.synchronize(d)
            @test Array(output) == Float32.(1:128)
        end
    end
end
end
