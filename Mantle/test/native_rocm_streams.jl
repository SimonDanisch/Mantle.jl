# A Mantle ROCm device submits everything to its own stream, from whichever task calls
# it, and `KI.synchronize(dev)` waits for that stream. AMDGPU.jl's streams are
# task-local: a kernel compiled on one task and launched from another went to the
# launching task's stream, so a synchronize from a third task returned while the kernel
# still ran (HP gfx1151, 2026-12-09, where every `bt_julia_eval` is a new task).
module NativeROCmStreams
using Test, AMDGPU, Mantle
import KernelInterface as KI

# Converges to 2 after about 25 iterations and stays there. `iters` is read at run
# time, so the loop runs to the end and the store comes last.
function slow_final!(out, iters)
    i = Int(KI.get_global_id().x)
    if i <= length(out)
        x = 0f0
        for _ in 1:iters
            x = x * 0.5f0 + 1f0
        end
        @inbounds out[i] = x
    end
    return
end

function plus_one!(dst, src)
    i = Int(KI.get_global_id().x)
    i <= length(dst) && (@inbounds dst[i] = src[i] + 1f0)
    return
end

# About 200 ms on gfx1151, far longer than starting a task.
const ITERS = Int32(20_000_000)

function check_runtime(d)
    n = 4096
    @testset "ROCm work from any task is on the device stream" begin
        a = KI.allocate(d, Float32, (n,))
        KI.copyto!(d, a, zeros(Float32, n))
        KI.synchronize(d)
        # Only the stream orders the kernel's store before the copy: AMDGPU.jl would
        # otherwise synchronise the kernel's stream from the host when the copy takes
        # `a`, which hides a copy on another stream than the kernel's.
        AMDGPU.enable_synchronization!(a, false)
        host = zeros(Float32, n)
        # Pinned, so the copy is asynchronous and the host reads `host` without a wait.
        pinned = unsafe_wrap(AMDGPU.ROCArray, host)
        # Compiled on this task, launched from another.
        k = KI.@launch d launch=false slow_final!(a, ITERS)
        streams = fetch(Threads.@spawn begin
            own = AMDGPU.stream()
            k(a, ITERS; workgroupsize = 256, numgroups = cld(n, 256))
            KI.copyto!(d, host, a)
            (own, AMDGPU.stream())
        end)
        wait(Threads.@spawn KI.synchronize(d))
        @test count(==(2f0), host) == n
        # The device left the launching task's own stream as it was.
        @test streams[1] === streams[2] !== d.stream
        AMDGPU.enable_synchronization!(a, true)
        AMDGPU.unsafe_free!(pinned)
    end
    @testset "ROCm replay waits for other streams' work on its operands" begin
        src = Mantle.Buffer(d, zeros(Float32, n))
        dst = Mantle.Buffer(d, zeros(Float32, n))
        g = Mantle.Graph(d)
        Mantle.dispatch!(g, plus_one!, (dst, src), n; name = "plus one")
        pl = Mantle.Plan(g)
        Mantle.record!(pl)
        # A long write of `src` on this task's own stream, through AMDGPU.jl's backend.
        # A graph launch takes no ownership of its operands, so without the replay
        # taking them it read `src` before this store.
        KI.@launch AMDGPU.ROCBackend() workgroupsize=256 numgroups=cld(n, 256) slow_final!(
            Mantle.storage(src), ITERS)
        Mantle.run!(pl)
        Mantle.waitidle(d)
        @test Array(dst) == fill(3f0, n)
        Mantle.free!(pl)
    end
end
end
