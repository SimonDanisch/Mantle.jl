using Test, Mantle
import KernelInterface as KI
include(joinpath(@__DIR__, "testbackend.jl"))

# Shared memory declared as scalars and accessed four at a time, the way Bonsai's
# prefill attention reads its staged queries (`reinterpret(NTuple{4,VecElement{Float32}}, qs)`).
# On Vulkan this failed twice: `reinterpret` fell to Base's `ReinterpretArray`, whose
# field-offset `ccall` no kernel can run, and once Lava had its own, the access came
# out as an `OpPtrAccessChain` to a `v4float` off a `float` array, which `spirv-val`
# refuses (a logical pointer cannot be retyped). Lava now splits each such vector
# access into one access per component. Checked by value: an access chain that
# validates can still land on the wrong element.

const SV_WG = 64
const SV4 = NTuple{4, VecElement{Float32}}

# Stage scalars, read them back as vectors: each of the first 16 work-items one
# vector at a dynamic index, and the first also the vector at a constant one.
function shared_vector_read(out, outc, x)
    sh = KI.localmemory(Float32, Val((SV_WG,)))
    t = KI.get_local_id().x
    @inbounds sh[t] = x[t]
    KI.barrier()
    sh4 = reinterpret(SV4, sh)
    if t <= SV_WG ÷ 4
        v = @inbounds sh4[t]
        i = 4 * (t - 1)
        @inbounds out[i + 1] = v[1].value
        @inbounds out[i + 2] = v[2].value
        @inbounds out[i + 3] = v[3].value
        @inbounds out[i + 4] = v[4].value
    end
    if t == 1
        c = @inbounds sh4[2]
        @inbounds outc[1] = c[1].value
        @inbounds outc[2] = c[2].value
        @inbounds outc[3] = c[3].value
        @inbounds outc[4] = c[4].value
    end
    return nothing
end

# Write vectors of Float32 into UInt32 memory, read it back as scalars: the
# components are stored as the memory's own type.
function shared_vector_write(out, x)
    sh = KI.localmemory(UInt32, Val((SV_WG,)))
    t = KI.get_local_id().x
    if t <= SV_WG ÷ 4
        i = 4 * (t - 1)
        v = (VecElement(@inbounds x[i + 1]), VecElement(@inbounds x[i + 2]),
             VecElement(@inbounds x[i + 3]), VecElement(@inbounds x[i + 4]))
        @inbounds reinterpret(SV4, sh)[t] = v
    end
    KI.barrier()
    @inbounds out[t] = reinterpret(Float32, sh[t])
    return nothing
end

# The inverse view: scalar stores into vector-declared shared memory. Distinct
# lanes fill distinct components, then a different lane reads the whole vector.
# Each lane writes its component through a component pointer, as MantleBLAS does.
# `reinterpret(Float32, sh)[t] = x` does not promise that: on an array without its
# own `reinterpret` (native ROCm's) it is Base's `ReinterpretArray`, which reads,
# modifies and writes back the whole vector, so the four lanes sharing a vector
# race and the last writer's copy wins: native ROCm kept one component of each.
function shared_vector_components(out, x)
    sh = KI.localmemory(SV4, Val((SV_WG ÷ 4,)))
    t = KI.get_local_id().x
    @inbounds unsafe_store!(Mantle.retype_pointer(Float32, pointer(sh)), x[t], t)
    KI.barrier()
    if t <= SV_WG ÷ 4
        v = @inbounds sh[SV_WG ÷ 4 + 1 - t]
        @inbounds for k in 1:4
            out[4(t - 1) + k] = v[k].value
        end
    end
    return nothing
end

const SV4H = NTuple{4, VecElement{Float16}}
const SV2U = NTuple{2, VecElement{UInt32}}

# Repacking four halves as two words lets LLVM fold the bitcast into a load.
# The SPIR-V load must still use the shared array's declared vector type.
function shared_half_words(out, x)
    sh = KI.localmemory(SV4H, Val((64,)))
    t = KI.get_local_id().x
    i = 4(t - 1)
    @inbounds sh[t] = (VecElement(x[i+1]), VecElement(x[i+2]),
                      VecElement(x[i+3]), VecElement(x[i+4]))
    KI.barrier()
    v = @inbounds reinterpret(SV2U, sh)[65-t]
    @inbounds out[2t-1] = v[1].value
    @inbounds out[2t] = v[2].value
    return nothing
end

# The same word view at one-based indices `t + 32q + 1`, written and read. LLVM
# folds the `- 1` into a constant expression that Lava resolves to a pointer to one
# half, and the emitter loaded and stored the two words through it, which spirv-val
# refuses (Lava's `test_workgroup_component_access.jl`). `shared_matrix_words` found
# it on RADV; it needs cooperative matrices, so llvmpipe never compiled it.
function shared_words_indexed(words, halves, x)
    sh = KI.localmemory(SV4H, Val((64,)))
    t = (KI.get_local_id().x - 1) % Int32
    @inbounds for q in Int32(0):Int32(1)
        i = t + Int32(32)*q + Int32(1)
        reinterpret(SV2U, sh)[i] = (VecElement(x[2i-1]), VecElement(x[2i]))
    end
    KI.barrier()
    @inbounds for q in Int32(0):Int32(1)
        i = t + Int32(32)*q + Int32(1)
        w = reinterpret(SV2U, sh)[i]
        words[2i-1] = w[1].value
        words[2i] = w[2].value
        h = sh[Int32(65) - i]
        for k in 1:4
            halves[4(i-1)+k] = h[k].value
        end
    end
    return nothing
end

function shared_matrix_words(out, x)
    sh = KI.localmemory(SV4H, Val((64,)))
    t = (KI.get_local_id().x - 1) % Int32
    m = Mantle.AcceleratedMatrix{Float16,16,16,Mantle.Accumulator}(pointer(x),1,16)
    copyto!(sh,1,4,m) # The offset and stride count four-half vectors.
    KI.barrier()
    @inbounds for q in Int32(0):Int32(1)
        i=t+Int32(32)*q+Int32(1)
        v=reinterpret(SV2U,sh)[i]
        out[2i-1]=v[1].value
        out[2i]=v[2].value
    end
    return nothing
end

function shared_matrix_roundtrip(out, x, ::Val{V}, ::Val{W}) where {V,W}
    sh = KI.localmemory(V, Val((256 ÷ W,)))
    m = Mantle.AcceleratedMatrix{Float16,16,16,Mantle.Accumulator}(pointer(x),1,16)
    copyto!(sh,1,16 ÷ W,m)
    KI.barrier()
    result = Mantle.AcceleratedMatrix{Float16,16,16,Mantle.Accumulator}(sh,1,16 ÷ W)
    copyto!(pointer(out),1,16,result)
    return nothing
end

# Strided half reads from vector storage, including a dynamic base. LLVM can
# represent the one-based adjustment as a negative constant-expression GEP.
# The workgroup address pass must preserve scalar, rather than vector, units.
@inline half_gather4(sh, i, stride) =
    @inbounds (VecElement(sh[i]), VecElement(sh[i+stride]),
               VecElement(sh[i+2stride]), VecElement(sh[i+3stride]))

function shared_half_strided(out, x, base::Int32)
    sh = KI.localmemory(SV4H, Val((2048,)))
    tid = (KI.get_local_id().x-1) % Int32
    @inbounds for t in tid:Int32(128):Int32(2047)
        i = 4t
        sh[t+1] = (VecElement(x[i+1]), VecElement(x[i+2]),
                   VecElement(x[i+3]), VecElement(x[i+4]))
    end
    KI.barrier()
    halves = reinterpret(Float16, sh)
    dest = reinterpret(SV4H, out)
    for q in Int32(0):Int32(7)
        x = base + tid*Int32(8) + q*Int32(1024)
        ri, cj = x % Int32(64), (x % Int32(4096)) ÷ Int32(64)
        v = (x ÷ Int32(4096))*Int32(4096) + ri*Int32(64) + cj
        a = half_gather4(halves, v+Int32(1), Int32(64))
        b = half_gather4(halves, v+Int32(257), Int32(64))
        @inbounds dest[x÷Int32(4)+Int32(1)] = a
        @inbounds dest[x÷Int32(4)+Int32(2)] = b
    end
    return nothing
end

@testset "shared scalars accessed as 4-vectors" begin
    backend = TESTBACKEND
    x = Float32.(1:SV_WG) .+ 0.25f0
    xd = Mantle.devicearray(backend, x)

    out = Mantle.devicearray(backend, fill(-1f0, SV_WG))
    outc = Mantle.devicearray(backend, fill(-1f0, 4))
    KI.@launch backend numgroups = 1 workgroupsize = SV_WG shared_vector_read(out, outc, xd)
    KI.synchronize(backend)
    @test Array(out) == x
    @test Array(outc) == x[5:8]

    out = Mantle.devicearray(backend, fill(-1f0, SV_WG))
    KI.@launch backend numgroups = 1 workgroupsize = SV_WG shared_vector_write(out, xd)
    KI.synchronize(backend)
    @test Array(out) == x

    KI.@launch backend numgroups = 1 workgroupsize = SV_WG shared_vector_components(out, xd)
    KI.synchronize(backend)
    @test Array(out) == vec(reverse(reshape(x, 4, :); dims=2))

    halves = Float16.(1:256) ./ Float16(16)
    xh = Mantle.devicearray(backend, halves)
    words = Mantle.devicearray(backend, zeros(UInt32,128))
    KI.@launch backend numgroups=1 workgroupsize=64 shared_half_words(words,xh)
    KI.synchronize(backend)
    @test Array(words) == vec(reverse(reshape(reinterpret(UInt32,halves),2,:);dims=2))

    xw = Mantle.devicearray(backend, collect(reinterpret(UInt32,halves)))
    hs = Mantle.devicearray(backend, zeros(Float16,256))
    KI.@launch backend numgroups=1 workgroupsize=32 shared_words_indexed(words,hs,xw)
    KI.synchronize(backend)
    @test Array(words) == reinterpret(UInt32,halves)
    @test Array(hs) == vec(reverse(reshape(halves,4,:);dims=2))

    strided = Float16.(mod.(0:8191,1024)) ./ Float16(16)
    xs = Mantle.devicearray(backend, strided)
    ys = Mantle.devicearray(backend, zeros(Float16,8192))
    KI.@launch backend numgroups=1 workgroupsize=128 shared_half_strided(ys,xs,Int32(0))
    KI.synchronize(backend)
    @test Array(ys) == vec(permutedims(reshape(strided,64,64,2),(2,1,3)))

    caps = Mantle.caps(backend)
    shape = Mantle.MatrixShape(Float16,Float16,16,16,16,Mantle.SubgroupScope())
    if caps.coopmatsubgroup == 32 && Mantle.supports(caps,shape)
        KI.@launch backend numgroups=1 workgroupsize=32 shared_matrix_words(words,xh)
        KI.synchronize(backend)
        @test Array(words) == reinterpret(UInt32,halves)
        result = Mantle.devicearray(backend, zeros(Float16,256))
        for (V,W) in ((NTuple{2,VecElement{Float16}},2),(NTuple{4,VecElement{UInt32}},8))
            KI.@launch backend numgroups=1 workgroupsize=32 shared_matrix_roundtrip(result,xh,Val(V),Val(W))
            KI.synchronize(backend)
            @test Array(result) == halves
        end
    end
end
