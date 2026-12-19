# A cooperative matrix loaded from and stored to shared memory of 16-byte vectors.
#
# MantleBLAS stages its half tiles through `uvec4` shared arrays and reads every
# fragment out of them, offset and stride counted in vectors (Lava's `loadwu4`). Metal
# had methods only for a shared array of the matrix's own element type, so every
# matrix-atom GEMM plan failed to compile there ("no matching method, call to
# coopmat_load").
#
# One tile of the device's fp16 shape, staged by one subgroup: loaded from the vectors,
# stored back to a second vector array at another stride, loaded again and written out
# element by element. Each half lands where the plain column-major tile has it.

using Test, KernelAbstractions
import Shaders
using Shaders: AcceleratedMatrix, MatrixA
include(joinpath(@__DIR__, "testbackend.jl"))
const KA = KernelAbstractions
const U4 = NTuple{4,VecElement{UInt32}}

@kernel cpu = false unsafe_indices = true function vector_roundtrip!(out, @Const(inp), ::Val{TS}, ::Val{WG}) where {TS,WG}
    src = @localmem U4 (TS * TS ÷ 8,)
    dst = @localmem U4 (2 * TS * TS ÷ 8,)
    lane = @index(Local, Linear)
    @inbounds for j in lane:WG:(TS * TS ÷ 8)
        b = 4 * (j - 1)
        src[j] = (VecElement(inp[b + 1]), VecElement(inp[b + 2]), VecElement(inp[b + 3]), VecElement(inp[b + 4]))
    end
    @synchronize
    m = AcceleratedMatrix{Float16,TS,TS,MatrixA}(src, 1, TS ÷ 8)
    # Columns two vectors further apart, from the second vector on.
    copyto!(dst, 2, 2 * (TS ÷ 8), m)
    @synchronize
    copyto!(pointer(out), 1, TS, AcceleratedMatrix{Float16,TS,TS,MatrixA}(dst, 2, 2 * (TS ÷ 8)))
end

let c = Mantle.caps(TESTBACKEND), TS = c.tile
    test_capability("cooperative matrix through shared uvec4 arrays",
                    Mantle.supports(c, Mantle.MatrixShape(Float16, Float32, TS, TS, TS, Mantle.SubgroupScope())),
                    "cooperative matrices") do
        WG = c.coopmatsubgroup
        tile = Float16.(reshape(1:(TS * TS), TS, TS) ./ 64)
        inp = Mantle.devicearray(TESTBACKEND, collect(reinterpret(UInt32, vec(tile))))
        out = Mantle.devicearray(TESTBACKEND, fill(Float16(-1), TS, TS))
        vector_roundtrip!(TESTBACKEND, (WG,))(out, inp, Val(TS), Val(WG); ndrange = (WG,))
        KA.synchronize(TESTBACKEND)
        @test Array(out) == tile
    end
end
