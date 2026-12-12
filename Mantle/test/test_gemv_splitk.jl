using Test, Mantle, KernelAbstractions, Random
include(joinpath(@__DIR__, "testbackend.jl"))

const KA = KernelAbstractions

@testset "Array matrix-vector products" begin
    back = TESTBACKEND
    Random.seed!(20260911)

    # A `ComplexF32` has no `Float32`, so through the split kernels every complex
    # matrix-vector product with a long enough reduction came back wrong: all
    # zeros, or real parts with no imaginary ones. A `Float64` one kept only a
    # `Float32`'s precision. Found through GPUArrays' triangular multiply tests,
    # which this backend's `mul!` routes through here.
    @testset "a $T product is not split" for T in testeltypes(ComplexF32, Float64)
        M, K = 64, 3000
        Ah, xh = rand(T, M, K), rand(T, K)
        A = KA.allocate(back, T, M, K); copyto!(A, Ah)
        x = KA.allocate(back, T, K); copyto!(x, xh)
        y = KA.allocate(back, T, M); fill!(y, T(NaN))
        Mantle.array_mul!(y, A, x, one(T), zero(T))
        KA.synchronize(back)
        want = Ah * xh
        @test maximum(abs, Array(y) .- want) / maximum(abs, want) < 10 * eps(real(T)) * sqrt(K)
    end

    # Shapes on both sides of the rule, plus a ragged one that divides evenly
    # into neither the split nor the unroll-by-four.
    for (M, K) in ((1024, 5120), (777, 999), (33, 7))
        Wh = rand(Float16, M, K) .- Float16(0.5)
        xh = rand(Float16, K, 1) .- Float16(0.5)
        W = KA.allocate(back, Float16, M, K); copyto!(W, Wh)
        x = KA.allocate(back, Float16, K, 1); copyto!(x, xh)
        # fp64 on the SAME fp16 inputs, so the only error measured is the
        # reduction's, not the inputs'.
        want = Float64.(Wh) * Float64.(xh)
        scale = maximum(abs, want)

        @testset "$(M)x$(K)" begin
            C32 = KA.allocate(back, Float32, M, 1); fill!(C32, 0f0)
            Mantle.array_mul!(C32, W, x, 1f0, 0f0)
            KA.synchronize(back)
            @test maximum(abs, Float64.(Array(C32)) .- want) / scale < 1e-5

            # An fp16 destination must still reduce in fp32 and round once.
            C16 = KA.allocate(back, Float16, M, 1); fill!(C16, Float16(0))
            Mantle.array_mul!(C16, W, x, Float16(1), Float16(0))
            KA.synchronize(back)
            @test maximum(abs, Float64.(Array(C16)) .- want) / scale < 1e-3

            # Alpha scales the product and beta scales the previous output.
            C2 = KA.allocate(back, Float32, M, 1); fill!(C2, 1f0)
            Mantle.array_mul!(C2, W, x, 2f0, 3f0)
            KA.synchronize(back)
            want2 = 2 .* want .+ 3
            @test maximum(abs, Float64.(Array(C2)) .- want2) / maximum(abs, want2) < 1e-5
        end
    end
end
