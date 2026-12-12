# Numerical checks for Mantle's eager and recorded FFTL transforms.

using Test, KernelAbstractions
import FFTL
include(joinpath(@__DIR__, "testbackend.jl"))
const KA = KernelAbstractions

include(joinpath(@__DIR__, "test_fftl_extension.jl"))
FFTLExtensionTests.run(Mantle.Device(TESTBACKEND))

"The direct sum. Float64 throughout so it is the reference, not a competitor."
function dftref(x::Vector{ComplexF64}, sign::Int = -1)
    N = length(x)
    [sum(x[n + 1] * cispi(sign * 2 * k * n / N) for n in 0:(N - 1)) for k in 0:(N - 1)]
end

relerr(got, want) = maximum(abs, got .- want) / maximum(abs, want)

@testset "fft" begin
    backend = TESTBACKEND

    @testset "values against a Float64 DFT" begin
        for N in (8, 16, 32, 64, 128, 256, 512, 1024)
            h = ComplexF32.(randn(ComplexF64, N))
            d = KA.allocate(backend, ComplexF32, N)
            copyto!(d, h)
            got = Array(Mantle.fft!(similar(d), d))
            KA.synchronize(backend)
            @test relerr(ComplexF64.(got), dftref(ComplexF64.(h))) < 1.0f-4
        end
    end

    @testset "batching, including counts that do not divide the group" begin
        for N in (64, 256, 1024), nb in (1, 3, 7, 16)
            h = ComplexF32.(randn(ComplexF64, N, nb))
            d = KA.allocate(backend, ComplexF32, N, nb)
            copyto!(d, h)
            got = Array(Mantle.fft!(similar(d), d))
            KA.synchronize(backend)
            # every column, not just the first: a wrong per-transform shared
            # offset leaves column 1 perfect and the rest garbage.
            for c in 1:nb
                @test relerr(ComplexF64.(got[:, c]), dftref(ComplexF64.(h[:, c]))) < 1.0f-4
            end
        end
    end

    @testset "round trip and Parseval, up to 4096" begin
        for N in (512, 2048, 4096)
            h = ComplexF32.(randn(ComplexF64, N, 8))
            d = KA.allocate(backend, ComplexF32, N, 8)
            copyto!(d, h)
            f = Mantle.fft!(similar(d), d)
            r = Mantle.fft!(similar(d), f; inverse = true)
            KA.synchronize(backend)
            @test maximum(abs, Array(r) ./ N .- h) < 1.0f-4

            # Parseval: independent of output ordering, so it catches a
            # permutation the value check would not.
            F = ComplexF64.(Array(f))
            @test isapprox(sum(abs2, F), N * sum(abs2, ComplexF64.(h)); rtol = 1.0f-4)
        end
    end

    @testset "mixed-radix lengths" begin
        for N in (6, 10, 12, 15, 20, 24, 40, 48, 60, 96, 120, 125, 400, 480, 960)
            h = ComplexF32.(randn(ComplexF64, N))
            d = KA.allocate(backend, ComplexF32, N)
            copyto!(d, h)
            got = Array(Mantle.fftany!(similar(d), d))
            KA.synchronize(backend)
            @test relerr(ComplexF64.(got), dftref(ComplexF64.(h))) < 1.0f-4
        end
    end

    @testset "rfft is the complex transform's half" begin
        for N in (16, 64, 256, 400, 512, 960, 2048)
            h = Float32.(randn(N))
            d = KA.allocate(backend, Float32, N)
            copyto!(d, h)
            got = Array(Mantle.rfft(d))
            KA.synchronize(backend)
            @test length(got) == N ÷ 2 + 1              # the non-redundant half
            want = dftref(ComplexF64.(h))[1:(N ÷ 2 + 1)]
            @test relerr(ComplexF64.(got), want) < 1.0f-4
            # bin 0 and the Nyquist bin are real for a real input; a sign error
            # in the split shows up here and nowhere else.
            @test abs(imag(got[1])) < 1.0f-4 * maximum(abs, got)
            @test abs(imag(got[end])) < 1.0f-4 * maximum(abs, got)
        end
    end

    @testset "stft matches torch.stft(center=true)" begin
        L, nfft, hop = 8000, 400, 160
        h = Float32.(randn(L))
        x = KA.allocate(backend, Float32, L)
        copyto!(x, h)
        w = Mantle.hannwindow(backend, nfft)
        S = Array(Mantle.stft(x, nfft, hop, w))
        KA.synchronize(backend)
        @test size(S) == (nfft ÷ 2 + 1, L ÷ hop + 1)

        # host reference with the same reflect padding and frame centring
        wr = Float64[0.5 * (1 - cospi(2k / nfft)) for k in 0:(nfft - 1)]
        pad = nfft ÷ 2
        refl(p) = p < 0 ? -p : (p >= L ? 2L - 2 - p : p)
        want = [begin
                    fr = [Float64(h[refl(t * hop + i - pad) + 1]) * wr[i + 1]
                          for i in 0:(nfft - 1)]
                    sum(fr[n + 1] * cispi(-2 * k * n / nfft) for n in 0:(nfft - 1))
                end for k in 0:(nfft ÷ 2), t in 0:(L ÷ hop)]
        @test relerr(ComplexF64.(S), want) < 1.0f-4
    end

    @testset "shape validation and empty batches" begin
        g = Mantle.Graph(Mantle.Device(backend))
        before = length(g.passes)
        @test_throws DimensionMismatch Mantle.rfft_dispatch!(g, zeros(ComplexF32, 33, 2), zeros(Float32, 64, 3))
        @test_throws DimensionMismatch Mantle.irfft_dispatch!(g, zeros(Float32, 64, 3), zeros(ComplexF32, 33, 2))
        @test length(g.passes) == before
        empty = KA.allocate(backend, Float32, 64, 0)
        @test size(Mantle.rfft(empty)) == (33, 0)
    end

    @testset "recorded complex FFTs share eager selection" begin
        dev = Mantle.Device(backend)
        for N in (64,96), inverse in (false,true)
            h = randn(ComplexF32,N,3)
            src = Mantle.Buffer(dev,h); dst=Mantle.Buffer(dev,ComplexF32,size(h))
            g = Mantle.Graph(dev)
            Mantle.fftany_dispatch!(g,dst,src; inverse)
            pl = Mantle.Plan(g;budget=Inf)
            try
                Mantle.record!(pl)
                want = hcat((dftref(ComplexF64.(h[:,i]),inverse ? 1 : -1) for i in 1:3)...)
                for factor in (1f0,2f0)
                    src[:] = vec(factor .* h)
                    Mantle.run!(pl); Mantle.waitfor!(pl)
                    @test relerr(ComplexF64.(Array(dst)),factor .* want) < 1f-4
                end
            finally
                Mantle.free!(pl); Mantle.free!(src); Mantle.free!(dst)
            end
        end
    end

    @testset "recorded real FFT and inverse preserve batches" begin
        dev = Mantle.Device(backend)
        for N in (15,64,400)
            h=randn(Float32,N,2); H=N÷2
            src=Mantle.Buffer(dev,h)
            half=Mantle.Buffer(dev,ComplexF32,(H+1,2))
            out=Mantle.Buffer(dev,Float32,size(h))
            g=Mantle.Graph(dev)
            Mantle.rfft_dispatch!(g, half, src)
            Mantle.irfft_dispatch!(g, out, half; scale = 1f0 / N)
            pl=Mantle.Plan(g;budget=Inf)
            try
                Mantle.record!(pl)
                want=hcat((dftref(ComplexF64.(h[:,i]))[1:H+1] for i in 1:2)...)
                for factor in (1f0,2f0)
                    src[:] = vec(factor .* h)
                    Mantle.run!(pl); Mantle.waitfor!(pl)
                    @test relerr(ComplexF64.(Array(half)),factor .* want) < 1f-4
                    @test Array(out) ≈ factor .* h rtol=1f-4 atol=1f-4
                end
            finally
                Mantle.free!(pl)
                foreach(Mantle.free!,(src,half,out))
            end
        end
    end

end
