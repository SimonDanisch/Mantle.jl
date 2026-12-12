module FFTLExtensionTests

using FFTL, Mantle, Test

function run(dev; lengths = (15, 400))
    @testset "FFTL eager and graph transforms" begin
        @test Base.get_extension(Mantle, :MantleFFTLExt) !== nothing
        @testset "length $n" for n in lengths
            host = reshape(sin.(Float32.(1:3n)), n, 3)
            half = FFTL.rfft(host, 1:1)
            input = Mantle.Buffer(dev, host)
            spectrum = Mantle.Buffer(dev, similar(half))
            output = Mantle.Buffer(dev, similar(host))
            Mantle.fftl_transform!(Val(:rfft), Mantle.storage(spectrum), Mantle.storage(input))
            Mantle.waitidle(dev)
            @test Array(Mantle.storage(spectrum)) ≈ half

            g = Mantle.Graph(dev)
            scratch = Mantle.Transient.Buffer(g, ComplexF32, size(half))
            Mantle.fftl_dispatch!(g, Val(:rfft), scratch, input; name = "forward")
            Mantle.fftl_dispatch!(g, Val(:brfft), output, scratch; scale = inv(Float32(n)), name = "inverse")
            Mantle.runonce!(g)
            @test Array(Mantle.storage(output)) ≈ host
        end
    end
end

end
