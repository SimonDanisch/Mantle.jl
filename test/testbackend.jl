# The backend a device test runs on. `runtests.jl` includes each such file once per
# usable backend (`foreachbackend`), which sets `Main.MANTLE_TEST_BACKEND`; a bare
# `include` from the REPL gets the default one. Nothing in a test names a backend.
import Mantle
const TESTBACKEND = isdefined(Main, :MANTLE_TEST_BACKEND) ? Main.MANTLE_TEST_BACKEND :
                                                           Mantle.defaultbackend()

# The contract fixtures use a common precision matrix. The diagnostics also
# run the double-precision variants on devices that support them.
native_test_mode() = get(ENV, "MANTLE_TEST_NATIVE_DIAGNOSTICS", "false") == "true"
extended_test_precision() = native_test_mode() && Mantle.supports_float64(TESTBACKEND)
testeltypes(Ts...) = filter(T -> real(T) !== Float64 || extended_test_precision(), Ts)

# Whether the device runs the cooperative-matrix kernels this build's staged GEMM
# is written at: it has cooperative matrices, at the tile those kernels are
# emitted for. `Mantle.staged_gemm_tile` documents the comparison.
function hasstagedgemm()
    c = Mantle.caps(TESTBACKEND)
    return c.coopmat && (t = Mantle.staged_gemm_tile()) !== nothing && c.tile == t
end

# Two guarantees Metal.jl does not give yet, each the subject of a performance PR of its
# own (the Metal.jl fork Mantle used before had both): submitting recorded runs and
# launches without allocating, and finding a kernel compiled in an earlier process. Their
# tests are marked broken on Metal until those land, and then report an unexpected pass.
metalperfpending() = nameof(typeof(Mantle.Device(TESTBACKEND))) === :MetalDevice

isdefined(Main, :test_capability) || Base.include(Main, joinpath(@__DIR__, "test_capabilities.jl"))
using Main: test_capability, test_hwtlas, test_procedural, @test_known_broken,
            test_virtual_gpu, test_gpu_logging, test_indirect_residency, test_float32_filtering
