# A fragment stage writes its own depth by returning `(color = …, depth = z)`.
#
# The depth replaces the one interpolated from the primitive (SPIR-V `FragDepth` with
# `DepthReplacing`, Metal `[[depth(any)]]`, WGSL `@builtin(frag_depth)`), so a later
# draw is tested against it.
# RayMakie's composite blit is the case this was added for: one full-screen triangle
# writes the traced picture and its depth, and the overlays drawn after it are hidden
# behind traced surfaces.

using Test, Mantle
isdefined(@__MODULE__, :test_fragment_depth) || include(joinpath(@__DIR__, "fragment_depth_helpers.jl"))

@testset "a fragment's own depth is what later draws are tested against" begin
    be = Mantle.defaultbackend()
    if !Mantle.supports_graphics(be)
        @info "no graphics pipeline on this backend; skipping"
        return
    end
    test_fragment_depth(Mantle.todevice(be))
end
