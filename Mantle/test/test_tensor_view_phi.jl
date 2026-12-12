using Test, Mantle, KernelAbstractions
import Shaders
import Lava
include(joinpath(@__DIR__, "testbackend.jl"))

# The component loop and launch guard introduce a dead incoming edge for the
# tensor view. Its LLVM i32 placeholder must become OpUndef of the view type.
@kernel cpu=false function tensor_view_epilogue!(dst, @Const(src), apply_abs::Bool)
    T = Shaders.AcceleratedMatrix{Float32,16,16,Shaders.Accumulator}
    m = T(pointer(src), 1, 16)
    if apply_abs
        for i in Int32(0):(Shaders.coopmat_length(T) - Int32(1))
            m = Shaders.coopmat_setcomp(m, i, abs(Shaders.coopmat_getcomp(m, i)))
        end
    end
    layout = Shaders.tensor_setstride(Shaders.tensor_setdim(
        Shaders.tensor_layout(Val(2), Val(Shaders.TENSOR_CLAMP_CONSTANT)),
        (Int32(16), Int32(16))), (Int32(16), Int32(1)))
    view = Shaders.tensor_view(Val(2), Val((1,0)))
    Shaders.tensor_store(m, UInt64(pointer(dst)), layout, view)
end

@testset "tensor views after a conditional epilogue" begin
    if Shaders.supports_tensor_addressing(TESTBACKEND)
        h = reshape(Float32.(1:256) .- 128, 16, 16)
        a = Mantle.devicearray(TESTBACKEND, h)
        c = KernelAbstractions.allocate(TESTBACKEND, Float32, 16, 16)
        wg = Mantle.caps(TESTBACKEND).coopmatsubgroup
        for apply_abs in (false, true)
            fill!(c, NaN32)
            tensor_view_epilogue!(TESTBACKEND, wg)(c, a, apply_abs; ndrange=wg)
            KernelAbstractions.synchronize(TESTBACKEND)
            @test Array(c) == (apply_abs ? abs.(h) : h)
        end
    end
end
