# Shaders.jl

Shaders defines the Julia interfaces that kernels and graphics shaders use for
cooperative matrices, tensor addressing, bounded memory access, and graphics
and mesh stages. It also describes device capabilities so host code can choose
operations supported by a backend.

The package provides declarations and portable reference implementations. GPU
backends supply their own implementations through device method tables. Loading
Shaders itself requires only KernelInterface and LLVM.jl.

## Checking matrix support

```julia
import Shaders

function supports_fp16_tile(caps::Shaders.DeviceCaps)
    tile = Shaders.MatrixShape(Float16, Float32, 16, 16, 16,
                               Shaders.SubgroupScope())
    return Shaders.supports(caps, tile)
end
```

Pass the capabilities reported by your backend. This checks for a subgroup
matrix operation with Float16 operands and Float32 accumulation.

The [source module](src/Shaders.jl) lists the public interfaces. The
[test suite](test/runtests.jl) covers capability queries and portable reference
behavior on the host.
