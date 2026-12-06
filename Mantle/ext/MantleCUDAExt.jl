"""
Native CUDA execution of KI kernels on Mantle's device/array interface.
This extension supplies eager compute and matrix instructions; graph memory,
recording, graphics and device-driven dispatch are not implemented here.
"""
module MantleCUDAExt

import CUDACore as CUDA
import Adapt
import KernelInterface as KI
import Mantle
import Shaders
using Mantle: CUDAAPI, DeviceInfo, DeviceCaps, MatrixShape, SubgroupScope

include("cuda/device.jl")
include("cuda/coopmat.jl")
include("cuda/mapped_matrix.jl")

function __init__()
    Mantle.register_backend!(; name=:cuda, priority=50) do
        CUDA.functional() ? Mantle.Device(CUDAAPI()) : nothing
    end
end

end
