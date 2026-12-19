# GitHub's Metal runner uses a virtual GPU. Use the device's own virtualization
# and residency queries so these exceptions do not apply to physical GPUs.
test_virtual_gpu(device::Mantle.MetalDevice) = Mantle.MTL.is_virtual(device.dev)
test_gpu_logging(device::Mantle.MetalDevice) = !test_virtual_gpu(device)
test_indirect_residency(device::Mantle.MetalDevice) =
    Mantle.MetalBindings.has_residency_set(Mantle.residency(device))
# Metal.jl up to 1.13 puts objects a kernel can't keep in registers on a device heap, and a
# kernel that reaches one through a struct field reads zeros. JuliaGPU/Metal.jl#1229 removes
# the heap (and `MALLOC_BUF_SIZE` with it).
test_heap_objects(device::Mantle.MetalDevice) = !isdefined(Mantle.Metal, :MALLOC_BUF_SIZE)
