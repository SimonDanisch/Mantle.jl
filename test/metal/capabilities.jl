# GitHub's Metal runner uses a virtual GPU. Use the device's own virtualization
# and residency queries so these exceptions do not apply to physical GPUs.
test_virtual_gpu(device::Mantle.MetalDevice) = Mantle.MTL.is_virtual(device.dev)
test_gpu_logging(device::Mantle.MetalDevice) = !test_virtual_gpu(device)
test_indirect_residency(device::Mantle.MetalDevice) =
    Mantle.MetalBindings.has_residency_set(Mantle.residency(device))
