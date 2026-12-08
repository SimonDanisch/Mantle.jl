"""
A Vulkan driver chosen by argument.

`Device(VulkanAPI(); driver)` hands the driver library to the loader as the
instance's only driver (`VK_LUNARG_direct_driver_loading`, exclusive mode), which
is how the Lavapipe runner selects Lavapipe_jll. It used to point the loader at the
JLL's manifest through the environment, which reached every instance of the
process and of its children and was invisible to the code building the device.

Without the argument a device or a listing loads the driver of the API's default
device, so on a machine whose default came from the loader's discovery, selecting
is what it was. Runs wherever the Vulkan backend is usable; what is built with the
argument does not depend on the machine's drivers.
"""

using Test, Mantle, Lavapipe_jll
isdefined(@__MODULE__, :test_capability) || include(joinpath(@__DIR__, "..", "test_capabilities.jl"))

@testset "a Vulkan driver given as an argument" begin
    test_capability("the driver library alone", :vulkan in Mantle.availablebackends(),
                    "the Vulkan backend") do
        jll = Lavapipe_jll.libvulkan_lvp
        default = Mantle.Device(VulkanAPI())
        listed = Mantle.devices(VulkanAPI())

        # The instance enumerates the JLL's lavapipe and nothing else, whatever
        # else this machine has installed.
        infos = Mantle.devices(VulkanAPI(); driver = jll)
        @test length(infos) == 1
        @test only(infos).kind === :cpu
        @test occursin("llvmpipe", only(infos).name)
        @test startswith(only(infos).driver, "lavapipe")

        dev = Mantle.Device(VulkanAPI(); driver = jll)
        @test dev !== default
        @test occursin("llvmpipe", Mantle.devicename(dev))
        @test Mantle.deviceoptions(dev) == (driver = jll,)

        # Built, not installed: without the argument nothing changed, and a listing
        # without it is the one through the default's driver.
        @test Mantle.Device(VulkanAPI()) === default
        @test Mantle.devices(VulkanAPI()) == listed
        @test Mantle.devices(VulkanAPI(); Mantle.deviceoptions(default)...) == listed

        # A reset rebuilds on the same driver.
        new = Mantle.reset_device!(dev)
        @test Mantle.deviceoptions(new) == (driver = jll,)
        @test Mantle.devicename(new) == Mantle.devicename(dev)
        Mantle.retire!(new)

        # A path that is no library fails naming it, before any instance exists.
        missingdriver = joinpath(@__DIR__, "no_such_driver.so")
        @test_throws missingdriver Mantle.devices(VulkanAPI(); driver = missingdriver)
    end
end
