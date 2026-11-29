using Test
import Mantle

# The same named testset is present on every device. An unavailable operation
# records a broken result and its capability instead of silently leaving it out.
function test_capability(f, label, supported, capability)
    @testset "$label" begin
        if supported
            f()
        else
            Test.record(Test.get_testset(), Test.Broken(:mantle_unavailable, capability))
        end
    end
end

test_hwtlas(f, device; label = "hardware ray tracing") =
    test_capability(f, label, Mantle.supports_hwtlas(device), "hardware ray tracing")
test_procedural(f, device; label = "procedural ray tracing") =
    test_capability(f, label,
        Mantle.supports_hwtlas(device) && Mantle.supports_procedural_traversal(device),
        "procedural hardware ray tracing")

# Expected failures still execute the assertion. An unexpected pass or an
# exception therefore fails CI, like a regular test.
macro test_known_broken(condition, reason, assertion)
    source = QuoteNode(__source__)
    test = Expr(:macrocall, GlobalRef(Test, Symbol("@test")), __source__, assertion)
    return quote
        if $(esc(condition))
            if $(esc(assertion)) === false
                Test.record(Test.get_testset(), Test.Broken(:mantle_known, ($source, $(esc(reason)))))
            else
                @error "Unexpected pass of a known failure" reason = $(esc(reason)) source = $source
                Test.@test false
            end
        else
            $(esc(test))
        end
    end
end

test_virtual_gpu(device) = false
test_gpu_logging(device) = true
test_indirect_residency(device) = true
test_float32_filtering(device) = true

if isdefined(Mantle, :MetalDevice)
    test_virtual_gpu(device::Mantle.MetalDevice) = Mantle.MTL.is_virtual(device.dev)
    test_gpu_logging(device::Mantle.MetalDevice) = !test_virtual_gpu(device)
    test_indirect_residency(device::Mantle.MetalDevice) =
        Mantle.MetalBindings.has_residency_set(Mantle.residency(device))
    test_float32_filtering(device::Mantle.MetalDevice) = device.dev.supports32BitFloatFiltering
end
