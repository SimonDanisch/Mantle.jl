include(joinpath(@__DIR__, "..", "Mantle", "test", "fixtures", "window", "fuzz.jl"))

"""Sweep seeds. With validation on, `messages` is the number that matters."""
function fuzz(seeds = 1:25; n = 4096, passes = 12, validate = false, policy = M.Overlap())
    dev = M.Device(M.VulkanAPI())
    validate && Mantle.clear_validation_messages!()
    results = [check(dev, s; n, passes, policy) for s in seeds]
    msgs = validate ? Mantle.get_validation_messages() : []
    (cases = length(results),
     wrong = count(r -> !r.correct, results),
     emitted_total = sum(r -> r.emitted, results),
     possible_total = sum(r -> r.possible, results),
     messages = length(msgs),
     detail = unique(msgs))
end
