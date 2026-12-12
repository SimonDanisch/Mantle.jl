# Preserve the example output location while using the unchanged vendored reference.
reference = joinpath(@__DIR__, "..", "..", "Mantle", "test", "fixtures", "isubd", "reference.jl")
include_string(@__MODULE__, read(reference, String), @__FILE__)
