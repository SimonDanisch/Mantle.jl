"""
No driver and no device is chosen through the environment.

The Lavapipe runner pinned the Vulkan loader to Lavapipe_jll's manifest with the
loader's driver variables, set in `runtests.jl` before Mantle loaded. Such a
variable reaches every instance of the process and of the processes it starts,
and the code building a device never sees the choice. A driver is an argument
now (`Device(VulkanAPI(); driver)`), and this scan keeps the variables out of
Mantle's sources, tests, extensions and CI.

Variables that only reorder the enumeration (Mesa's device-select layer, the
loader's device-select) hide no device and are not listed: the suite's DEV-03 sets
one on purpose, to show that the default device does not follow the order.
"""

using Test, Mantle

const PINNED = ("VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES",
                "VK_LOADER_DRIVERS_SELECT", "VK_LOADER_DRIVERS_DISABLE",
                "VK_LOADER_DEVICE_ID_FILTER", "VK_LOADER_VENDOR_ID_FILTER",
                "VK_LOADER_DRIVER_ID_FILTER", "MANTLE_DEVICE")

# The ways a line sets a variable: Julia's indexed `ENV` assignment and the
# `name => value` pairs `addenv` and `withenv` take, a shell or `GITHUB_ENV`
# assignment, a YAML `env:` key, and bubblewrap's `--setenv`.
assignments(name) = (Regex("ENV\\[\\s*\"$name\"\\s*\\]\\s*=(?!=)"),
                     Regex("\"$name\"\\s*=>"),
                     Regex("(?<![\\w\$])$name\\s*=(?!=)"),
                     Regex("^\\s*$name\\s*:"),
                     Regex("--setenv\\s+$name\\b"))

const PATTERNS = [r for name in PINNED for r in assignments(name)]

function pins(path)
    hits = String[]
    for (i, line) in enumerate(eachline(path))
        any(r -> occursin(r, line), PATTERNS) && push!(hits, "  $path:$i  " * strip(line))
    end
    return hits
end

@testset "no driver or device is chosen through the environment" begin
    root = pkgdir(Mantle)
    github = normpath(joinpath(root, "..", ".github"))
    @test isdir(github)
    files = String[]
    for dir in (joinpath(root, "src"), joinpath(root, "test"), joinpath(root, "ext"), github)
        for (d, _, fs) in walkdir(dir), f in fs
            any(ext -> endswith(f, ext), (".jl", ".yml", ".yaml", ".sh", ".py", ".toml", ".md")) &&
                push!(files, joinpath(d, f))
        end
    end
    @test !isempty(files)
    offenders = reduce(vcat, (pins(f) for f in files); init = String[])
    isempty(offenders) ||
        @info "environment variables choosing a Vulkan driver or device (pass `driver` to `Device(VulkanAPI(); ...)` instead):\n" *
              join(offenders, "\n")
    @test isempty(offenders)
end
