# What a build carries for the process that serves its page.
#
# Some of what a device works out is the same whenever the same thing asks for it,
# and costs seconds each time a process starts: the WGSL of a kernel or of a graphics
# stage (compiled, translated for the device's heaps), and what a kernel does to each
# of its arguments (found by walking its inferred code). A WebAssembly module pays
# several times what a desktop pays for either. So a build records them while its page
# is run once (`recordshaders`), and the page is given them (`keepshaders!`).

"""
What this process was given (`kept`), and, while a build records, what it worked out
itself (`made`); the keys written so far, by what they were written for (`keys`).
"""
mutable struct KeptResults
    const lock::ReentrantLock
    const kept::Dict{String, Any}
    made::Union{Nothing, Dict{String, Any}}
    const keys::Dict{Tuple, String}
end

const KEPT = KeptResults(ReentrantLock(), Dict{String, Any}(), nothing, Dict{Tuple, String}())

"""
What a result is kept under: `parts` say what asks for it, types and all. They are
written with every name in full: how Julia prints a type otherwise depends on what the
session has imported, and the process that records is not the one that looks up.
Writing one takes long, and the same parts are asked for at every launch, so each is
written once.
"""
function keptkey(parts...)
    return lock(KEPT.lock) do
        get!(() -> repr(parts; context = :module => nothing), KEPT.keys, parts)
    end
end

"The result kept under `key`; without one, what `work()` returns, which is noted while a build records."
function keptresult(work, key::String)
    kept = lock(() -> get(KEPT.kept, key, nothing), KEPT.lock)
    kept === nothing || return kept
    made = work()
    lock(KEPT.lock) do
        KEPT.made === nothing || (KEPT.made[key] = made)
    end
    return made
end

"""
    recordshaders(f) -> kept

Call `f()` and return what devices worked out on the way that a later process can be
given instead ([`keepshaders!`](@ref)): the shaders the devices of pages handed their
pages (`webgpudevice`), and what each kernel does to its arguments, by what asked for
them.
"""
function recordshaders(f)
    made = Dict{String, Any}()
    lock(() -> (KEPT.made = made), KEPT.lock)
    try
        f()
    finally
        lock(() -> (KEPT.made = nothing), KEPT.lock)
    end
    return made
end

"""
    keepshaders!(kept)

Have devices use `kept` ([`recordshaders`](@ref)) where they are asked for one of its
entries. Without it, the shader of a kernel takes the kernel compiled and its SPIR-V
translated to WGSL, and its use of its arguments a walk through its code, every time a
process starts: a page does without both.
"""
function keepshaders!(kept::AbstractDict{String})
    lock(() -> merge!(KEPT.kept, kept), KEPT.lock)
    return nothing
end
