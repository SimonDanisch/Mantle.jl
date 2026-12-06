"""
An `export` list has to describe the module it is in.

Both halves of this are failures the 2026-08-27 runtime move produced, and
neither of them broke anything at load — which is why they need a test rather
than a code review.

**Exporting a name you do not define.** Legal Julia, and silent. `Lava.jl` kept
`export dump_state, gpu_memory_usage` after both functions went to Mantle, and
the effect is worse than nothing: `using Lava` brings an undefined binding into
scope that SHADOWS Mantle's real export, so a file that had loaded both got
`UndefVarError: dump_state` while a working definition sat one module away. It
also hides deletions — `CoopMat`, `Scalar` and `matriximpl` were exported and
defined nowhere for months, and only turned up when someone checked which of 208
exports still resolved.

**Defining a public name and not exporting it.** 79 names moved here with the
runtime and their `export` lines stayed behind in `Lava.jl`. Again nothing
failed at load; it surfaced one `UndefVarError` at a time, at whatever line first
said `Rasterizer` or `LavaArray` or `trim_gpu_pool!` — 43 test files, and
`test_window.jl` had not run at all since the move.

The second half cannot be checked mechanically in general: "should this be
public" is a judgement. What CAN be checked is the specific claim this split
makes, which is that a name is exported by exactly one of the two packages —
never both, because that is ambiguous to anything loading them together, and
never neither if the pre-split package exported it.
"""

# Lava by name, and no backend under test: the subject is the export lists of
# Mantle and of the compiler its Vulkan backend uses, read from the loaded
# modules. No device is touched.
using Test
using Mantle
using Lava
import Shaders

@testset "no module exports a name it does not define" begin
    for m in (Lava, Mantle)
        stale = sort([String(n) for n in names(m) if !isdefined(m, n)])
        # Named, not counted: the failure has to say which name.
        @test (nameof(m), stale) == (nameof(m), String[])
    end
end

@testset "a name exported by both means the same thing in both" begin
    # `using Lava, Mantle` errors on a name the two resolve DIFFERENTLY; a name
    # both re-export from a common source would be fine. Lava exports none of the
    # device vocabulary (`Shaders`'s, re-exported by Mantle alone), so the check is
    # on identity, not on the name.
    shared = [n for n in intersect(Set(names(Lava)), Set(names(Mantle)))
              if n !== :Lava && n !== :Mantle]
    conflicting = sort([String(n) for n in shared
                        if getproperty(Lava, n) !== getproperty(Mantle, n)])
    @test conflicting == String[]
    # …and the benign overlap is exactly the vocabulary, not a name defined
    # twice.
    @test all(n -> parentmodule(getproperty(Mantle, n)) !== Mantle ||
                   getproperty(Lava, n) === getproperty(Mantle, n), shared)
end

@testset "the shader builtins are the device vocabulary's, declared once in Shaders" begin
    # `vertex_index`, `instance_index` and the `frag_coord` family are DECLARED by
    # the device vocabulary in `Shaders/src/graphics.jl` (`function
    # vertex_index end`, no host methods) so that a shader can write
    # `vertex_index()` and have the compiler that is running decide what it means:
    # Lava's on Vulkan, Metal's on Metal, through `@lava_device_override` /
    # `@device_override`. Mantle re-exports the names so `using Mantle` is enough
    # downstream.
    #
    # They were declared in Mantle and defined AGAIN in Lava, with a bridge in
    # `MantleVulkanExt`; and before that Lava EXPORTED its own under the same
    # names, which left the bare name unbound in any scope that loaded both — a
    # shader naming `vertex_index()` in a file with `using Mantle, Lava`
    # inferred `Any` and failed to compile. One declaration, re-exported as the
    # same binding, is what closes it.
    builtins = (:vertex_index, :instance_index, :frag_coord, :frag_coord_x,
                :frag_coord_y, :frag_coord_z, :frag_coord_w, :frag_coord_xy,
                :dFdx, :dFdy, :set_point_size!, :sample_texture_2d,
                :emit_vertex!, :end_primitive!, :primitive_id_in)
    for n in builtins
        @test Base.isexported(Mantle, n)
        # Public in Shaders, not exported, and not Lava's at all: `using Lava` adds
        # no bare name of its own, and Lava only overlays the declaration.
        @test Base.ispublic(Shaders, n) && !Base.isexported(Shaders, n)
        @test !Base.ispublic(Lava, n) && !Base.isexported(Lava, n)
        @test getproperty(Mantle, n) === getproperty(Shaders, n)
        @test parentmodule(getproperty(Mantle, n)) === Shaders
    end
end

@testset "every name a test imports from Lava is still Lava's" begin
    # `using Lava: X` for an X that moved binds nothing and shadows the real
    # export, which is the same trap as a stale `export` seen from the other end.
    # 22 test files were doing it after the move. A vocabulary name Lava merely
    # imports from Shaders resolves, but it is not Lava's, so it counts too.
    function lavaimports(path)
        out = Symbol[]
        function walk(e)
            e isa Expr || return
            if (e.head === :using || e.head === :import) && length(e.args) == 1 &&
                    e.args[1] isa Expr && e.args[1].head === :(:)
                spec = e.args[1]
                if spec.args[1] isa Expr && spec.args[1].head === :. &&
                        spec.args[1].args == [:Lava]
                    for nm in spec.args[2:end]
                        nm isa Expr && nm.head === :. && push!(out, nm.args[1])
                    end
                end
            end
            foreach(walk, e.args)
        end
        walk(Meta.parseall(read(path, String)))
        return out
    end

    offenders = Tuple{String,Vector{String}}[]
    testdir = joinpath(pkgdir(Mantle), "test")
    for (root, _, files) in walkdir(testdir), f in files
        endswith(f, ".jl") || continue
        path = joinpath(root, f)
        missing = sort(unique([String(n) for n in lavaimports(path)
                               if !isdefined(Lava, n) || Base.ispublic(Shaders, n)]))
        isempty(missing) || push!(offenders, (relpath(path, testdir), missing))
    end
    @test sort(offenders) == Tuple{String,Vector{String}}[]
end
