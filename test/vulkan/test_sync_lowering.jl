using Test, Mantle

# The barrier lowering per API marker: host tables, no device and no driver, so they
# run on every machine. Every build compiles the Vulkan tree, the Mac's through the
# loader JLL, and these ask nothing of a driver.
#
# `import`, not `using`: Mantle exports `Vulkan` as the name of its backend, and
# the package is also called Vulkan, so `using Vulkan` alongside `using Mantle`
# makes the bare name ambiguous. Everything here names it qualified anyway.
import Vulkan

@testset "sync" begin
    be = Mantle.VulkanAPI()
    img, buf = ImageKind(), BufferKind()
    A2(x) = Vulkan.AccessFlag2(x)
    S2(x) = Vulkan.PipelineStageFlag2(x)

    @testset "lowering takes a side" begin
        # Depth writes complete late, reads begin early. One value cannot serve
        # both (rps_vk_runtime_backend.cpp:168).
        @test Mantle.stages(be, Depth{WriteOnly,WriteOnly,false}, Src()) ==
              S2(Vulkan.PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT)
        @test Mantle.stages(be, Depth{WriteOnly,WriteOnly,false}, Dst()) ==
              S2(Vulkan.PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT)
        @test Mantle.layout(be, Present, Src()) == Vulkan.IMAGE_LAYOUT_UNDEFINED
        @test Mantle.layout(be, Present, Dst()) == Vulkan.IMAGE_LAYOUT_PRESENT_SRC_KHR
    end

    @testset "TOP_OF_PIPE is unspellable as a source" begin
        top = S2(Vulkan.PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
        for U in (Vertices, Indices, Indirect, Uniform, Sampled, Present, CopySrc,
                  CopyDst, ColorAttachment{true}, ColorAttachment{false}, Depth{WriteOnly,WriteOnly,false},
                  Storage{ImageKind,ReadWrite}, TraceRead, TraceBuild)
            @test Mantle.stages(be, U, Src()) != top
        end
    end

    @testset "a discarding load op drops the read bit" begin
        @test Mantle.access(be, ColorAttachment{true}, Dst()) == A2(Vulkan.ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT)
        @test (Mantle.access(be, ColorAttachment{false}, Dst()) &
               A2(Vulkan.ACCESS_2_COLOR_ATTACHMENT_READ_BIT)) != A2(0)
    end

    @testset "four depth layouts, not two" begin
        ls = [Mantle.layout(be, Depth{a,b,false}, Dst()) for a in (ReadOnly, WriteOnly),
                                                             b in (ReadOnly, WriteOnly)]
        @test length(unique(ls)) == 4
    end

    @testset "an image with no stencil aspect is the fifth case" begin
        # The four above are the separateDepthStencilLayouts ones. A depth-only
        # image has no stencil state to name, and the combined layout is what
        # every device can take, feature or no feature.
        @test Mantle.layout(be, Depth{ReadWrite,NoAccess,false}, Dst()) ==
              Vulkan.IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        @test Mantle.layout(be, Depth{ReadOnly,NoAccess,false}, Dst()) ==
              Vulkan.IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
        @test Mantle.layout(be, Depth{ReadWrite,NoAccess,false}, Dst()) !=
              Mantle.layout(be, Depth{ReadWrite,ReadOnly,false}, Dst())
    end

    @testset "a discarding depth load op drops the read bit" begin
        # Same rule as the colour attachment, and the same reason: a cleared depth
        # buffer reads nothing from before the pass, so the barrier into it can
        # come from UNDEFINED — which is what a transient sharing bytes needs.
        cleared = Depth{ReadWrite,NoAccess,true}
        kept = Depth{ReadWrite,NoAccess,false}
        @test Mantle.access(be, cleared, Dst()) ==
              A2(Vulkan.ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
        @test (Mantle.access(be, kept, Dst()) &
               A2(Vulkan.ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT)) != A2(0)
        @test discards(cleared) && !discards(kept)
        @test !reads(cleared) && reads(kept)
        @test writes(cleared) && writes(kept)
    end

    @testset "hazard rules" begin
        @test isempty(transitions(be, buf, [Storage{BufferKind,ReadOnly},
                                            Storage{BufferKind,ReadOnly}]))
        # UAV to UAV races even when the access did not change
        @test length(transitions(be, buf, [Storage{BufferKind,WriteOnly},
                                           Storage{BufferKind,WriteOnly}])) == 1
        # unordered must be declared on both sides
        u = Unordered{Storage{BufferKind,WriteOnly}}
        @test isempty(transitions(be, buf, [u, u]))
        @test length(transitions(be, buf, [u, Storage{BufferKind,WriteOnly}])) == 1
    end

    @testset "layout changes between two reads, but only for images" begin
        @test Mantle.needs_transition(be, img, Sampled, CopySrc)
        @test !Mantle.needs_transition(be, buf, Sampled, CopySrc)
        @test !Mantle.needs_transition(be, img, Sampled, Sampled)
    end

    @testset "transitions chain from the current state" begin
        ts = transitions(be, img, [ColorAttachment{true}, Sampled, CopySrc])
        @test length(ts) == 2
        @test ts[2].from === Sampled          # not ColorAttachment: the sample moved the layout
        @test ts[2].to === CopySrc
    end

    @testset "a write waits on every outstanding reader" begin
        ts = transitions(be, img, [ColorAttachment{true}, Sampled, CopySrc,
                                   Storage{ImageKind,WriteOnly}])
        last = ts[end]
        @test last.from === CopySrc                    # layout comes from one state
        @test Set(last.waits) == Set([CopySrc, Sampled])  # ordering from all readers
    end

    @testset "every lowered usage lowers on every side" begin
        # The exhaustiveness check §3 promised. `applicable` with the usage passed
        # as a value against a ::Type{<:U} parameter: asking about Type{U} is a
        # different question and answers false for everything.
        acc = (ReadOnly, WriteOnly, ReadWrite)
        usages = Type[Vertices, Indices, Indirect, Uniform, Sampled, Present,
                      CopySrc, CopyDst, TraceRead, TraceBuild,
                      ColorAttachment{true}, ColorAttachment{false},
                      (Storage{K,A} for K in (BufferKind, ImageKind) for A in acc)...,
                      # The stencil half takes NoAccess too — an image without a
                      # stencil aspect — and both load ops.
                      (Depth{D,S,X} for D in acc for S in (acc..., NoAccess)
                                    for X in (true, false))...]
        @test length(usages) == 42
        for U in usages, side in (Src(), Dst()), f in (stages, access, layout)
            @test applicable(f, be, U, side)
        end
    end

    @testset "no stage that is only legal on one side appears on the other" begin
        acc = (ReadOnly, WriteOnly, ReadWrite)
        usages = Type[Vertices, Indices, Indirect, Uniform, Sampled, Present,
                      CopySrc, CopyDst, TraceRead, TraceBuild, ColorAttachment{true}, ColorAttachment{false},
                      (Storage{K,A} for K in (BufferKind, ImageKind) for A in acc)...,
                      (Depth{D,S,X} for D in acc for S in (acc..., NoAccess)
                                    for X in (true, false))...]
        top = S2(Vulkan.PIPELINE_STAGE_2_TOP_OF_PIPE_BIT)
        bottom = S2(Vulkan.PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT)
        for U in usages
            @test Mantle.stages(be, U, Src()) != top       # no dependency with anything
            @test Mantle.stages(be, U, Dst()) != bottom    # likewise
        end
    end

    @testset "an attribute is pulled, not bound" begin
        # The Vulkan backend's pipelines declare an empty vertex input state and
        # the vertex shader loads its attributes through a buffer device address,
        # so `Vertices` is a storage read in VERTEX_SHADER and NOT
        # VERTEX_ATTRIBUTE_INPUT / VERTEX_ATTRIBUTE_READ, which describes a fetch
        # that never happens: the stage is survivable, because it precedes
        # VERTEX_SHADER and so the execution dependency still covered the shader,
        # but the access mask was not — it makes a write visible to attribute
        # fetch and says nothing about the storage read that actually occurs.
        #
        # The two also have to move together: VERTEX_ATTRIBUTE_READ alongside
        # VERTEX_SHADER is VUID-VkMemoryBarrier2-srcAccessMask-03902, which is
        # what caught the half-done version of this.
        @test Mantle.stages(be, Vertices, Src()) == S2(Vulkan.PIPELINE_STAGE_2_VERTEX_SHADER_BIT)
        @test Mantle.access(be, Vertices, Src()) == A2(Vulkan.ACCESS_2_SHADER_STORAGE_READ_BIT)
    end

    @testset "no usage lowers to every stage" begin
        # `ALL_COMMANDS` on both sides of a barrier is a full pipeline drain. It
        # is never *wrong*, which is the problem: a derivation whose answer is
        # always "wait for everything" has stopped deriving, and a mistake in it
        # cannot be observed. Every usage here names the stages it actually
        # touches, so this asserts the derivation still has something to say.
        #
        # The last holdout was the aliasing barrier, and it is not a usage at all
        # any more — it is assembled from what the vacating transient was doing.
        every = S2(Vulkan.PIPELINE_STAGE_2_ALL_COMMANDS_BIT)
        acc3 = (ReadOnly, WriteOnly, ReadWrite)
        usages = Type[Vertices, Indices, Indirect, Uniform, Sampled, Present, Undefined,
                      CopySrc, CopyDst, TraceRead, TraceBuild,
                      ColorAttachment{true}, ColorAttachment{false},
                      (Storage{K,A} for K in (BufferKind, ImageKind) for A in acc3)...,
                      (Depth{D,S,X} for D in acc3 for S in (acc3..., NoAccess)
                                    for X in (true, false))...]
        for U in usages, side in (Src(), Dst())
            @test Mantle.stages(be, U, side) != every
        end
    end

    @testset "WebGPU has no barriers" begin
        @test isempty(transitions(Mantle.WebGPUAPI(), img, [ColorAttachment{true}, Sampled, CopySrc]))
    end

    # The Vulkan lowering of what a render pass declares. The behaviour each one
    # leads to (a kept target keeps its pixels, a depth test decides) is asserted
    # on every backend in `test_window.jl`; these are the tables underneath.
    # A ray query traces from an ordinary shader, so reading the structure is a
    # shader-stage access. The ray-tracing stage needs the ray-tracing pipeline
    # feature, which no device is asked for: naming it is a validation error.
    @testset "reading an acceleration structure waits on the shader stages" begin
        RT = S2(Vulkan.PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR)
        for d in (Src(), Dst())
            @test Mantle.stages(be, TraceRead, d) == Mantle.stages(be, Storage{BufferKind,ReadOnly}, d)
            @test (Mantle.stages(be, TraceRead, d) & RT) == S2(0)
        end
    end

    @testset "a load op lowers to its attachment op" begin
        @test Mantle.loadop(Mantle.Keep) == Vulkan.ATTACHMENT_LOAD_OP_LOAD
        @test Mantle.loadop(Mantle.Discard) == Vulkan.ATTACHMENT_LOAD_OP_DONT_CARE
        @test Mantle.loadop(Mantle.Clear((0f0, 0f0, 0f0, 1f0))) == Vulkan.ATTACHMENT_LOAD_OP_CLEAR
    end

    @testset "a Float32 target is depth, by format and by aspect" begin
        @test Mantle.pixelformat(be, Float32) == Vulkan.FORMAT_D32_SFLOAT
        @test Mantle.aspect(Float32) == Vulkan.IMAGE_ASPECT_DEPTH_BIT
    end

    # NOT a barrier per buffer: a recording cannot bake a handle for anything that
    # can move, and baking makes everything movable, so a pass barrier is one
    # `VkMemoryBarrier2` per distinct `(waits, to)` hazard and no buffer barriers.
    # The tuples are unique and never unioned: a union would make the shader's
    # writes visible to a copy nothing performs.
    @testset "a pass barrier carries mask tuples, not buffers" begin
        R, W = Storage{BufferKind,ReadOnly}, Storage{BufferKind,WriteOnly}
        # Two copies made visible to a shader read are one hazard; the third, made
        # visible to a shader write, is another.
        ts = [Transition(1, CopyDst, [CopyDst], R), Transition(2, CopyDst, [CopyDst], R),
              Transition(3, CopyDst, [CopyDst], W)]
        dep = Mantle.build_pass_barrier(nothing, ts)
        v = dep.vks
        @test Int(v.memoryBarrierCount) == length(barrierhazards(ts)) == 2
        @test Int(v.bufferMemoryBarrierCount) == 0
        GC.@preserve dep begin
            mb = unsafe_wrap(Array, v.pMemoryBarriers, Int(v.memoryBarrierCount))
            @test allunique((m.srcStageMask, m.srcAccessMask, m.dstStageMask, m.dstAccessMask)
                            for m in mb)
        end
        # Four slices of one buffer, the same hazard each: one barrier.
        same = [Transition(k, CopyDst, [CopyDst], R) for k in 1:4]
        @test Int(Mantle.build_pass_barrier(nothing, same).vks.memoryBarrierCount) == 1
        @test Mantle.build_pass_barrier(nothing, Transition[]) === nothing
    end

    @testset "an image barrier lowers from the state it leaves" begin
        # A depth target re-cleared each frame still waits for the last frame's
        # writes, from an UNDEFINED layout because its contents are discarded.
        D = Depth{ReadWrite,NoAccess,true}
        b = Mantle.ImageBarrier(nothing, Transition(1, D, [D], D))
        @test b.old == Vulkan.IMAGE_LAYOUT_UNDEFINED
        @test b.src_access != Vulkan.AccessFlag2(0)
        @test b.src_stage != Vulkan.PipelineStageFlag2(0)
        # A colour target read back is in the transfer-source layout.
        c = Mantle.ImageBarrier(nothing, Transition(1, ColorAttachment{true},
                                                    [ColorAttachment{true}], CopySrc))
        @test c.new == Vulkan.IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
    end
end
