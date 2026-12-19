# The scene of test_fragment_depth.jl, which test/webgpu/fragment_depth.jl also
# runs on the WebGPU device.

using Test, Mantle
using Mantle: Vec4f
using ColorTypes: BGRA
using ColorTypes.FixedPointNumbers: N0f8

# A full-screen triangle at depth `z`; `vertex_index` counts from one.
function fd_vertex(z::Float32)
    v = vertex_index()
    x = v == Int32(2) ? 3f0 : -1f0
    y = v == Int32(3) ? 3f0 : -1f0
    return (position = Vec4f(x, y, z, 1f0),)
end

# The triangle is at depth 0, and every fragment says otherwise: near on the left,
# far on the right.
fd_fragment(inputs) =
    (color = Vec4f(0f0, 1f0, 0f0, 1f0), depth = frag_coord_x() < 16f0 ? 0.2f0 : 0.8f0)

fd_plain_fragment(inputs) = Vec4f(1f0, 0f0, 0f0, 1f0)

fd_pipeline(fragment, depth) =
    Mantle.Rasterizer(; vertex = Mantle.VertexShader(fd_vertex),
                        fragment = Mantle.FragmentShader(fragment),
                        topology = Mantle.TriangleList(),
                        blend = Mantle.Opaque(), cull = Mantle.NoCull(), depth)

"""
    test_fragment_depth(dev)

Draw a green triangle whose fragments write their own depth, then a red one at depth
0.5 that is tested against it, and test which of them each half of the picture shows.
"""
function test_fragment_depth(dev)
    W, H = 32, 32
    g = Mantle.Graph(dev)
    img = Mantle.Transient.Image(g, BGRA{N0f8}, (W, H))
    depth = Mantle.Transient.Image(g, Float32, (W, H))
    Mantle.render!(g, "fragment depth", img => Mantle.Clear((0f0, 0f0, 0f0, 1f0)),
                   depth => Mantle.Clear(1f0)) do p
        Mantle.draw!(p, fd_pipeline(fd_fragment, Mantle.DepthAlways()), (0f0,), 3)
        # At 0.5: behind the left half's 0.2, in front of the right half's 0.8.
        Mantle.draw!(p, fd_pipeline(fd_plain_fragment, Mantle.DepthLess()), (0.5f0,), 3)
    end
    out = Mantle.Transient.Buffer(g, BGRA{N0f8}, W * H)
    Mantle.copy!(g, "read", out, img)
    Mantle.run!(Mantle.record!(Mantle.Plan(g)))
    px = reshape(Array(Mantle.storage(out)), W, H)

    green, red = BGRA{N0f8}(0, 1, 0, 1), BGRA{N0f8}(1, 0, 0, 1)
    # Without the written depth, every pixel would be at the triangle's 0 and the
    # second draw would lose everywhere. Left and right by COLUMN, which no backend's
    # y convention can swap.
    @test all(==(green), @view px[1:16, :])
    @test all(==(red), @view px[17:32, :])
    return
end
