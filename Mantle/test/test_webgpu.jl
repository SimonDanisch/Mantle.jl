# The WebGPU device in a hidden Electron window: heaps that grow with what they
# hold, and a graph written by `Mantle.export!` that a page runs without Julia.
# `runtests.jl` runs this file in a process of its own, with a deadline.

using Mantle, Test, Bonito, ElectronCall, HTTP
using ColorTypes: BGRA
using ColorTypes.FixedPointNumbers: N0f8
import KernelInterface as KI
import KernelAbstractions as KA

const WGPU = Base.get_extension(Mantle, :MantleWebGPUExt)

# `--swiftshader` runs every device on Chromium's software adapter (CI runners have no GPU).
const ADAPTER = "--swiftshader" in ARGS ? "swiftshader" : nothing
testdevice(; kw...) = Mantle.webgpudevice(; show = false, adapter = ADAPTER, kw...)

# Kernels, arrays, atomics, heaps, grids and fragment depth on one device, which the files use as `dev`.
const dev = testdevice()
@testset "WebGPU backend on $(Mantle.devicename(dev))" begin
    for f in ("first_kernels.jl", "atomics.jl", "arrays.jl", "heaps.jl", "grids.jl", "fragment_depth.jl")
        include(joinpath(@__DIR__, "webgpu", f))
    end
end
Mantle.retire!(dev)

function webgpu_axpy!(out, x, w, n::Int)
    i = KI.get_global_id().x
    i <= n || return
    @inbounds out[i] = x[i] * w[i] + 1.0f0
    return
end

"""A recorded plan of `d` that computes `out = x .* w .+ 1`."""
function axpyplan(d, xh, wh)
    x = Mantle.Buffer(d, xh)
    w = Mantle.Buffer(d, wh)
    g = Mantle.Graph(d)
    out = Mantle.Transient.Buffer(g, Float32, length(xh))
    Mantle.dispatch!(g, webgpu_axpy!, (out, x, w, length(xh)), length(xh); name = "axpy")
    pl = Mantle.Plan(g)
    Mantle.record!(pl)
    return (; pl, x, w, out)
end

function runplan(p)
    Mantle.run!(p.pl)
    Mantle.waitidle(p.pl.graph.dev)
    return Array(Mantle.storage(p.out))
end

heapof(b::Mantle.Buffer) = WGPU.heapindex(Mantle.storage(b))

# A full-screen triangle in the color of its argument, read back as pixels.
function webgpu_vertex(level::Float32)
    v = vertex_index()
    x = v == Int32(2) ? 3.0f0 : -1.0f0
    y = v == Int32(3) ? 3.0f0 : -1.0f0
    return (position = Mantle.Vec4f(x, y, 0.0f0, 1.0f0),)
end
webgpu_fragment(inputs, level::Float32) = Mantle.Vec4f(0.0f0, level, 0.0f0, 1.0f0)

function drawplan(d; level = 1.0f0, size = (16, 16))
    pipe = Mantle.Rasterizer(; vertex = Mantle.VertexShader(webgpu_vertex),
                             fragment = Mantle.FragmentShader(webgpu_fragment),
                             topology = Mantle.TriangleList(), blend = Mantle.Opaque(),
                             cull = Mantle.NoCull(), depth = Mantle.DepthOff())
    g = Mantle.Graph(d)
    img = Mantle.Transient.Image(g, BGRA{N0f8}, size)
    Mantle.render!(g, "draw", img => Mantle.Clear((1.0f0, 0.0f0, 0.0f0, 1.0f0))) do p
        Mantle.draw!(p, pipe, (level,), 3; frag_args = (level,))
    end
    out = Mantle.Transient.Buffer(g, BGRA{N0f8}, prod(size))
    Mantle.copy!(g, "read", out, img)
    return (; pl = Mantle.Plan(g), out)
end

"""Serve the files of `dir` to the page, from another origin than its own, with byte ranges."""
function servedir(dir)
    return HTTP.serve!("127.0.0.1", 0) do req
        path = joinpath(dir, lstrip(HTTP.URIs.unescapeuri(HTTP.URI(req.target).path), '/'))
        headers = ["Access-Control-Allow-Origin" => "*", "Access-Control-Allow-Headers" => "Range",
                   "Content-Type" => endswith(path, ".js") ? "text/javascript" : "application/octet-stream"]
        req.method == "OPTIONS" && return HTTP.Response(204, headers, "")
        isfile(path) || return HTTP.Response(404, headers, "")
        bytes = read(path)
        range = match(r"^bytes=(\d+)-(\d+)$", HTTP.header(req, "Range"))
        range === nothing && return HTTP.Response(200, headers, bytes)
        first, last = parse.(Int, range.captures)
        push!(headers, "Content-Range" => "bytes $first-$last/$(length(bytes))")
        return HTTP.Response(206, headers, bytes[(first + 1):(last + 1)])
    end
end

@testset "WebGPU heaps grow with what they hold" begin
    d = testdevice(; initial_heap_size = 1 << 20, max_heap_size = 2 << 20)
    try
        n = 1000
        xh, wh = rand(Float32, n), rand(Float32, n)
        a = axpyplan(d, xh, wh)
        @test runplan(a) ≈ xh .* wh .+ 1.0f0
        r = drawplan(d)
        @test unique(runplan(r)) == [BGRA{N0f8}(0, 1, 0, 1)]
        @test length(d.heaps) == 1
        @test d.allocators[1].size == 1 << 20

        # Heap 0 grows in place to hold this, and what it held stays where it was.
        bigh = rand(Float32, 300_000)
        big = Mantle.Buffer(d, bigh)
        @test heapof(big) == 0
        @test d.allocators[1].size == 2 << 20
        @test runplan(a) ≈ xh .* wh .+ 1.0f0

        # Arrays no heap can grow to hold go to new heaps, and the pipeline compiled
        # for one heap is printed again for all of them.
        m = 400_000
        xb, wb = rand(Float32, m), rand(Float32, m)
        b = axpyplan(d, xb, wb)
        @test heapof(b.x) > 0 && heapof(b.w) > heapof(b.x)
        @test length(d.heaps) >= 3
        @test runplan(b) ≈ xb .* wb .+ 1.0f0
        @test runplan(a) ≈ xh .* wh .+ 1.0f0
        @test Array(Mantle.storage(big)) == bigh
        # The render pipeline too: its layout binds every heap.
        @test unique(runplan(r)) == [BGRA{N0f8}(0, 1, 0, 1)]
    finally
        Mantle.retire!(d)
    end
end

function webgpu_mul!(out, x, w, n::Int)
    i = KI.get_global_id().x
    i <= n || return
    @inbounds out[i] = x[i] * w[i]
    return
end

function webgpu_add!(out, a, b, n::Int)
    i = KI.get_global_id().x
    i <= n || return
    @inbounds out[i] = a[i] + b[i]
    return
end

"""
A recorded plan of `d` with a gated part: `feature = x .* w` runs when `encode` is
1 and keeps its last value when it is 0; `out = feature .+ y` runs every time.
"""
function gatedplan(d, n, wh)
    x, y = Mantle.Buffer(d, zeros(Float32, n)), Mantle.Buffer(d, zeros(Float32, n))
    w = Mantle.Buffer(d, wh)
    encode = Mantle.Buffer(d, Int32[1])
    feature = Mantle.Buffer(d, zeros(Float32, n))
    g = Mantle.Graph(d)
    Mantle.repeat!(g, 1, encode) do _
        Mantle.dispatch!(g, webgpu_mul!, (feature, x, w, n), n; name = "encode")
    end
    out = Mantle.Transient.Buffer(g, Float32, n)
    Mantle.dispatch!(g, webgpu_add!, (out, feature, y, n), n; name = "decode")
    pl = Mantle.Plan(g)
    Mantle.record!(pl)
    return (; pl, x, y, encode, out)
end

"""`v` as a JS array literal."""
js(v::AbstractVector{<:Real}) = "[" * join(v, ",") * "]"

"""Run `code`, a JS function body given the module `M` of graph.js and the export's `url`, in the page."""
function inpage(d, url, code)
    return Bonito.evaljs_value(d.session, Bonito.js"""
        import($(url * "/graph.js")).then(M => new (Object.getPrototypeOf(async function(){}).constructor)("M", "url", $(code))(M, $(url * "/")))
            .catch(e => ({ error: String(e && e.stack || e) }))"""; timeout = 120)
end

@testset "WebGPU export! and graph.js" begin
    d = testdevice(; portable_compute = true)
    dir = mktempdir()
    server = servedir(dir)
    try
        n = 1000
        wh = Float32.(1:n) ./ 7
        p = gatedplan(d, n, wh)
        Mantle.export!(dir, p.pl; inputs = (; p.x, p.y, p.encode), outputs = (; p.out))
        @test isfile(joinpath(dir, "graph.json"))
        @test isfile(joinpath(dir, "graph.js")) && isfile(joinpath(dir, "executor.js"))
        requirements = read(only(filter(endswith(".requirements.json"), readdir(joinpath(dir, "bakes"); join = true))), String)
        @test occursin("\"maxStorageBuffersPerShaderStage\":2", requirements)
        # The heap is the bytes in use, not the device's.
        heap = parse(Int, only(match(r"\"maxBufferSize\":(\d+)", requirements).captures))
        @test heap == d.allocators[1].peak < d.allocators[1].size

        # The page runs the graph on inputs Julia never saw. A run with `encode = 0`
        # skips the gated part, which keeps what the last run with 1 wrote.
        x1, y1, x2, y2 = (rand(Float32, n) for _ in 1:4)
        page = inpage(d, "http://127.0.0.1:$(HTTP.port(server))", """
            const g = await M.loadGraph(url);
            const f32 = v => new Float32Array(v);
            g.run({ x: f32($(js(x1))), y: f32($(js(y1))), encode: new Int32Array([1]) });
            const first = Array.from(await g.fetch("out"));
            g.run({ x: f32($(js(x2))), y: f32($(js(y2))), encode: new Int32Array([0]) });
            const skipped = Array.from(await g.fetch("out"));
            g.run({ encode: new Int32Array([1]) });
            const encoded = Array.from(await g.fetch("out"));
            let short;
            try { g.run({ x: f32([1, 2, 3]) }); short = "ran"; } catch (e) { short = String(e.message || e); }
            g.close();
            return { first, skipped, encoded, short };""")
        @test !haskey(page, "error")
        function live(x, y, encode)
            copyto!(p.x, x)
            copyto!(p.y, y)
            copyto!(p.encode, Int32[encode])
            return runplan(p)
        end
        @test Float32.(page["first"]) == live(x1, y1, 1) ≈ x1 .* wh .+ y1
        @test Float32.(page["skipped"]) == live(x2, y2, 0) ≈ x1 .* wh .+ y2
        @test Float32.(page["encoded"]) == live(x2, y2, 1) ≈ x2 .* wh .+ y2
        # Wrong sizes fail in the page, before anything runs.
        @test page["short"] != "ran"

        # A Wasm module gets the same run through its imports, reading its linear memory.
        wasm = inpage(d, "http://127.0.0.1:$(HTTP.port(server))", """
            const g = await M.loadGraph(url);
            const memory = new WebAssembly.Memory({ initial: 1 });
            new Float32Array(memory.buffer, 1024, $(n)).set($(js(x1)));
            new Float32Array(memory.buffer, 8192, $(n)).set($(js(y1)));
            const host = g.imports(memory);
            host.write_input(0, 1024n, BigInt($(4n)));
            host.write_input(1, 8192n, BigInt($(4n)));
            host.run();
            const out = Array.from(await g.fetch("out"));
            g.close();
            return { out };""")
        @test !haskey(wasm, "error")
        @test Float32.(wasm["out"]) == live(x1, y1, 1)
    finally
        close(server)
        Mantle.retire!(d)
    end
end

@testset "WebGPU export! references bytes where they are" begin
    d = testdevice()
    dir = mktempdir()
    server = servedir(dir)
    try
        n = 1 << 15
        wh = Float32.(1:n) ./ 7
        p = axpyplan(d, ones(Float32, n), wh)
        # The weights, at byte 100 of a file the page fetches a range of.
        write(joinpath(dir, "weights.bin"), zeros(UInt8, 100), wh)
        digest = bytes2hex(Bonito.SHA.sha256(reinterpret(UInt8, wh)))
        sources = Dict(digest => (; url = "weights.bin", start = 100, size = 4n))
        Mantle.export!(dir, p.pl; outputs = (; p.out), sources)
        # `x` is in the data files, `w` is not. The files are gzipped.
        inflated(file) = length(Bonito.CodecZlib.transcode(Bonito.CodecZlib.GzipDecompressor, read(file)))
        @test 4n <= sum(inflated, readdir(joinpath(dir, "data"); join = true)) < 2 * 4n
        page = inpage(d, "http://127.0.0.1:$(HTTP.port(server))", """
            const g = await M.loadGraph(url);
            g.run();
            const out = Array.from(await g.fetch("out"));
            g.close();
            return { out };""")
        @test !haskey(page, "error")
        @test Float32.(page["out"]) == wh .+ 1.0f0

        # Bytes that are not the exported ones fail the load.
        write(joinpath(dir, "weights.bin"), zeros(UInt8, 100), reverse(wh))
        wrong = inpage(d, "http://127.0.0.1:$(HTTP.port(server))", "await M.loadGraph(url); return {};")
        @test occursin("not the exported ones", get(wrong, "error", ""))
    finally
        close(server)
        Mantle.retire!(d)
    end
end

@testset "WebGPU export! refuses what a page cannot run" begin
    d = testdevice()
    try
        # Render passes are not part of an exported graph.
        @test_throws ArgumentError Mantle.export!(mktempdir(), drawplan(d).pl)
    finally
        Mantle.retire!(d)
    end
end
